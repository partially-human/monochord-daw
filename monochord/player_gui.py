"""Native full-screen pixel UI (`SDL2` + `Cairo` + `PangoCairo` via `ctypes`) for `monochord play`.

Uses `ctypes` against system `libSDL2-2.0`, `libcairo`, `libpango-1.0`, `libpangocairo-1.0`,
and `libgobject-2.0` so Monochord keeps `numpy` as its sole Python package dependency while
delivering a 60 fps HiDPI Wayland/X11 player with:
- High-resolution 240-bin scrolling log-frequency spectrogram (`numpy` + `Cairo`);
- Side-by-side live-scrolling syntax-highlighted DSL stem panels;
- Exact Bar, Beat, BPM, Meter, and Section (DSL + comment-banner) display;
- Sample-accurate `SDL_QueueAudio` playback, `Space` stop/play, `±5s` arrow jumps,
  smooth mouse-drag timeline scrubbing, and `[c]` / click-to-copy agent location references.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
import ctypes
import ctypes.util
import math
import os
import re
import shutil
import struct
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from monochord.player import (
    ActiveStemState,
    MovementTrace,
    PlayerController,
    PlayerSnapshot,
    SeekableWavReader,
    SpectrogramTile,
    StemTrace,
    format_beat_in_bar,
    format_mmss,
    resolve_play_target,
    validate_nonneg_seconds,
)
from monochord.suggest import (
    SuggestController,
    SuggestSnapshot,
    SuggestTarget,
    SuggestionItem,
    resolve_baseline_wav,
    resolve_suggest_target,
)

# ---------------------------------------------------------------------------
# 1. Ctypes Bindings: Cairo + Pango + PangoCairo + GObject + SDL2
# ---------------------------------------------------------------------------

CAIRO_FORMAT_ARGB32 = 0
CAIRO_OPERATOR_SOURCE = 1
CAIRO_OPERATOR_OVER = 2
CAIRO_FILTER_BILINEAR = 4
PANGO_SCALE = 1024
PANGO_ELLIPSIZE_NONE = 0
PANGO_ELLIPSIZE_END = 3
PANGO_WRAP_WORD_CHAR = 2

SDL_INIT_AUDIO = 0x00000010
SDL_INIT_VIDEO = 0x00000020

SDL_WINDOW_FULLSCREEN = 0x00000001
SDL_WINDOW_SHOWN = 0x00000004
SDL_WINDOW_RESIZABLE = 0x00000020
SDL_WINDOW_FULLSCREEN_DESKTOP = 0x00001001
SDL_WINDOW_ALLOW_HIGHDPI = 0x00002000
SDL_WINDOWPOS_CENTERED = 0x2FFF0000

SDL_RENDERER_ACCELERATED = 0x00000002
SDL_RENDERER_PRESENTVSYNC = 0x00000004
SDL_RENDERER_SOFTWARE = 0x00000001
SDL_PIXELFORMAT_ARGB8888 = 0x16362004
SDL_TEXTUREACCESS_STREAMING = 1

AUDIO_F32LSB = 0x8120

SDL_QUIT = 0x100
SDL_WINDOWEVENT = 0x200
SDL_KEYDOWN = 0x300
SDL_MOUSEMOTION = 0x400
SDL_MOUSEBUTTONDOWN = 0x401
SDL_MOUSEBUTTONUP = 0x402
SDL_MOUSEWHEEL = 0x403

SDL_WINDOWEVENT_EXPOSED = 3
SDL_WINDOWEVENT_RESIZED = 5
SDL_WINDOWEVENT_SIZE_CHANGED = 6

SDLK_SPACE = 0x20
SDLK_ESCAPE = 0x1B
SDLK_TAB = 0x09
SDLK_RETURN = 0x0D
SDLK_0 = 0x30
SDLK_1 = 0x31
SDLK_2 = 0x32
SDLK_9 = 0x39
SDLK_LEFTBRACKET = 0x5B
SDLK_RIGHTBRACKET = 0x5D
SDLK_a = 0x61
SDLK_b = 0x62
SDLK_c = 0x63
SDLK_d = 0x64
SDLK_f = 0x66
SDLK_j = 0x6A
SDLK_k = 0x6B
SDLK_q = 0x71
SDLK_r = 0x72
SDLK_s = 0x73
SDLK_u = 0x75
SDLK_w = 0x77
SDLK_x = 0x78
SDLK_y = 0x79
SDLK_F11 = 0x40000044
SDLK_HOME = 0x4000004A
SDLK_PAGEUP = 0x4000004B
SDLK_END = 0x4000004D
SDLK_PAGEDOWN = 0x4000004E
SDLK_RIGHT = 0x4000004F
SDLK_LEFT = 0x40000050
SDLK_DOWN = 0x40000051
SDLK_UP = 0x40000052
SDLK_KP_ENTER = 0x40000058
SDLK_KP_1 = 0x40000059
SDLK_KP_9 = 0x40000061
SDLK_KP_0 = 0x40000062

KMOD_SHIFT = 0x0003
KMOD_CTRL = 0x00C0


class _SDLAudioSpec(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_int),
        ("format", ctypes.c_uint16),
        ("channels", ctypes.c_uint8),
        ("silence", ctypes.c_uint8),
        ("samples", ctypes.c_uint16),
        ("padding", ctypes.c_uint16),
        ("size", ctypes.c_uint32),
        ("callback", ctypes.c_void_p),
        ("userdata", ctypes.c_void_p),
    ]


def _load_shared_lib(lib_name: str, sonames: Sequence[str]) -> Optional[ctypes.CDLL]:
    """Loads `lib_name` via `find_library` or direct SONAME `CDLL` fallback (container-safe)."""
    candidates: List[str] = []
    found = ctypes.util.find_library(lib_name)
    if found:
        candidates.append(found)
    candidates.extend(sonames)
    for cand in candidates:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


class _CairoPangoLibs:
    """Lazy-loaded, strictly typed `ctypes` handles for Cairo, Pango, PangoCairo, and GObject."""

    def __init__(self) -> None:
        missing = []
        handles: Dict[str, Optional[ctypes.CDLL]] = {}
        for key, lib_name, sonames in (
            ("cairo", "cairo", ("libcairo.so.2", "libcairo.so")),
            ("pango", "pango-1.0", ("libpango-1.0.so.0", "libpango-1.0.so")),
            ("pangocairo", "pangocairo-1.0", ("libpangocairo-1.0.so.0", "libpangocairo-1.0.so")),
            ("gobject", "gobject-2.0", ("libgobject-2.0.so.0", "libgobject-2.0.so")),
        ):
            dll = _load_shared_lib(lib_name, sonames)
            if dll is None:
                missing.append(lib_name)
            handles[key] = dll
        if missing:
            raise RuntimeError(
                f"monochord play requires system graphics libraries ({', '.join(missing)} missing). "
                "Install 'cairo' and 'pango' via your system package manager."
            )

        assert handles["cairo"] is not None
        assert handles["pango"] is not None
        assert handles["pangocairo"] is not None
        assert handles["gobject"] is not None
        self.cairo = c = handles["cairo"]
        self.pango = p = handles["pango"]
        self.pangocairo = pc = handles["pangocairo"]
        self.gobject = go = handles["gobject"]

        c_p = ctypes.c_void_p
        c_d = ctypes.c_double
        c_i = ctypes.c_int

        # Cairo surface & context
        c.cairo_image_surface_create.argtypes = [c_i, c_i, c_i]
        c.cairo_image_surface_create.restype = c_p
        c.cairo_image_surface_create_for_data.argtypes = [c_p, c_i, c_i, c_i, c_i]
        c.cairo_image_surface_create_for_data.restype = c_p
        c.cairo_surface_status.argtypes = [c_p]
        c.cairo_surface_status.restype = c_i
        c.cairo_surface_flush.argtypes = [c_p]
        c.cairo_surface_flush.restype = None
        c.cairo_surface_destroy.argtypes = [c_p]
        c.cairo_surface_destroy.restype = None
        c.cairo_surface_write_to_png.argtypes = [c_p, ctypes.c_char_p]
        c.cairo_surface_write_to_png.restype = c_i

        c.cairo_create.argtypes = [c_p]
        c.cairo_create.restype = c_p
        c.cairo_destroy.argtypes = [c_p]
        c.cairo_destroy.restype = None
        c.cairo_save.argtypes = [c_p]
        c.cairo_save.restype = None
        c.cairo_restore.argtypes = [c_p]
        c.cairo_restore.restype = None
        c.cairo_scale.argtypes = [c_p, c_d, c_d]
        c.cairo_scale.restype = None
        c.cairo_translate.argtypes = [c_p, c_d, c_d]
        c.cairo_translate.restype = None

        c.cairo_set_operator.argtypes = [c_p, c_i]
        c.cairo_set_operator.restype = None
        c.cairo_set_source_rgb.argtypes = [c_p, c_d, c_d, c_d]
        c.cairo_set_source_rgb.restype = None
        c.cairo_set_source_rgba.argtypes = [c_p, c_d, c_d, c_d, c_d]
        c.cairo_set_source_rgba.restype = None
        c.cairo_set_source_surface.argtypes = [c_p, c_p, c_d, c_d]
        c.cairo_set_source_surface.restype = None
        c.cairo_set_source.argtypes = [c_p, c_p]
        c.cairo_set_source.restype = None
        c.cairo_get_source.argtypes = [c_p]
        c.cairo_get_source.restype = c_p
        c.cairo_pattern_set_filter.argtypes = [c_p, c_i]
        c.cairo_pattern_set_filter.restype = None

        c.cairo_linear_gradient_create = c.cairo_pattern_create_linear
        c.cairo_pattern_create_linear.argtypes = [c_d, c_d, c_d, c_d]
        c.cairo_pattern_create_linear.restype = c_p
        c.cairo_pattern_add_color_stop_rgba.argtypes = [c_p, c_d, c_d, c_d, c_d, c_d]
        c.cairo_pattern_add_color_stop_rgba.restype = None
        c.cairo_pattern_destroy.argtypes = [c_p]
        c.cairo_pattern_destroy.restype = None

        c.cairo_set_line_width.argtypes = [c_p, c_d]
        c.cairo_set_line_width.restype = None
        c.cairo_set_dash.argtypes = [c_p, ctypes.POINTER(c_d), c_i, c_d]
        c.cairo_set_dash.restype = None

        c.cairo_new_sub_path.argtypes = [c_p]
        c.cairo_new_sub_path.restype = None
        c.cairo_close_path.argtypes = [c_p]
        c.cairo_close_path.restype = None
        c.cairo_move_to.argtypes = [c_p, c_d, c_d]
        c.cairo_move_to.restype = None
        c.cairo_line_to.argtypes = [c_p, c_d, c_d]
        c.cairo_line_to.restype = None
        c.cairo_rectangle.argtypes = [c_p, c_d, c_d, c_d, c_d]
        c.cairo_rectangle.restype = None
        c.cairo_arc.argtypes = [c_p, c_d, c_d, c_d, c_d, c_d]
        c.cairo_arc.restype = None
        c.cairo_clip.argtypes = [c_p]
        c.cairo_clip.restype = None
        c.cairo_fill.argtypes = [c_p]
        c.cairo_fill.restype = None
        c.cairo_fill_preserve.argtypes = [c_p]
        c.cairo_fill_preserve.restype = None
        c.cairo_stroke.argtypes = [c_p]
        c.cairo_stroke.restype = None
        c.cairo_paint.argtypes = [c_p]
        c.cairo_paint.restype = None
        c.cairo_paint_with_alpha.argtypes = [c_p, c_d]
        c.cairo_paint_with_alpha.restype = None
        c.cairo_push_group.argtypes = [c_p]
        c.cairo_push_group.restype = None
        c.cairo_pop_group_to_source.argtypes = [c_p]
        c.cairo_pop_group_to_source.restype = None

        # Pango & PangoCairo
        p.pango_font_description_from_string.argtypes = [ctypes.c_char_p]
        p.pango_font_description_from_string.restype = c_p
        p.pango_font_description_free.argtypes = [c_p]
        p.pango_font_description_free.restype = None

        pc.pango_cairo_create_layout.argtypes = [c_p]
        pc.pango_cairo_create_layout.restype = c_p
        pc.pango_cairo_show_layout.argtypes = [c_p, c_p]
        pc.pango_cairo_show_layout.restype = None

        p.pango_layout_set_font_description.argtypes = [c_p, c_p]
        p.pango_layout_set_font_description.restype = None
        p.pango_layout_set_text.argtypes = [c_p, ctypes.c_char_p, c_i]
        p.pango_layout_set_text.restype = None
        p.pango_layout_set_attributes.argtypes = [c_p, c_p]
        p.pango_layout_set_attributes.restype = None
        p.pango_layout_set_markup.argtypes = [c_p, ctypes.c_char_p, c_i]
        p.pango_layout_set_markup.restype = None
        p.pango_layout_set_width.argtypes = [c_p, c_i]
        p.pango_layout_set_width.restype = None
        p.pango_layout_set_ellipsize.argtypes = [c_p, c_i]
        p.pango_layout_set_ellipsize.restype = None
        p.pango_layout_set_wrap.argtypes = [c_p, c_i]
        p.pango_layout_set_wrap.restype = None
        p.pango_layout_get_pixel_size.argtypes = [c_p, ctypes.POINTER(c_i), ctypes.POINTER(c_i)]
        p.pango_layout_get_pixel_size.restype = None

        go.g_object_unref.argtypes = [c_p]
        go.g_object_unref.restype = None


class _SDLLib:
    """Lazy-loaded, strictly typed `ctypes` handle for `libSDL2-2.0`."""

    def __init__(self) -> None:
        dll = _load_shared_lib("SDL2-2.0", ("libSDL2-2.0.so.0", "libSDL2.so"))
        if dll is None:
            raise RuntimeError(
                "monochord play requires system library 'libSDL2-2.0' (not found). "
                "Install 'sdl2' / 'libsdl2-2.0-0' via your system package manager."
            )
        self.sdl = s = dll
        c_p = ctypes.c_void_p
        c_i = ctypes.c_int
        c_u32 = ctypes.c_uint32

        s.SDL_Init.argtypes = [c_u32]
        s.SDL_Init.restype = c_i
        s.SDL_InitSubSystem.argtypes = [c_u32]
        s.SDL_InitSubSystem.restype = c_i
        s.SDL_QuitSubSystem.argtypes = [c_u32]
        s.SDL_QuitSubSystem.restype = None
        s.SDL_Quit.argtypes = []
        s.SDL_Quit.restype = None
        s.SDL_GetError.argtypes = []
        s.SDL_GetError.restype = ctypes.c_char_p
        s.SDL_SetHint.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        s.SDL_SetHint.restype = c_i

        s.SDL_CreateWindow.argtypes = [ctypes.c_char_p, c_i, c_i, c_i, c_i, c_u32]
        s.SDL_CreateWindow.restype = c_p
        s.SDL_DestroyWindow.argtypes = [c_p]
        s.SDL_DestroyWindow.restype = None
        s.SDL_GetWindowSize.argtypes = [c_p, ctypes.POINTER(c_i), ctypes.POINTER(c_i)]
        s.SDL_GetWindowSize.restype = None
        s.SDL_SetWindowFullscreen.argtypes = [c_p, c_u32]
        s.SDL_SetWindowFullscreen.restype = c_i
        s.SDL_SetWindowMinimumSize.argtypes = [c_p, c_i, c_i]
        s.SDL_SetWindowMinimumSize.restype = None

        s.SDL_CreateRenderer.argtypes = [c_p, c_i, c_u32]
        s.SDL_CreateRenderer.restype = c_p
        s.SDL_DestroyRenderer.argtypes = [c_p]
        s.SDL_DestroyRenderer.restype = None
        s.SDL_GetRendererOutputSize.argtypes = [c_p, ctypes.POINTER(c_i), ctypes.POINTER(c_i)]
        s.SDL_GetRendererOutputSize.restype = c_i
        s.SDL_RenderClear.argtypes = [c_p]
        s.SDL_RenderClear.restype = c_i
        s.SDL_RenderCopy.argtypes = [c_p, c_p, c_p, c_p]
        s.SDL_RenderCopy.restype = c_i
        s.SDL_RenderPresent.argtypes = [c_p]
        s.SDL_RenderPresent.restype = None

        s.SDL_CreateTexture.argtypes = [c_p, c_u32, c_i, c_i, c_i]
        s.SDL_CreateTexture.restype = c_p
        s.SDL_DestroyTexture.argtypes = [c_p]
        s.SDL_DestroyTexture.restype = None
        s.SDL_UpdateTexture.argtypes = [c_p, c_p, c_p, c_i]
        s.SDL_UpdateTexture.restype = c_i

        s.SDL_PollEvent.argtypes = [c_p]
        s.SDL_PollEvent.restype = c_i
        s.SDL_Delay.argtypes = [c_u32]
        s.SDL_Delay.restype = None
        s.SDL_CaptureMouse.argtypes = [c_i]
        s.SDL_CaptureMouse.restype = c_i
        s.SDL_GetMouseState.argtypes = [ctypes.POINTER(c_i), ctypes.POINTER(c_i)]
        s.SDL_GetMouseState.restype = c_u32
        s.SDL_GetModState.argtypes = []
        s.SDL_GetModState.restype = c_i
        s.SDL_SetClipboardText.argtypes = [ctypes.c_char_p]
        s.SDL_SetClipboardText.restype = c_i

        s.SDL_OpenAudioDevice.argtypes = [
            ctypes.c_char_p,
            c_i,
            ctypes.POINTER(_SDLAudioSpec),
            ctypes.POINTER(_SDLAudioSpec),
            c_i,
        ]
        s.SDL_OpenAudioDevice.restype = c_u32
        s.SDL_CloseAudioDevice.argtypes = [c_u32]
        s.SDL_CloseAudioDevice.restype = None
        s.SDL_PauseAudioDevice.argtypes = [c_u32, c_i]
        s.SDL_PauseAudioDevice.restype = None
        s.SDL_QueueAudio.argtypes = [c_u32, c_p, c_u32]
        s.SDL_QueueAudio.restype = c_i
        s.SDL_GetQueuedAudioSize.argtypes = [c_u32]
        s.SDL_GetQueuedAudioSize.restype = c_u32
        s.SDL_ClearQueuedAudio.argtypes = [c_u32]
        s.SDL_ClearQueuedAudio.restype = None


_CP_SINGLETON: Optional[_CairoPangoLibs] = None
_SDL_SINGLETON: Optional[_SDLLib] = None


def _get_cp() -> _CairoPangoLibs:
    global _CP_SINGLETON
    if _CP_SINGLETON is None:
        _CP_SINGLETON = _CairoPangoLibs()
    return _CP_SINGLETON


def _get_sdl() -> _SDLLib:
    global _SDL_SINGLETON
    if _SDL_SINGLETON is None:
        _SDL_SINGLETON = _SDLLib()
    return _SDL_SINGLETON


# ---------------------------------------------------------------------------
# 2. Palette, Typography Tiers & Syntax Highlighting
# ---------------------------------------------------------------------------

C_BG = (0.039, 0.043, 0.059)         # #0A0B0F
C_HEADER = (0.051, 0.057, 0.082)     # #0D0E15
C_PANEL = (0.063, 0.071, 0.102)      # #10121A
C_SPEC_BG = (0.039, 0.043, 0.063)    # #0A0B10
C_BORDER = (0.145, 0.161, 0.227)     # #25293A
C_IVORY = (0.918, 0.894, 0.843)      # #EAE4D7
C_MUTED = (0.545, 0.533, 0.580)      # #8B8894
C_DIM = (0.310, 0.320, 0.390)        # #4F5263
C_GOLD = (0.910, 0.722, 0.353)       # #E8B85A
C_AMBER = (0.941, 0.651, 0.251)      # #F0A640
C_TEAL = (0.310, 0.820, 0.773)       # #4FD1C5
C_GREEN = (0.451, 0.835, 0.565)      # #73D590
C_CORAL = (0.910, 0.455, 0.490)      # #E8747D

STEM_COLORS: Tuple[Tuple[float, float, float], ...] = (
    (0.910, 0.722, 0.353),  # Warm Gold   (#E8B85A)
    (0.357, 0.753, 0.922),  # Sky Cyan    (#5BC0EB)
    (0.910, 0.478, 0.525),  # Rose Coral  (#E87A86)
    (0.702, 0.533, 0.922),  # Soft Violet (#B388EB)
    (0.310, 0.820, 0.773),  # Teal        (#4FD1C5)
    (0.937, 0.596, 0.329),  # Amber       (#EF9854)
)

_KEYWORDS = {
    "def", "for", "in", "if", "else", "elif", "with", "as", "return", "import", "from",
    "and", "or", "not", "True", "False", "None", "while", "lambda", "is", "pass", "break",
    "continue", "try", "except", "finally", "yield", "class",
}
_BUILTIN_DSL = {
    "play", "play_hz", "sample", "sample_instrument", "sleep", "bars", "beat",
    "use_bpm", "with_bpm", "use_tempo_map", "use_time_signature", "use_synth",
    "in_thread", "section", "run_track", "fx", "bus", "groove", "dynamics",
    "crescendo", "decrescendo", "chord", "scale", "read_midi", "play_midi",
    "Voice", "Ring", "range", "enumerate", "min", "max", "round", "len",
}

_TOK_RE = re.compile(
    r"(#.*$)"
    r"|('(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")"
    r"|(\b\d+(?:\.\d+)?\b)"
    r"|(\b[A-Za-z_][A-Za-z0-9_]*\b)"
    r"|([^\s#\"'A-Za-z0-9_]+)"
    r"|(\s+)"
)

# Column typography tiers: (code_pt, lnum_pt, line_h, gutter_x, code_x)
_CODE_TIERS: Dict[str, Tuple[float, float, int, int, int]] = {
    "wide": (10.0, 8.8, 21, 46, 56),
    "std": (9.2, 8.0, 19, 42, 50),
    "med": (8.4, 7.5, 18, 38, 46),
    "compact": (7.6, 6.8, 16, 34, 40),
}


def _pick_code_tier(col_width: float) -> str:
    if col_width >= 680:
        return "wide"
    if col_width >= 490:
        return "std"
    if col_width >= 370:
        return "med"
    return "compact"


def _syntax_pango_markup(
    line: str, funcs: set, consts: set, in_doc: bool
) -> Tuple[str, bool]:
    esc_all = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    n_triple = line.count('"""') + line.count("'''")
    if in_doc or n_triple:
        markup = f'<span foreground="#9A958A" style="italic">{esc_all}</span>'
        if n_triple % 2 == 1:
            in_doc = not in_doc
        return markup, in_doc

    parts: List[str] = []
    for m in _TOK_RE.finditer(line):
        tok = m.group(0)
        esc = tok.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if m.group(1):
            is_banner = ("===" in tok or "---" in tok or "SECTION" in tok or "Section" in tok)
            col = "#E8B85A" if is_banner else "#6D7A8A"
            parts.append(f'<span foreground="{col}" style="italic">{esc}</span>')
        elif m.group(2):
            parts.append(f'<span foreground="#D98A6C">{esc}</span>')
        elif m.group(3):
            parts.append(f'<span foreground="#F0C674">{esc}</span>')
        elif m.group(4):
            if tok in _KEYWORDS:
                parts.append(f'<span foreground="#B294BB">{esc}</span>')
            elif tok in consts:
                parts.append(f'<span foreground="#4FD1C5" weight="bold">{esc}</span>')
            elif tok in funcs:
                parts.append(f'<span foreground="#81A2BE">{esc}</span>')
            else:
                parts.append(f'<span foreground="#DCD7C9">{esc}</span>')
        elif m.group(5):
            parts.append(f'<span foreground="#8B92A5">{esc}</span>')
        else:
            parts.append(esc)
    return "".join(parts), in_doc


# ---------------------------------------------------------------------------
# 3. Cached Stem Code Surface & Offscreen Cairo Frame Renderer
# ---------------------------------------------------------------------------


_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_code_line(raw: str) -> str:
    return _CTRL_CHARS_RE.sub("", raw.expandtabs(4))


class _PreRenderedStemSurface:
    """Syntax-highlighted Cairo image surface for a bounded page of one stem's `song.py` slice."""

    TOP_PAD = 14
    PAGE_STEP = 450
    PAGE_SPAN = 700  # <= 700 * 21 + 28 = 14,728 px, safely below Cairo's 32,767 px limit

    @classmethod
    def page_bounds(
        cls,
        stem: StemTrace,
        n_all: int,
        center_line: float,
        expand_full_file: bool = False,
    ) -> Tuple[int, int, int]:
        ctx_pad = 18
        n_eff = max(1, int(n_all))
        if expand_full_file and n_eff <= cls.PAGE_SPAN:
            return 0, 1, n_eff
        full_start = 1 if expand_full_file else max(1, stem.fn_start - ctx_pad)
        full_end = n_eff if expand_full_file else min(n_eff, max(stem.fn_start, stem.fn_end) + ctx_pad)
        if full_end - full_start + 1 <= cls.PAGE_SPAN:
            return 0, full_start, full_end
        clamped_c = max(float(full_start), min(float(full_end), float(center_line)))
        page_idx = max(
            0, int(round((clamped_c - full_start - cls.PAGE_SPAN * 0.5) / float(cls.PAGE_STEP)))
        )
        max_start = max(full_start, full_end - cls.PAGE_SPAN + 1)
        win_start = max(full_start, min(max_start, full_start + page_idx * cls.PAGE_STEP))
        win_end = min(full_end, win_start + cls.PAGE_SPAN - 1)
        return page_idx, win_start, win_end

    def __init__(
        self,
        cp: _CairoPangoLibs,
        trace: MovementTrace,
        stem: StemTrace,
        surf_w: int,
        tier_name: str,
        win_start: int,
        win_end: int,
        line_status: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cp = cp
        self.tier_name = tier_name
        self.surf_w = max(120, int(surf_w))
        code_pt, lnum_pt, line_h, gutter_x, base_code_x = _CODE_TIERS[tier_name]
        lines_map: Dict[str, str] = (
            dict(line_status.get("lines") or {}) if isinstance(line_status, dict) else {}
        )
        deleted_after_map: Dict[str, Dict[str, Any]] = (
            dict(line_status.get("deleted_after") or {}) if isinstance(line_status, dict) else {}
        )
        has_diff_markers = bool(lines_map or deleted_after_map)
        code_x = base_code_x + (6 if has_diff_markers else 0)
        self.line_h = line_h
        self.code_x = code_x

        all_lines = trace.source_lines
        n_all = len(all_lines)
        self.start_line = max(1, int(win_start))
        self.end_line = max(self.start_line, min(max(1, n_all), int(win_end)))
        slice_lines = (
            tuple(_sanitize_code_line(ln) for ln in all_lines[self.start_line - 1 : self.end_line])
            if n_all > 0
            else ()
        )

        fn_slice_end = min(n_all, max(stem.fn_start, min(stem.fn_end, stem.fn_start + 300)))
        fn_slice = all_lines[max(0, stem.fn_start - 1) : fn_slice_end]
        indents = [
            len(_sanitize_code_line(ln)) - len(_sanitize_code_line(ln).lstrip(" "))
            for ln in fn_slice
            if ln.strip()
        ]
        dedent = min(indents) if indents else 0

        in_doc = False
        for ln in all_lines[: self.start_line - 1]:
            if (ln.count('"""') + ln.count("'''")) % 2 == 1:
                in_doc = not in_doc

        surf_h = max(32, len(slice_lines) * line_h + 2 * self.TOP_PAD)
        self.surf_h = surf_h
        self.surf = cp.cairo.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, self.surf_w, surf_h)
        if not self.surf or cp.cairo.cairo_surface_status(self.surf) != 0:
            if self.surf:
                cp.cairo.cairo_surface_destroy(self.surf)
            self.surf = cp.cairo.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, self.surf_w, 64)
            slice_lines = ()
        ctx = cp.cairo.cairo_create(self.surf)

        font_code = cp.pango.pango_font_description_from_string(
            f"JetBrainsMono Nerd Font, JetBrains Mono, Liberation Mono, Monospace {code_pt}".encode("utf-8")
        )
        font_lnum = cp.pango.pango_font_description_from_string(
            f"JetBrainsMono Nerd Font, JetBrains Mono, Liberation Mono, Monospace {lnum_pt}".encode("utf-8")
        )
        layout = cp.pangocairo.pango_cairo_create_layout(ctx)
        funcs = set(trace.func_names) | _BUILTIN_DSL
        consts = set(trace.const_names)

        def _draw_deletion_boundary(y_edge: float, del_count: int) -> None:
            y_crisp = math.floor(y_edge) - 0.5
            cp.cairo.cairo_set_source_rgba(ctx, C_CORAL[0], C_CORAL[1], C_CORAL[2], 0.24)
            cp.cairo.cairo_rectangle(ctx, 0.0, y_edge - 1.5, float(self.surf_w), 3.0)
            cp.cairo.cairo_fill(ctx)
            cp.cairo.cairo_set_source_rgba(ctx, C_CORAL[0], C_CORAL[1], C_CORAL[2], 0.92)
            cp.cairo.cairo_set_line_width(ctx, 1.4)
            cp.cairo.cairo_move_to(ctx, 5.0, y_crisp)
            cp.cairo.cairo_line_to(ctx, float(self.surf_w - 6), y_crisp)
            cp.cairo.cairo_stroke(ctx)
            # Left gutter deletion wedge
            cp.cairo.cairo_move_to(ctx, 1.5, y_edge - 3.5)
            cp.cairo.cairo_line_to(ctx, 7.5, y_edge)
            cp.cairo.cairo_line_to(ctx, 1.5, y_edge + 3.5)
            cp.cairo.cairo_close_path(ctx)
            cp.cairo.cairo_fill(ctx)
            if del_count > 0 and self.surf_w >= 180:
                del_lbl = f"-{del_count}".encode("utf-8")
                cp.pango.pango_layout_set_attributes(layout, None)
                cp.pango.pango_layout_set_font_description(layout, font_lnum)
                cp.pango.pango_layout_set_width(layout, -1)
                cp.pango.pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_NONE)
                cp.pango.pango_layout_set_text(layout, del_lbl, -1)
                cp.pango.pango_layout_get_pixel_size(layout, ctypes.byref(w_i), ctypes.byref(h_i))
                bx_d = float(self.surf_w - w_i.value - 8)
                by_d = max(1.0, y_edge - h_i.value * 0.5)
                cp.cairo.cairo_set_source_rgba(ctx, C_PANEL[0], C_PANEL[1], C_PANEL[2], 0.92)
                cp.cairo.cairo_rectangle(ctx, bx_d - 3.0, by_d - 1.0, float(w_i.value + 6), float(h_i.value + 2))
                cp.cairo.cairo_fill(ctx)
                cp.cairo.cairo_set_source_rgba(ctx, C_CORAL[0], C_CORAL[1], C_CORAL[2], 0.96)
                cp.cairo.cairo_move_to(ctx, bx_d, by_d)
                cp.pangocairo.pango_cairo_show_layout(ctx, layout)

        try:
            cp.cairo.cairo_set_operator(ctx, CAIRO_OPERATOR_SOURCE)
            cp.cairo.cairo_set_source_rgba(ctx, 0.0, 0.0, 0.0, 0.0)
            cp.cairo.cairo_paint(ctx)
            cp.cairo.cairo_set_operator(ctx, CAIRO_OPERATOR_OVER)

            w_i = ctypes.c_int(0)
            h_i = ctypes.c_int(0)
            for idx, raw_line in enumerate(slice_lines):
                lineno = self.start_line + idx
                y = float(self.TOP_PAD + idx * line_h)
                diff_kind = lines_map.get(str(lineno))
                in_fn = stem.fn_start <= lineno <= stem.fn_end
                alpha = 1.0 if (in_fn or diff_kind in ("added", "modified")) else 0.30

                if idx == 0 and lineno == 1 and "0" in deleted_after_map:
                    d0 = deleted_after_map["0"]
                    _draw_deletion_boundary(y, int(d0.get("count", 1)) if isinstance(d0, dict) else 1)

                # Optional suggestion diff tint + gutter marker
                lnum_rgba = (C_DIM[0], C_DIM[1], C_DIM[2], 0.88 * alpha)
                gutter_mark: Optional[Tuple[bytes, Tuple[float, float, float]]] = None
                if diff_kind == "added":
                    cp.cairo.cairo_set_source_rgba(ctx, 0.16, 0.72, 0.38, 0.22)
                    cp.cairo.cairo_rectangle(ctx, 0.0, y, float(self.surf_w), float(line_h))
                    cp.cairo.cairo_fill(ctx)
                    cp.cairo.cairo_set_source_rgba(ctx, C_GREEN[0], C_GREEN[1], C_GREEN[2], 0.95)
                    cp.cairo.cairo_rectangle(ctx, 1.0, y + 0.5, 3.2, float(line_h) - 1.0)
                    cp.cairo.cairo_fill(ctx)
                    lnum_rgba = (C_GREEN[0], C_GREEN[1], C_GREEN[2], 0.96)
                    gutter_mark = (b"+", C_GREEN)
                elif diff_kind == "modified":
                    cp.cairo.cairo_set_source_rgba(ctx, 0.94, 0.64, 0.20, 0.22)
                    cp.cairo.cairo_rectangle(ctx, 0.0, y, float(self.surf_w), float(line_h))
                    cp.cairo.cairo_fill(ctx)
                    cp.cairo.cairo_set_source_rgba(ctx, C_AMBER[0], C_AMBER[1], C_AMBER[2], 0.95)
                    cp.cairo.cairo_rectangle(ctx, 1.0, y + 0.5, 3.2, float(line_h) - 1.0)
                    cp.cairo.cairo_fill(ctx)
                    lnum_rgba = (C_AMBER[0], C_AMBER[1], C_AMBER[2], 0.96)
                    gutter_mark = (b"~", C_AMBER)

                if raw_line.startswith(" " * dedent):
                    disp = raw_line[dedent:]
                else:
                    disp = raw_line.lstrip(" ") if not in_fn else raw_line

                # Line number
                lnum_txt = f"{lineno:4d}".encode("utf-8")
                cp.pango.pango_layout_set_attributes(layout, None)
                cp.pango.pango_layout_set_font_description(layout, font_lnum)
                cp.pango.pango_layout_set_width(layout, -1)
                cp.pango.pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_NONE)
                cp.pango.pango_layout_set_text(layout, lnum_txt, -1)
                cp.pango.pango_layout_get_pixel_size(layout, ctypes.byref(w_i), ctypes.byref(h_i))
                cp.cairo.cairo_set_source_rgba(ctx, *lnum_rgba)
                cp.cairo.cairo_move_to(ctx, float(gutter_x - w_i.value), y + 1.0)
                cp.pangocairo.pango_cairo_show_layout(ctx, layout)

                if gutter_mark is not None:
                    gm_bytes, gm_col = gutter_mark
                    cp.pango.pango_layout_set_attributes(layout, None)
                    cp.pango.pango_layout_set_text(layout, gm_bytes, -1)
                    cp.cairo.cairo_set_source_rgba(ctx, gm_col[0], gm_col[1], gm_col[2], 0.98)
                    cp.cairo.cairo_move_to(ctx, float(gutter_x + 3), y + 1.0)
                    cp.pangocairo.pango_cairo_show_layout(ctx, layout)

                # Syntax-highlighted code
                markup, in_doc = _syntax_pango_markup(disp, funcs, consts, in_doc)
                m_bytes = markup.encode("utf-8")
                cp.pango.pango_layout_set_font_description(layout, font_code)
                cp.pango.pango_layout_set_width(layout, max(20, self.surf_w - code_x - 8) * PANGO_SCALE)
                cp.pango.pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_END)
                cp.pango.pango_layout_set_markup(layout, m_bytes, -1)

                if alpha < 0.99:
                    cp.cairo.cairo_push_group(ctx)
                    cp.cairo.cairo_move_to(ctx, float(code_x), y)
                    cp.pangocairo.pango_cairo_show_layout(ctx, layout)
                    cp.cairo.cairo_pop_group_to_source(ctx)
                    cp.cairo.cairo_paint_with_alpha(ctx, alpha)
                else:
                    cp.cairo.cairo_move_to(ctx, float(code_x), y)
                    cp.pangocairo.pango_cairo_show_layout(ctx, layout)

                if str(lineno) in deleted_after_map:
                    dn = deleted_after_map[str(lineno)]
                    _draw_deletion_boundary(
                        y + float(line_h),
                        int(dn.get("count", 1)) if isinstance(dn, dict) else 1,
                    )

            cp.cairo.cairo_surface_flush(self.surf)
        finally:
            cp.gobject.g_object_unref(layout)
            cp.pango.pango_font_description_free(font_code)
            cp.pango.pango_font_description_free(font_lnum)
            cp.cairo.cairo_destroy(ctx)

    def destroy(self) -> None:
        if getattr(self, "surf", None):
            self.cp.cairo.cairo_surface_destroy(self.surf)
            self.surf = None


class _CairoCanvasBase:
    """Shared ARGB32 offscreen Cairo surface, HiDPI scaling, Pango typography, and drawing primitives."""

    def __init__(
        self,
        logical_w: int = 1920,
        logical_h: int = 1080,
        phys_w: Optional[int] = None,
        phys_h: Optional[int] = None,
    ) -> None:
        self.cp = _get_cp()
        self.logical_w = max(640, int(logical_w))
        self.logical_h = max(420, int(logical_h))
        self.phys_w = max(1, int(phys_w if phys_w is not None else self.logical_w))
        self.phys_h = max(1, int(phys_h if phys_h is not None else self.logical_h))

        self.pixels: np.ndarray = np.zeros((self.phys_h, self.phys_w), dtype=np.uint32)
        self._surf: Optional[int] = None
        self._ctx: Optional[int] = None
        self._layout: Optional[int] = None
        self._create_frame_surface()

        p = self.cp.pango
        self._f_title = p.pango_font_description_from_string(
            b"Liberation Serif, DejaVu Serif, Serif Bold 16"
        )
        self._f_hero = p.pango_font_description_from_string(
            b"JetBrainsMono Nerd Font, JetBrains Mono, Liberation Mono, Monospace Bold 13"
        )
        self._f_md = p.pango_font_description_from_string(
            b"JetBrainsMono Nerd Font, JetBrains Mono, Liberation Mono, Monospace Bold 10.5"
        )
        self._f_sm = p.pango_font_description_from_string(
            b"JetBrainsMono Nerd Font, JetBrains Mono, Liberation Mono, Monospace 9.5"
        )
        self._f_xs = p.pango_font_description_from_string(
            b"JetBrainsMono Nerd Font, JetBrains Mono, Liberation Mono, Monospace 8.2"
        )

        self.hover_xy: Optional[Tuple[float, float]] = None
        self.toast_text: str = ""
        self.toast_until: float = 0.0

    def _create_frame_surface(self) -> None:
        c = self.cp.cairo
        if self._layout:
            self.cp.gobject.g_object_unref(self._layout)
            self._layout = None
        if self._ctx:
            c.cairo_destroy(self._ctx)
            self._ctx = None
        if self._surf:
            c.cairo_surface_destroy(self._surf)
            self._surf = None

        self.pixels = np.zeros((self.phys_h, self.phys_w), dtype=np.uint32)
        stride = self.phys_w * 4
        self._surf = c.cairo_image_surface_create_for_data(
            self.pixels.ctypes.data_as(ctypes.c_void_p),
            CAIRO_FORMAT_ARGB32,
            self.phys_w,
            self.phys_h,
            stride,
        )
        self._ctx = c.cairo_create(self._surf)
        self._layout = self.cp.pangocairo.pango_cairo_create_layout(self._ctx)

    def resize(self, logical_w: int, logical_h: int, phys_w: int, phys_h: int) -> None:
        lw = max(640, int(logical_w))
        lh = max(420, int(logical_h))
        pw = max(1, int(phys_w))
        ph = max(1, int(phys_h))
        if (lw, lh, pw, ph) == (self.logical_w, self.logical_h, self.phys_w, self.phys_h):
            return
        self.logical_w, self.logical_h, self.phys_w, self.phys_h = lw, lh, pw, ph
        self._create_frame_surface()

    def _close_canvas(self) -> None:
        if self._layout:
            self.cp.gobject.g_object_unref(self._layout)
            self._layout = None
        if self._ctx:
            self.cp.cairo.cairo_destroy(self._ctx)
            self._ctx = None
        if self._surf:
            self.cp.cairo.cairo_surface_destroy(self._surf)
            self._surf = None
        for attr in ("_f_title", "_f_hero", "_f_md", "_f_sm", "_f_xs"):
            fd = getattr(self, attr, None)
            if fd:
                self.cp.pango.pango_font_description_free(fd)
                setattr(self, attr, None)

    def set_toast(self, message: str, duration: float = 1.8) -> None:
        self.toast_text = message
        self.toast_until = time.monotonic() + duration

    def _rounded_rect(self, x: float, y: float, w: float, h: float, r: float) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        w_eff = max(0.0, float(w))
        h_eff = max(0.0, float(h))
        r = max(0.0, min(r, w_eff * 0.5, h_eff * 0.5))
        c.cairo_new_sub_path(ctx)
        c.cairo_arc(ctx, x + w_eff - r, y + r, r, -math.pi * 0.5, 0.0)
        c.cairo_arc(ctx, x + w_eff - r, y + h_eff - r, r, 0.0, math.pi * 0.5)
        c.cairo_arc(ctx, x + r, y + h_eff - r, r, math.pi * 0.5, math.pi)
        c.cairo_arc(ctx, x + r, y + r, r, math.pi, 1.5 * math.pi)
        c.cairo_close_path(ctx)

    def _panel_box(self, x: float, y: float, w: float, h: float, hdr_h: float = 34.0) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        self._rounded_rect(x, y, w, h, 9.0)
        c.cairo_set_source_rgb(ctx, *C_PANEL)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)
        if hdr_h > 0:
            c.cairo_move_to(ctx, x, y + hdr_h + 0.5)
            c.cairo_line_to(ctx, x + w, y + hdr_h + 0.5)
            c.cairo_stroke(ctx)

    def _text(
        self,
        x: float,
        y: float,
        text: str,
        font_desc: int,
        rgba: Tuple[float, float, float, float],
        align: str = "left",
        max_w: Optional[float] = None,
    ) -> Tuple[int, int]:
        cp = self.cp
        lay = self._layout
        cp.pango.pango_layout_set_font_description(lay, font_desc)
        if max_w is not None:
            cp.pango.pango_layout_set_width(lay, max(8, int(max_w)) * PANGO_SCALE)
            cp.pango.pango_layout_set_ellipsize(lay, PANGO_ELLIPSIZE_END)
        else:
            cp.pango.pango_layout_set_width(lay, -1)
            cp.pango.pango_layout_set_ellipsize(lay, PANGO_ELLIPSIZE_NONE)
        cp.pango.pango_layout_set_text(lay, text.encode("utf-8"), -1)
        wi = ctypes.c_int(0)
        hi = ctypes.c_int(0)
        cp.pango.pango_layout_get_pixel_size(lay, ctypes.byref(wi), ctypes.byref(hi))
        tw, th = wi.value, hi.value
        dx = x - tw if align == "right" else (x - tw * 0.5 if align == "center" else x)
        cp.cairo.cairo_set_source_rgba(self._ctx, rgba[0], rgba[1], rgba[2], rgba[3])
        cp.cairo.cairo_move_to(self._ctx, float(dx), float(y))
        cp.pangocairo.pango_cairo_show_layout(self._ctx, lay)
        return tw, th

    def _wrapped_text(
        self,
        x: float,
        y: float,
        text: str,
        font_desc: int,
        rgba: Tuple[float, float, float, float],
        max_w: float,
        draw: bool = True,
    ) -> Tuple[int, int]:
        cp = self.cp
        lay = self._layout
        cp.pango.pango_layout_set_font_description(lay, font_desc)
        cp.pango.pango_layout_set_ellipsize(lay, PANGO_ELLIPSIZE_NONE)
        cp.pango.pango_layout_set_wrap(lay, PANGO_WRAP_WORD_CHAR)
        cp.pango.pango_layout_set_width(lay, max(16, int(max_w)) * PANGO_SCALE)
        cp.pango.pango_layout_set_text(lay, text.encode("utf-8"), -1)
        wi = ctypes.c_int(0)
        hi = ctypes.c_int(0)
        cp.pango.pango_layout_get_pixel_size(lay, ctypes.byref(wi), ctypes.byref(hi))
        if draw:
            cp.cairo.cairo_set_source_rgba(self._ctx, rgba[0], rgba[1], rgba[2], rgba[3])
            cp.cairo.cairo_move_to(self._ctx, float(x), float(y))
            cp.pangocairo.pango_cairo_show_layout(self._ctx, lay)
        return wi.value, hi.value

    def _text_size(self, text: str, font_desc: int) -> Tuple[int, int]:
        cp = self.cp
        lay = self._layout
        cp.pango.pango_layout_set_font_description(lay, font_desc)
        cp.pango.pango_layout_set_width(lay, -1)
        cp.pango.pango_layout_set_ellipsize(lay, PANGO_ELLIPSIZE_NONE)
        cp.pango.pango_layout_set_text(lay, text.encode("utf-8"), -1)
        wi = ctypes.c_int(0)
        hi = ctypes.c_int(0)
        cp.pango.pango_layout_get_pixel_size(lay, ctypes.byref(wi), ctypes.byref(hi))
        return wi.value, hi.value

    def write_png(self, out_path: str) -> None:
        """Writes the most recently rendered frame surface to a PNG file (for diagnostics/tests)."""
        if self._surf:
            rc = self.cp.cairo.cairo_surface_write_to_png(self._surf, out_path.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cairo_surface_write_to_png failed with status {rc}")


class CairoFrameRenderer(_CairoCanvasBase):
    """Renders full-screen player frames onto an ARGB32 numpy buffer and tracks mouse hit zones."""

    PLAYHEAD_FRAC = 0.50
    SPEC_WINDOW_SEC = 12.0
    MAX_VISIBLE_STEMS = 6
    MAX_CACHED_STEM_SURFACES = 24

    def __init__(
        self,
        controller: PlayerController,
        logical_w: int = 1920,
        logical_h: int = 1080,
        phys_w: Optional[int] = None,
        phys_h: Optional[int] = None,
    ) -> None:
        super().__init__(
            logical_w=logical_w,
            logical_h=logical_h,
            phys_w=phys_w,
            phys_h=phys_h,
        )
        self.controller = controller

        # Cached stem code surfaces keyed by (mvt_index, stem_name, surf_w, tier, page_idx)
        self._stem_surfaces: OrderedDict[
            Tuple[int, str, int, str, int], _PreRenderedStemSurface
        ] = OrderedDict()
        self._stem_scroll: Dict[Tuple[int, str], float] = {}
        self._stem_wheel_offset: Dict[Tuple[int, str], float] = {}
        self._stem_energy_smooth: Dict[Tuple[int, str], float] = {}
        self.stem_page_offset: int = 0
        self._selected_stems: Dict[int, List[str]] = {}

        # UI hit-test rectangles in logical coordinates: (x, y, w, h)
        self.scrubber_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self.spec_plot_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self.copy_btn_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.span_pill_rects: List[Tuple[float, float, float, float, float]] = []  # (x, y, w, h, start_sec)
        self.audio_pill_rects: List[Dict[str, Any]] = []
        self.stem_pill_rects: List[Dict[str, Any]] = []
        self.stem_panel_hit: List[Dict[str, Any]] = []
        self._last_spec_t_left: float = 0.0

    def close(self) -> None:
        for surf_obj in self._stem_surfaces.values():
            surf_obj.destroy()
        self._stem_surfaces.clear()
        self._close_canvas()

    def reset_wheel_offsets(self) -> None:
        self._stem_wheel_offset.clear()

    def scroll_stem_at(self, mx: float, my: float, wheel_y: float) -> bool:
        for ph in self.stem_panel_hit:
            rx, ry, rw, rh = ph["rect"]
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                key = (ph["mvt_index"], ph["stem_name"])
                cur = self._stem_wheel_offset.get(key, 0.0)
                self._stem_wheel_offset[key] = max(-200.0, min(200.0, cur - wheel_y * 3.0))
                return True
        return False

    def _get_stem_surface(
        self,
        mvt_index: int,
        trace: MovementTrace,
        stem: StemTrace,
        col_w: float,
        center_line: float,
    ) -> _PreRenderedStemSurface:
        surf_w = max(140, int(round(col_w)))
        tier = _pick_code_tier(col_w)
        page_idx, win_start, win_end = _PreRenderedStemSurface.page_bounds(
            stem, len(trace.source_lines), center_line
        )
        key = (mvt_index, stem.name, surf_w, tier, page_idx)
        cached = self._stem_surfaces.get(key)
        if cached is not None:
            self._stem_surfaces.move_to_end(key)
            return cached
        # Prune stale widths/tiers for the same (mvt_index, stem_name)
        stale_keys = [
            k
            for k in self._stem_surfaces
            if k[0] == mvt_index and k[1] == stem.name and (k[2] != surf_w or k[3] != tier)
        ]
        for sk in stale_keys:
            self._stem_surfaces.pop(sk).destroy()
        built = _PreRenderedStemSurface(
            self.cp, trace, stem, surf_w, tier, win_start, win_end
        )
        self._stem_surfaces[key] = built
        while len(self._stem_surfaces) > self.MAX_CACHED_STEM_SURFACES:
            _old_k, old_surf = self._stem_surfaces.popitem(last=False)
            old_surf.destroy()
        return built

    # -- Hit-testing -----------------------------------------------------------
    def hit_test_span_pill(self, mx: float, my: float) -> Optional[float]:
        for rx, ry, rw, rh, span_start in self.span_pill_rects:
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                return span_start
        return None

    def hit_test_scrubber(self, mx: float, my: float) -> Optional[float]:
        sx, sy, sw, sh = self.scrubber_rect
        if sx - 10 <= mx <= sx + sw + 10 and sy - 4 <= my <= sy + sh + 8:
            frac = max(0.0, min(1.0, (mx - sx) / max(1.0, sw)))
            return frac * self.controller.total_seconds
        return None

    def hit_test_spectrogram(self, mx: float, my: float) -> Optional[float]:
        px, py, pw, ph = self.spec_plot_rect
        if px <= mx <= px + pw and py <= my <= py + ph:
            frac = (mx - px) / max(1.0, pw)
            t = self._last_spec_t_left + frac * self.SPEC_WINDOW_SEC
            return max(0.0, min(self.controller.total_seconds, t))
        return None

    def hit_test_copy_btn(self, mx: float, my: float) -> bool:
        bx, by, bw, bh = self.copy_btn_rect
        return bx <= mx <= bx + bw and by <= my <= by + bh

    def hit_test_audio_pill(self, mx: float, my: float) -> Optional[Dict[str, Any]]:
        for pill in self.audio_pill_rects:
            rx, ry, rw, rh = pill["rect"]
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                return pill
        return None

    def hit_test_stem_pill(self, mx: float, my: float) -> Optional[Dict[str, Any]]:
        for pill in self.stem_pill_rects:
            rx, ry, rw, rh = pill["rect"]
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                return pill
        return None

    def _get_visible_stem_indices(self, mvt_index: int, stems: Sequence[StemTrace]) -> List[int]:
        n_total = len(stems)
        if n_total == 0:
            return []
        sel = self._selected_stems.get(mvt_index)
        if sel:
            sel_set = set(sel)
            chosen = [i for i, s in enumerate(stems) if s.name in sel_set]
            if chosen:
                return chosen[: self.MAX_VISIBLE_STEMS]
        if n_total <= self.MAX_VISIBLE_STEMS:
            self.stem_page_offset = 0
            return list(range(n_total))
        self.stem_page_offset = self.stem_page_offset % n_total
        return [(self.stem_page_offset + i) % n_total for i in range(self.MAX_VISIBLE_STEMS)]

    def toggle_stem(
        self, mvt_index: int, stems: Sequence[StemTrace], stem_name: str, solo: bool = False
    ) -> Optional[str]:
        valid_names = {s.name for s in stems}
        if stem_name not in valid_names:
            return None
        cur_indices = self._get_visible_stem_indices(mvt_index, stems)
        cur_names = [stems[i].name for i in cur_indices]
        if solo:
            if cur_names == [stem_name]:
                return self.reset_stem_selection(mvt_index, stems)
            self._selected_stems[mvt_index] = [stem_name]
            return f"Solo stem: {stem_name}"
        if stem_name in cur_names:
            if len(cur_names) <= 1:
                return "At least 1 stem must stay visible"
            self._selected_stems[mvt_index] = [n for n in cur_names if n != stem_name]
            return f"Hidden stem: {stem_name}"
        if len(cur_names) >= self.MAX_VISIBLE_STEMS:
            next_names = cur_names[1:] + [stem_name]
            self._selected_stems[mvt_index] = next_names
            return f"Showing {stem_name} (max {self.MAX_VISIBLE_STEMS} stems)"
        self._selected_stems[mvt_index] = cur_names + [stem_name]
        return f"Showing stem: {stem_name}"

    def reset_stem_selection(self, mvt_index: int, stems: Sequence[StemTrace]) -> str:
        self._selected_stems.pop(mvt_index, None)
        self.stem_page_offset = 0
        n_total = len(stems)
        n_show = min(n_total, self.MAX_VISIBLE_STEMS)
        if n_total > self.MAX_VISIBLE_STEMS:
            return f"Showing {n_show}/{n_total} stems"
        return "Showing all stems"

    def cycle_stem_page(self, delta: int, snap: PlayerSnapshot) -> None:
        self._selected_stems.pop(snap.movement.index, None)
        self.stem_page_offset += int(delta)

    def hit_test_stem_line(self, mx: float, my: float) -> Optional[Tuple[str, int]]:
        for ph in self.stem_panel_hit:
            rx, ry, rw, rh = ph["vp_rect"]
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                ln = int(round((my - ph["offset_y"] - _PreRenderedStemSurface.TOP_PAD) / ph["line_h"])) + 1
                max_ln = ph["max_line"]
                if 1 <= ln <= max_ln:
                    return (ph["stem_name"], ln)
        return None

    # -- Full Frame Render -----------------------------------------------------
    def render_frame(self, abs_seconds: Optional[float] = None) -> PlayerSnapshot:
        snap = self.controller.snapshot_at(abs_seconds)
        self.controller.spectrogram.prefetch_around(snap.abs_seconds, window_sec=self.SPEC_WINDOW_SEC)

        c = self.cp.cairo
        ctx = self._ctx
        W = float(self.logical_w)
        H = float(self.logical_h)
        sx = self.phys_w / W
        sy = self.phys_h / H

        c.cairo_save(ctx)
        try:
            c.cairo_scale(ctx, sx, sy)

            # Background
            c.cairo_set_source_rgb(ctx, *C_BG)
            c.cairo_paint(ctx)

            margin = 18.0
            header_h = 62.0
            footer_h = 84.0
            avail_h = max(200.0, H - header_h - footer_h - 3 * 12.0)
            spec_h = max(150.0, round(avail_h * 0.34))
            stems_h = max(150.0, avail_h - spec_h)

            spec_y = header_h + 10.0
            stems_y = spec_y + spec_h + 12.0
            footer_y = H - footer_h - 10.0

            self._draw_header(snap, W, header_h)
            self._draw_spectrogram_panel(snap, margin, spec_y, W - 2 * margin, spec_h)
            self._draw_stems_area(snap, margin, stems_y, W - 2 * margin, stems_h)
            self._draw_footer(snap, margin, footer_y, W - 2 * margin, footer_h)

            c.cairo_surface_flush(self._surf)
        finally:
            c.cairo_restore(ctx)
        return snap

    def _draw_header(self, snap: PlayerSnapshot, W: float, header_h: float) -> None:
        c = self.cp.cairo
        ctx = self._ctx

        c.cairo_set_source_rgb(ctx, *C_HEADER)
        c.cairo_rectangle(ctx, 0.0, 0.0, W, header_h)
        c.cairo_fill(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_move_to(ctx, 0.0, header_h + 0.5)
        c.cairo_line_to(ctx, W, header_h + 0.5)
        c.cairo_stroke(ctx)

        # Row 1: Play state pill + Title + Bar/Beat/Meter + Time + Copy Ref button
        play_lbl = "▶ PLAYING" if snap.playing else ("⇄ SCRUBBING" if snap.scrubbing else "⏸ PAUSED")
        pill_col = C_GOLD if snap.playing else (C_TEAL if snap.scrubbing else C_MUTED)
        pw_txt, _ = self._text_size(play_lbl, self._f_sm)
        pill_w = pw_txt + 20.0
        self._rounded_rect(18.0, 8.0, pill_w, 24.0, 5.0)
        if snap.playing:
            c.cairo_set_source_rgba(ctx, pill_col[0], pill_col[1], pill_col[2], 0.92)
            c.cairo_fill(ctx)
            self._text(18.0 + pill_w * 0.5, 12.0, play_lbl, self._f_sm, (*C_BG, 1.0), align="center")
        else:
            c.cairo_set_source_rgba(ctx, 0.12, 0.14, 0.21, 0.95)
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, pill_col[0], pill_col[1], pill_col[2], 0.75)
            c.cairo_set_line_width(ctx, 1.1)
            c.cairo_stroke(ctx)
            self._text(18.0 + pill_w * 0.5, 12.0, play_lbl, self._f_sm, (*pill_col, 0.96), align="center")

        if snap.movement_count > 1:
            title_str = f"{snap.movement.index}/{snap.movement_count} · {snap.movement.name}"
        else:
            title_str = snap.movement.name
        self._text(28.0 + pill_w, 9.0, title_str, self._f_title, (*C_GOLD, 0.96), max_w=W * 0.26)

        # Center Bar / Beat / BPM / Meter cluster
        pos = snap.position
        bar_pill_txt = f"BAR {pos.bar}  ·  BEAT {format_beat_in_bar(pos)}"
        if pos.in_tail:
            bar_pill_txt += f"  (+{pos.tail_seconds:.1f}s tail)"
        bw, _ = self._text_size(bar_pill_txt, self._f_hero)
        box_w = bw + 26.0
        bx = W * 0.44 - box_w * 0.5
        self._rounded_rect(bx, 6.0, box_w, 27.0, 6.0)
        c.cairo_set_source_rgba(ctx, 0.11, 0.14, 0.22, 0.96)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_GOLD, 0.65)
        c.cairo_set_line_width(ctx, 1.1)
        c.cairo_stroke(ctx)
        self._text(bx + box_w * 0.5, 10.0, bar_pill_txt, self._f_hero, (*C_IVORY, 0.98), align="center")

        meta_txt = (
            f"beat {pos.beat:.1f} / {snap.trace.meter_map.total_beats:.0f}   ·   "
            f"{pos.bpm:.0f} BPM   ·   {pos.ts_num}/{pos.ts_den}"
        )
        self._text(bx + box_w + 14.0, 12.0, meta_txt, self._f_sm, (*C_TEAL, 0.94))

        # Copy Ref button & Time on top-right
        now_mono = time.monotonic()
        toast_active = now_mono < self.toast_until and bool(self.toast_text)
        btn_txt = self.toast_text if toast_active else "Copy Ref [c]"
        btn_col = C_GREEN if toast_active else C_GOLD
        btw, _ = self._text_size(btn_txt, self._f_xs)
        btn_w = btw + 20.0
        btn_x = W - 18.0 - btn_w
        self.copy_btn_rect = (btn_x, 8.0, btn_w, 24.0)
        self._rounded_rect(btn_x, 8.0, btn_w, 24.0, 5.0)
        c.cairo_set_source_rgba(ctx, 0.10, 0.13, 0.20, 0.95)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, btn_col[0], btn_col[1], btn_col[2], 0.85)
        c.cairo_set_line_width(ctx, 1.1)
        c.cairo_stroke(ctx)
        self._text(btn_x + btn_w * 0.5, 13.0, btn_txt, self._f_xs, (*btn_col, 0.98), align="center")

        mvt_dur = (
            snap.total_seconds
            if snap.movement_count <= 1
            else (snap.movement.duration_seconds or snap.total_seconds)
        )
        time_txt = f"{format_mmss(snap.rel_seconds)} / {format_mmss(mvt_dur)}"
        if snap.movement_count > 1:
            time_txt += f"   [Suite {format_mmss(snap.abs_seconds, False)} / {format_mmss(snap.total_seconds, False)}]"
        self._text(btn_x - 14.0, 11.0, time_txt, self._f_md, (*C_IVORY, 0.96), align="right")

        # Row 2: Active Section (DSL or Comment) + Live Agent Ref string
        if snap.section is not None:
            sec_tag = "SECTION (comment):" if snap.section.kind == "comment" else "SECTION:"
            sw_t, _ = self._text(18.0, 39.0, sec_tag, self._f_xs, (*C_MUTED, 0.90))
            self._text(
                18.0 + sw_t + 8.0,
                38.0,
                snap.section.name,
                self._f_sm,
                (*C_GOLD, 0.96),
                max_w=W * 0.48,
            )
        else:
            self._text(18.0, 39.0, "SECTION: —", self._f_xs, (*C_DIM, 0.85))

        self._text(
            W - 18.0,
            39.0,
            f"Ref: {snap.agent_ref}",
            self._f_xs,
            (*C_MUTED, 0.92),
            align="right",
            max_w=W * 0.48,
        )

    def _draw_spectrogram_panel(
        self, snap: PlayerSnapshot, sx: float, sy: float, sw: float, sh: float
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        spec = self.controller.spectrogram

        self._panel_box(sx, sy, sw, sh, hdr_h=32.0)
        tw, _ = self._text(sx + 14.0, sy + 9.0, "LOG-FREQUENCY SPECTROGRAM", self._f_md, (*C_IVORY, 0.95))
        spec_sub = f"{spec.f_min:.0f} Hz – {spec.f_max / 1000.0:.1f} kHz  ·  240 log bins  ·  click to seek"
        tw_sub, _ = self._text(
            sx + 14.0 + tw + 12.0,
            sy + 11.0,
            spec_sub,
            self._f_xs,
            (*C_MUTED, 0.88),
        )
        if snap.is_backup_active and snap.active_slot is not None:
            self._text(
                sx + 14.0 + tw + 12.0 + tw_sub + 14.0,
                sy + 11.0,
                f"[{snap.active_slot.slot_index}] {snap.active_slot.filename}",
                self._f_xs,
                (*C_TEAL, 0.96),
                max_w=max(60.0, sw * 0.25),
            )
        # Legend with crisp Cairo hairlines (right-aligned in spectrogram header)
        leg_r = sx + sw - 14.0
        w_sec_leg, _ = self._text(leg_r, sy + 11.0, "Section / Bar grid", self._f_xs, (*C_MUTED, 0.88), align="right")
        lx_sec = leg_r - w_sec_leg - 8.0
        dash_leg = (ctypes.c_double * 2)(3.0, 2.5)
        c.cairo_save(ctx)
        c.cairo_set_dash(ctx, dash_leg, 2, 0.0)
        c.cairo_set_source_rgba(ctx, *C_GOLD, 0.90)
        c.cairo_set_line_width(ctx, 1.4)
        c.cairo_move_to(ctx, lx_sec, sy + 10.0)
        c.cairo_line_to(ctx, lx_sec, sy + 23.0)
        c.cairo_stroke(ctx)
        c.cairo_restore(ctx)

        leg_ph_r = lx_sec - 16.0
        w_ph_leg, _ = self._text(leg_ph_r, sy + 11.0, "Playhead", self._f_xs, (*C_MUTED, 0.88), align="right")
        lx_ph = leg_ph_r - w_ph_leg - 8.0
        c.cairo_set_source_rgba(ctx, *C_IVORY, 0.95)
        c.cairo_set_line_width(ctx, 1.8)
        c.cairo_move_to(ctx, lx_ph, sy + 10.0)
        c.cairo_line_to(ctx, lx_ph, sy + 23.0)
        c.cairo_stroke(ctx)

        axis_w = 50.0
        px = sx + axis_w
        py = sy + 38.0
        pw = max(60.0, sw - axis_w - 14.0)
        ph = max(40.0, sh - 46.0)
        self.spec_plot_rect = (px, py, pw, ph)

        c.cairo_set_source_rgb(ctx, *C_SPEC_BG)
        c.cairo_rectangle(ctx, px, py, pw, ph)
        c.cairo_fill(ctx)

        win_sec = self.SPEC_WINDOW_SEC
        playhead_x = px + pw * self.PLAYHEAD_FRAC
        px_per_sec = pw / win_sec
        t_left_abs = snap.abs_seconds - win_sec * self.PLAYHEAD_FRAC
        t_right_abs = t_left_abs + win_sec
        self._last_spec_t_left = t_left_abs

        # Clip to spectrogram plot box and composite visible tiles
        c.cairo_save(ctx)
        c.cairo_rectangle(ctx, px, py, pw, ph)
        c.cairo_clip(ctx)

        ti_lo = max(0, int(math.floor(t_left_abs / spec.tile_seconds)))
        ti_hi = min(spec.total_tiles - 1, int(math.floor(max(0.0, t_right_abs) / spec.tile_seconds)))
        tile_surfs_to_free: List[Tuple[int, SpectrogramTile]] = []
        try:
            for ti in range(ti_lo, ti_hi + 1):
                tile = spec.get_tile(ti)
                tsurf = c.cairo_image_surface_create_for_data(
                    tile.argb32.ctypes.data_as(ctypes.c_void_p),
                    CAIRO_FORMAT_ARGB32,
                    tile.n_cols,
                    tile.n_bins,
                    tile.n_cols * 4,
                )
                tile_surfs_to_free.append((tsurf, tile))
                tile_x = px + (tile.start_sec - t_left_abs) * px_per_sec
                c.cairo_save(ctx)
                c.cairo_translate(ctx, tile_x, py)
                c.cairo_scale(ctx, (tile.duration_sec * px_per_sec) / float(tile.n_cols), ph / float(tile.n_bins))
                c.cairo_set_source_surface(ctx, tsurf, 0.0, 0.0)
                pat = c.cairo_get_source(ctx)
                c.cairo_pattern_set_filter(pat, CAIRO_FILTER_BILINEAR)
                c.cairo_paint(ctx)
                c.cairo_restore(ctx)
        finally:
            for tsurf, _tile_ref in tile_surfs_to_free:
                c.cairo_surface_destroy(tsurf)

        # Dim lookahead region to the right of playhead
        c.cairo_set_source_rgba(ctx, C_SPEC_BG[0], C_SPEC_BG[1], C_SPEC_BG[2], 0.42)
        c.cairo_rectangle(ctx, playhead_x, py, (px + pw) - playhead_x, ph)
        c.cairo_fill(ctx)

        # Bar downbeat grid lines for the active movement
        mvt_start = snap.movement.suite_start
        t_left_rel = t_left_abs - mvt_start
        t_right_rel = t_right_abs - mvt_start
        mm = snap.trace.meter_map
        b_idx = max(0, bisect.bisect_left(mm.bar_downbeat_secs, t_left_rel))
        dash_bar = (ctypes.c_double * 2)(2.0, 5.0)
        last_bar_lbl_x = -1e9
        while b_idx < len(mm.bar_downbeats):
            bar_num, _bt, b_sec = mm.bar_downbeats[b_idx]
            if b_sec > t_right_rel:
                break
            bx = px + (b_sec - t_left_rel) * px_per_sec
            if px <= bx <= px + pw:
                is_four = (bar_num - 1) % 4 == 0
                c.cairo_save(ctx)
                c.cairo_set_dash(ctx, dash_bar, 2, 0.0)
                c.cairo_set_source_rgba(ctx, *C_MUTED, 0.30 if is_four else 0.14)
                c.cairo_set_line_width(ctx, 0.9 if is_four else 0.7)
                c.cairo_move_to(ctx, bx, py)
                c.cairo_line_to(ctx, bx, py + ph)
                c.cairo_stroke(ctx)
                c.cairo_restore(ctx)
                if (is_four or px_per_sec > 55.0) and bx - last_bar_lbl_x >= 56.0:
                    self._text(bx + 3.0, py + ph - 14.0, f"B{bar_num}", self._f_xs, (*C_MUTED, 0.65))
                    last_bar_lbl_x = bx
            b_idx += 1

        # Section markers & staggered pills
        dash_sec = (ctypes.c_double * 2)(5.0, 4.0)
        row_edge = [-1e9, -1e9]
        for sec in snap.trace.sections:
            ex = px + (sec.start_sec - t_left_rel) * px_per_sec
            if not (px - 30.0 <= ex <= px + pw + 30.0):
                continue
            c.cairo_save(ctx)
            c.cairo_set_dash(ctx, dash_sec, 2, 0.0)
            c.cairo_set_source_rgba(ctx, *C_GOLD, 0.78)
            c.cairo_set_line_width(ctx, 1.3)
            c.cairo_move_to(ctx, ex, py)
            c.cairo_line_to(ctx, ex, py + ph)
            c.cairo_stroke(ctx)
            c.cairo_restore(ctx)

            lbl = sec.name if len(sec.name) <= 34 else (sec.name[:32] + "…")
            tw_s, th_s = self._text_size(lbl, self._f_xs)
            pill_x, pill_w_s = ex + 5.0, tw_s + 12.0
            row = 0 if pill_x >= row_edge[0] + 8.0 else 1
            row_edge[row] = pill_x + pill_w_s
            tag_y = py + 6.0 + row * 22.0
            self._rounded_rect(pill_x, tag_y, pill_w_s, th_s + 5.0, 4.0)
            c.cairo_set_source_rgba(ctx, 0.05, 0.06, 0.10, 0.90)
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, *C_GOLD, 0.78)
            c.cairo_set_line_width(ctx, 0.9)
            c.cairo_stroke(ctx)
            self._text(pill_x + 6.0, tag_y + 2.5, lbl, self._f_xs, (*C_GOLD, 0.96))

        # Crisp ivory playhead hairline
        c.cairo_set_source_rgba(ctx, *C_IVORY, 0.92)
        c.cairo_set_line_width(ctx, 1.6)
        c.cairo_move_to(ctx, playhead_x, py)
        c.cairo_line_to(ctx, playhead_x, py + ph)
        c.cairo_stroke(ctx)

        c.cairo_restore(ctx)  # end spectrogram clip

        # Border & Frequency Y-axis ticks
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_rectangle(ctx, px + 0.5, py + 0.5, pw - 1.0, ph - 1.0)
        c.cairo_stroke(ctx)

        for hz, lbl in (
            (30.0, "30"),
            (60.0, "60"),
            (125.0, "125"),
            (250.0, "250"),
            (500.0, "500"),
            (1000.0, "1k"),
            (2000.0, "2k"),
            (4000.0, "4k"),
        ):
            if not (spec.f_min <= hz <= spec.f_max):
                continue
            frac = (math.log(hz) - spec.log_min) / (spec.log_max - spec.log_min)
            yh = py + ph * (1.0 - frac)
            c.cairo_set_source_rgb(ctx, *C_BORDER)
            c.cairo_move_to(ctx, px - 4.0, yh)
            c.cairo_line_to(ctx, px, yh)
            c.cairo_stroke(ctx)
            self._text(px - 7.0, yh - 6.5, lbl, self._f_xs, (*C_MUTED, 0.85), align="right")

    def _draw_stem_selector_bar(
        self,
        snap: PlayerSnapshot,
        vis_indices: Sequence[int],
        ax: float,
        ay: float,
        aw: float,
    ) -> float:
        c = self.cp.cairo
        ctx = self._ctx
        stems = snap.trace.stems
        states = snap.stem_states
        mvt_idx = snap.movement.index
        n_total = len(stems)
        vis_set = set(vis_indices)
        is_custom = mvt_idx in self._selected_stems

        pill_h = 20.0
        pad_x = 10.0
        pad_y = 5.0
        gap_x = 6.0
        gap_y = 5.0

        lbl_txt = f"STEMS {len(vis_indices)}/{n_total}"
        lbl_w, _ = self._text_size(lbl_txt, self._f_xs)

        all_txt = "All"
        all_tw, _ = self._text_size(all_txt, self._f_xs)
        all_w = all_tw + 14.0

        # Precompute pill placements (wrapping up to 3 rows if many stems)
        cur_x = ax + pad_x + lbl_w + 10.0
        cur_y = ay + pad_y
        all_rect = (cur_x, cur_y, all_w, pill_h)
        cur_x += all_w + 10.0

        placed: List[Tuple[int, float, float, float, float]] = []
        row_idx = 0
        max_rows = 3
        max_x = ax + aw - pad_x
        for st_i, stem in enumerate(stems):
            tw_s, _ = self._text_size(stem.name, self._f_xs)
            pw = min(190.0, tw_s + 24.0)
            if cur_x + pw > max_x and cur_x > ax + pad_x + 2.0:
                if row_idx + 1 >= max_rows:
                    break
                row_idx += 1
                cur_x = ax + pad_x
                cur_y += pill_h + gap_y
            placed.append((st_i, cur_x, cur_y, pw, pill_h))
            cur_x += pw + gap_x

        bar_h = (cur_y - ay) + pill_h + pad_y

        # Draw selector bar container
        self._rounded_rect(ax, ay, aw, bar_h, 7.0)
        c.cairo_set_source_rgb(ctx, *C_PANEL)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)

        # Left label
        self._text(
            ax + pad_x,
            ay + pad_y + 3.0,
            lbl_txt,
            self._f_xs,
            (*(C_GOLD if is_custom else C_MUTED), 0.92),
        )

        hx, hy = self.hover_xy if self.hover_xy is not None else (-1e9, -1e9)

        # "All" reset pill
        ax0, ay0, aw0, ah0 = all_rect
        all_hover = ax0 <= hx <= ax0 + aw0 and ay0 <= hy <= ay0 + ah0
        all_active = not is_custom
        self._rounded_rect(ax0, ay0, aw0, ah0, 4.0)
        c.cairo_set_source_rgba(
            ctx,
            *(0.15, 0.18, 0.27, 0.95) if (all_active or all_hover) else (0.08, 0.10, 0.15, 0.85),
        )
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(
            ctx,
            *(C_GOLD if all_active else C_BORDER),
            0.85 if (all_active or all_hover) else 0.60,
        )
        c.cairo_set_line_width(ctx, 1.0 if all_active else 0.85)
        c.cairo_stroke(ctx)
        self._text(
            ax0 + aw0 * 0.5,
            ay0 + 3.0,
            all_txt,
            self._f_xs,
            (*(C_GOLD if all_active else C_MUTED), 0.96 if (all_active or all_hover) else 0.80),
            align="center",
        )
        self.stem_pill_rects.append({
            "rect": all_rect,
            "action": "reset",
            "mvt_index": mvt_idx,
        })

        # Individual stem toggle pills
        row0_right = ax0 + aw0
        for st_i, px, py, pw, ph in placed:
            stem = stems[st_i]
            state = states[st_i]
            color = STEM_COLORS[st_i % len(STEM_COLORS)]
            is_sel = st_i in vis_set
            is_hover = px <= hx <= px + pw and py <= hy <= py + ph
            if py == ay + pad_y:
                row0_right = max(row0_right, px + pw)

            self._rounded_rect(px, py, pw, ph, 4.0)
            if is_sel:
                c.cairo_set_source_rgba(
                    ctx,
                    min(1.0, color[0] * 0.16 + (0.12 if is_hover else 0.08)),
                    min(1.0, color[1] * 0.16 + (0.12 if is_hover else 0.08)),
                    min(1.0, color[2] * 0.16 + (0.14 if is_hover else 0.10)),
                    0.96,
                )
            else:
                c.cairo_set_source_rgba(
                    ctx,
                    *(0.12, 0.14, 0.21, 0.92) if is_hover else (0.08, 0.09, 0.14, 0.82),
                )
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(
                ctx,
                *(color if is_sel else C_BORDER),
                0.88 if is_sel else (0.95 if is_hover else 0.55),
            )
            c.cairo_set_line_width(ctx, 1.1 if is_sel else 0.85)
            c.cairo_stroke(ctx)

            dot_alpha = 0.98 if state.playing else (0.68 if is_sel else 0.30)
            c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], dot_alpha)
            c.cairo_arc(ctx, px + 9.0, py + ph * 0.5, 3.0 if state.playing else 2.4, 0.0, 2.0 * math.pi)
            c.cairo_fill(ctx)

            self._text(
                px + 16.0,
                py + 3.0,
                stem.name,
                self._f_xs,
                (*(C_IVORY if is_sel else C_MUTED), 0.96 if is_sel else (0.88 if is_hover else 0.68)),
                max_w=pw - 20.0,
            )
            self.stem_pill_rects.append({
                "rect": (px, py, pw, ph),
                "action": "toggle",
                "stem_name": stem.name,
                "mvt_index": mvt_idx,
            })

        # Subtle right-aligned interaction hint on row 0 when space permits
        hint_txt = "Click: toggle · Right-click/Shift: solo"
        hint_w, _ = self._text_size(hint_txt, self._f_xs)
        if row0_right + 16.0 + hint_w <= ax + aw - pad_x:
            self._text(
                ax + aw - pad_x,
                ay + pad_y + 3.0,
                hint_txt,
                self._f_xs,
                (*C_DIM, 0.90),
                align="right",
            )

        return bar_h

    def _draw_audio_switcher_bar(
        self,
        snap: PlayerSnapshot,
        ax: float,
        ay: float,
        aw: float,
    ) -> float:
        c = self.cp.cairo
        ctx = self._ctx
        slots = snap.audio_slots
        active_idx = snap.active_slot.slot_index if snap.active_slot is not None else 1

        pill_h = 20.0
        pad_x = 10.0
        pad_y = 5.0
        gap_x = 6.0
        gap_y = 5.0

        lbl_txt = f"AUDIO {active_idx}/{len(slots)}"
        lbl_w, _ = self._text_size(lbl_txt, self._f_xs)

        cur_x = ax + pad_x + lbl_w + 10.0
        cur_y = ay + pad_y
        placed: List[Tuple[Any, str, float, float, float, float]] = []
        row_idx = 0
        max_rows = 2
        max_x = ax + aw - pad_x
        for slot in slots:
            key_tag = "0" if slot.slot_index == 10 else str(slot.slot_index)
            pill_lbl = f"[{key_tag}] {slot.filename}"
            tw_p, _ = self._text_size(pill_lbl, self._f_xs)
            pw = min(240.0, tw_p + 16.0)
            if cur_x + pw > max_x and cur_x > ax + pad_x + 2.0:
                if row_idx + 1 >= max_rows:
                    break
                row_idx += 1
                cur_x = ax + pad_x
                cur_y += pill_h + gap_y
            placed.append((slot, pill_lbl, cur_x, cur_y, pw, pill_h))
            cur_x += pw + gap_x

        bar_h = (cur_y - ay) + pill_h + pad_y

        self._rounded_rect(ax, ay, aw, bar_h, 7.0)
        c.cairo_set_source_rgb(ctx, *C_PANEL)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)

        self._text(
            ax + pad_x,
            ay + pad_y + 3.0,
            lbl_txt,
            self._f_xs,
            (*(C_TEAL if snap.is_backup_active else C_GOLD), 0.94),
        )

        hx, hy = self.hover_xy if self.hover_xy is not None else (-1e9, -1e9)
        row0_right = ax + pad_x + lbl_w
        for slot, pill_lbl, px, py, pw, ph in placed:
            is_cur = slot.slot_index == active_idx
            is_hover = px <= hx <= px + pw and py <= hy <= py + ph
            accent = C_GOLD if slot.is_primary else C_TEAL
            if py == ay + pad_y:
                row0_right = max(row0_right, px + pw)

            self._rounded_rect(px, py, pw, ph, 4.0)
            if is_cur:
                c.cairo_set_source_rgba(
                    ctx,
                    min(1.0, accent[0] * 0.18 + 0.08),
                    min(1.0, accent[1] * 0.18 + 0.08),
                    min(1.0, accent[2] * 0.18 + 0.10),
                    0.96,
                )
            else:
                c.cairo_set_source_rgba(
                    ctx,
                    *(0.12, 0.14, 0.21, 0.92) if is_hover else (0.08, 0.09, 0.14, 0.82),
                )
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(
                ctx,
                *(accent if is_cur else C_BORDER),
                0.90 if is_cur else (0.95 if is_hover else 0.55),
            )
            c.cairo_set_line_width(ctx, 1.15 if is_cur else 0.85)
            c.cairo_stroke(ctx)

            self._text(
                px + 8.0,
                py + 3.0,
                pill_lbl,
                self._f_xs,
                (*(accent if is_cur else (C_IVORY if is_hover else C_MUTED)), 0.98 if is_cur else 0.85),
                max_w=pw - 14.0,
            )
            self.audio_pill_rects.append({
                "rect": (px, py, pw, ph),
                "slot_index": slot.slot_index,
                "filename": slot.filename,
            })

        hint_txt = "Keys 1–9/0 or click to A/B"
        hint_w, _ = self._text_size(hint_txt, self._f_xs)
        if row0_right + 16.0 + hint_w <= ax + aw - pad_x:
            self._text(
                ax + aw - pad_x,
                ay + pad_y + 3.0,
                hint_txt,
                self._f_xs,
                (*C_DIM, 0.90),
                align="right",
            )

        return bar_h

    def _draw_backup_playback_panel(
        self,
        snap: PlayerSnapshot,
        ax: float,
        ay: float,
        aw: float,
        ah: float,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        slot = snap.active_slot
        fname = slot.filename if slot is not None else "backup"
        slot_num = slot.slot_index if slot is not None else 2
        key_tag = "0" if slot_num == 10 else str(slot_num)
        sr, ch, fmt_lbl = snap.active_reader_info
        ch_lbl = "Mono" if ch == 1 else ("Stereo" if ch == 2 else f"{ch} ch")
        sr_lbl = f"{sr / 1000.0:.1f} kHz" if sr % 1000 != 0 else f"{sr // 1000} kHz"

        hdr_h = 34.0
        self._panel_box(ax, ay, aw, ah, hdr_h=hdr_h)

        # Header: Slot badge + Backup title + [1] return hint
        badge_txt = f"SLOT [{key_tag}] · BACKUP"
        btw, _ = self._text_size(badge_txt, self._f_xs)
        bw = btw + 14.0
        self._rounded_rect(ax + 12.0, ay + 7.0, bw, 20.0, 4.0)
        c.cairo_set_source_rgba(ctx, C_TEAL[0] * 0.18 + 0.06, C_TEAL[1] * 0.18 + 0.06, C_TEAL[2] * 0.18 + 0.08, 0.96)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_TEAL, 0.85)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)
        self._text(ax + 12.0 + bw * 0.5, ay + 10.0, badge_txt, self._f_xs, (*C_TEAL, 0.98), align="center")

        self._text(
            ax + 22.0 + bw,
            ay + 9.0,
            fname,
            self._f_md,
            (*C_IVORY, 0.96),
            max_w=max(80.0, aw * 0.45),
        )
        self._text(
            ax + aw - 14.0,
            ay + 11.0,
            "[1] Return to primary & DSL scrollers",
            self._f_xs,
            (*C_GOLD, 0.92),
            align="right",
        )

        # Centered body: filename, duration/format metadata, timeline note, and return hint
        cy = ay + hdr_h + max(24.0, (ah - hdr_h) * 0.28)
        cx = ax + aw * 0.5

        self._text(cx, cy, fname, self._f_title, (*C_TEAL, 0.98), align="center", max_w=aw - 64.0)

        prim_dur = self.controller.primary_duration_seconds
        dur_delta = snap.total_seconds - prim_dur
        delta_str = ""
        if abs(dur_delta) >= 0.05:
            sign = "+" if dur_delta > 0 else "-"
            delta_str = f"  ({sign}{abs(dur_delta):.1f}s vs primary)"
        meta_line = (
            f"{fmt_lbl}   ·   {sr_lbl}   ·   {ch_lbl}   ·   "
            f"Duration {format_mmss(snap.total_seconds)}{delta_str}"
        )
        self._text(cx, cy + 36.0, meta_line, self._f_sm, (*C_IVORY, 0.92), align="center", max_w=aw - 64.0)

        ctx_line = (
            "Bar, Beat, BPM, Meter, bar grid, and Section markers follow current song.py  ·  "
            "Spectrogram renders active backup audio"
        )
        self._text(cx, cy + 66.0, ctx_line, self._f_xs, (*C_MUTED, 0.88), align="center", max_w=aw - 64.0)

        prim_fn = snap.audio_slots[0].filename if snap.audio_slots else "primary"
        hint_line = f"Press [1] (or click [1] {prim_fn} above) to return to primary audio & DSL stem scrollers"
        htw, hth = self._text_size(hint_line, self._f_xs)
        pill_w = min(aw - 48.0, htw + 26.0)
        pill_y = cy + 98.0
        if pill_y + hth + 14.0 <= ay + ah - 10.0:
            self._rounded_rect(cx - pill_w * 0.5, pill_y, pill_w, hth + 12.0, 5.0)
            c.cairo_set_source_rgba(ctx, 0.10, 0.13, 0.20, 0.94)
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, *C_GOLD, 0.65)
            c.cairo_set_line_width(ctx, 1.0)
            c.cairo_stroke(ctx)
            self._text(
                cx,
                pill_y + 6.0,
                hint_line,
                self._f_xs,
                (*C_GOLD, 0.95),
                align="center",
                max_w=pill_w - 16.0,
            )

    def _draw_stems_area(
        self, snap: PlayerSnapshot, ax: float, ay: float, aw: float, ah: float
    ) -> None:
        self.stem_panel_hit.clear()
        self.stem_pill_rects.clear()
        self.audio_pill_rects.clear()

        cur_y = ay
        cur_h = ah
        if self.controller.has_audio_switcher:
            abar_h = self._draw_audio_switcher_bar(snap, ax, cur_y, aw)
            cur_y += abar_h + 8.0
            cur_h = max(80.0, cur_h - abar_h - 8.0)

        if snap.is_backup_active:
            self._draw_backup_playback_panel(snap, ax, cur_y, aw, cur_h)
            return

        stems = snap.trace.stems
        states = snap.stem_states

        if not stems:
            self._panel_box(ax, cur_y, aw, cur_h, hdr_h=34.0)
            self._text(ax + 16.0, cur_y + 10.0, "DSL SCORE", self._f_md, (*C_MUTED, 0.9))
            msg = (
                "External audio playback — no Monochord DSL script found alongside this audio file."
                if snap.trace.script_path is None
                else "No audible note or sample events scheduled in script."
            )
            self._text(ax + aw * 0.5, cur_y + cur_h * 0.48, msg, self._f_sm, (*C_MUTED, 0.85), align="center")
            return

        n_total = len(stems)
        vis_indices = self._get_visible_stem_indices(snap.movement.index, stems)

        panels_y = cur_y
        panels_h = cur_h
        if n_total >= 2:
            bar_h = self._draw_stem_selector_bar(snap, vis_indices, ax, cur_y, aw)
            bar_gap = 8.0
            panels_y = cur_y + bar_h + bar_gap
            panels_h = max(80.0, cur_h - bar_h - bar_gap)

        n_vis = len(vis_indices)
        gap = 14.0 if n_vis <= 4 else 10.0
        col_w = (aw - gap * (n_vis - 1)) / float(n_vis)

        for slot_i, st_i in enumerate(vis_indices):
            stem = stems[st_i]
            state = states[st_i]
            col_x = ax + slot_i * (col_w + gap)
            color = STEM_COLORS[st_i % len(STEM_COLORS)]
            self._draw_single_stem_panel(
                snap=snap,
                stem=stem,
                state=state,
                color=color,
                cx=col_x,
                cy=panels_y,
                cw=col_w,
                ch=panels_h,
                page_hint=(f"{st_i + 1}/{n_total} [Tab]" if n_total > self.MAX_VISIBLE_STEMS and slot_i == n_vis - 1 else None),
            )

    def _draw_single_stem_panel(
        self,
        snap: PlayerSnapshot,
        stem: StemTrace,
        state: ActiveStemState,
        color: Tuple[float, float, float],
        cx: float,
        cy: float,
        cw: float,
        ch: float,
        page_hint: Optional[str] = None,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        mvt_idx = snap.movement.index
        key = (mvt_idx, stem.name)

        # Smooth energy level & smooth vertical statement scroll
        prev_e = self._stem_energy_smooth.get(key, 0.0)
        cur_e = state.level if state.level >= prev_e else (prev_e * 0.82 + state.level * 0.18)
        self._stem_energy_smooth[key] = cur_e

        target_ln = 0.5 * (state.stmt_start + state.stmt_end)
        prev_scroll = self._stem_scroll.get(key, target_ln)
        if abs(target_ln - prev_scroll) > 60.0 or snap.scrubbing:
            cur_scroll = target_ln
        else:
            cur_scroll = prev_scroll + (target_ln - prev_scroll) * 0.22
        self._stem_scroll[key] = cur_scroll
        wheel_off = self._stem_wheel_offset.get(key, 0.0)
        eff_scroll = cur_scroll + wheel_off

        hdr_h = 34.0
        self._panel_box(cx, cy, cw, ch, hdr_h=hdr_h)

        # Stem Header: colored status dot + stem name + line number + mini energy meter
        dot_alpha = 0.98 if state.playing else 0.42
        c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], dot_alpha)
        c.cairo_arc(ctx, cx + 15.0, cy + 17.0, 4.2 if state.playing else 3.2, 0.0, 2.0 * math.pi)
        c.cairo_fill(ctx)

        tw_nm, _ = self._text(
            cx + 25.0,
            cy + 9.0,
            stem.name,
            self._f_md,
            (*(color if state.playing else C_MUTED), 0.98 if state.playing else 0.78),
            max_w=cw * 0.52,
        )
        line_lbl = f"L{state.line}" + ("" if state.playing else " · resting")
        self._text(
            cx + 25.0 + tw_nm + 10.0,
            cy + 11.0,
            line_lbl,
            self._f_xs,
            (*C_MUTED, 0.88 if state.playing else 0.55),
            max_w=max(20.0, cw - tw_nm - 105.0),
        )

        # Mini horizontal level bar in header right
        meter_w = 46.0
        meter_x = cx + cw - meter_w - 12.0
        meter_y = cy + 14.0
        self._rounded_rect(meter_x, meter_y, meter_w, 6.0, 3.0)
        c.cairo_set_source_rgba(ctx, 0.14, 0.16, 0.24, 0.9)
        c.cairo_fill(ctx)
        if cur_e > 0.02:
            fill_w = max(3.0, min(meter_w, cur_e * meter_w))
            self._rounded_rect(meter_x, meter_y, fill_w, 6.0, 3.0)
            c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], 0.95)
            c.cairo_fill(ctx)

        if page_hint:
            self._text(meter_x - 8.0, cy + 11.0, page_hint, self._f_xs, (*C_GOLD, 0.9), align="right")

        # Viewport for pre-rendered syntax-highlighted stem surface
        surf_obj = self._get_stem_surface(mvt_idx, snap.trace, stem, cw - 4.0, eff_scroll)
        lh = float(surf_obj.line_h)
        vp_x, vp_y = cx + 2.0, cy + hdr_h + 2.0
        vp_w, vp_h = cw - 4.0, max(20.0, ch - hdr_h - 4.0)

        anchor_y = vp_y + vp_h * 0.42
        rel_idx = eff_scroll - surf_obj.start_line
        offset_y = anchor_y - (_PreRenderedStemSurface.TOP_PAD + (rel_idx + 0.5) * lh)

        self.stem_panel_hit.append({
            "mvt_index": mvt_idx,
            "stem_name": stem.name,
            "rect": (cx, cy, cw, ch),
            "vp_rect": (vp_x, vp_y, vp_w, vp_h),
            "offset_y": offset_y - (surf_obj.start_line - 1) * lh,
            "line_h": lh,
            "max_line": len(snap.trace.source_lines),
        })

        c.cairo_save(ctx)
        c.cairo_rectangle(ctx, vp_x, vp_y, vp_w, vp_h)
        c.cairo_clip(ctx)

        # Active AST statement highlight box
        s0_rel = state.stmt_start - surf_obj.start_line
        s1_rel = state.stmt_end - surf_obj.start_line
        y0 = offset_y + _PreRenderedStemSurface.TOP_PAD + s0_rel * lh - 1.5
        y1 = offset_y + _PreRenderedStemSurface.TOP_PAD + (s1_rel + 1) * lh + 1.5
        strength = 1.0 if state.playing else 0.35
        if y1 >= vp_y and y0 <= vp_y + vp_h:
            c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], 0.13 * strength + 0.02)
            c.cairo_rectangle(ctx, vp_x, y0, vp_w, y1 - y0)
            c.cairo_fill(ctx)
            c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], 0.92 * strength)
            c.cairo_rectangle(ctx, vp_x + 1.5, y0, 3.5 if state.playing else 2.2, y1 - y0)
            c.cairo_fill(ctx)

        # Blit pre-rendered code surface
        c.cairo_set_source_surface(ctx, surf_obj.surf, vp_x, offset_y)
        c.cairo_paint(ctx)

        if not state.playing:
            c.cairo_set_source_rgba(ctx, C_PANEL[0], C_PANEL[1], C_PANEL[2], 0.32)
            c.cairo_rectangle(ctx, vp_x, vp_y, vp_w, vp_h)
            c.cairo_fill(ctx)

        # Top & bottom smooth edge fades
        for ya, yb, a0, a1 in (
            (vp_y, vp_y + 28.0, 0.95, 0.0),
            (vp_y + vp_h - 32.0, vp_y + vp_h, 0.0, 0.95),
        ):
            grad = c.cairo_pattern_create_linear(0.0, ya, 0.0, yb)
            c.cairo_pattern_add_color_stop_rgba(grad, 0.0, C_PANEL[0], C_PANEL[1], C_PANEL[2], a0)
            c.cairo_pattern_add_color_stop_rgba(grad, 1.0, C_PANEL[0], C_PANEL[1], C_PANEL[2], a1)
            c.cairo_set_source(ctx, grad)
            c.cairo_rectangle(ctx, vp_x, ya, vp_w, yb - ya)
            c.cairo_fill(ctx)
            c.cairo_pattern_destroy(grad)

        c.cairo_restore(ctx)

    def _draw_footer(
        self, snap: PlayerSnapshot, fx: float, fy: float, fw: float, fh: float
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        self.span_pill_rects.clear()

        self._panel_box(fx, fy, fw, fh, hdr_h=0.0)

        pad_x = 18.0
        bar_x = fx + pad_x
        bar_w = max(80.0, fw - 2 * pad_x)
        total_dur = max(0.001, snap.total_seconds)

        # Row 1 inside footer: Suite Movements or Track Sections span ruler
        ruler_y = fy + 9.0
        ruler_h = 20.0
        if snap.movement_count > 1:
            mvts = self.controller.target.movements
            for i, m in enumerate(mvts):
                t0 = m.suite_start
                t1 = mvts[i + 1].suite_start if i + 1 < len(mvts) else total_dur
                x0 = bar_x + (t0 / total_dur) * bar_w
                x1 = bar_x + (t1 / total_dur) * bar_w
                mw = max(4.0, x1 - x0 - 2.0)
                is_cur = m.index == snap.movement.index
                self._rounded_rect(x0, ruler_y, mw, ruler_h, 4.0)
                c.cairo_set_source_rgba(
                    ctx,
                    *(0.16, 0.19, 0.29, 0.95) if is_cur else (0.09, 0.11, 0.16, 0.85),
                )
                c.cairo_fill_preserve(ctx)
                c.cairo_set_source_rgba(ctx, *(C_GOLD if is_cur else C_BORDER), 0.80 if is_cur else 0.55)
                c.cairo_set_line_width(ctx, 1.0 if is_cur else 0.8)
                c.cairo_stroke(ctx)
                if mw >= 24.0:
                    lbl = f"{m.index}. {m.name}" if mw >= 42.0 else str(m.index)
                    self._text(
                        x0 + 6.0,
                        ruler_y + 3.0,
                        lbl,
                        self._f_xs,
                        (*(C_GOLD if is_cur else C_MUTED), 0.96 if is_cur else 0.80),
                        max_w=mw - 10.0,
                    )
                self.span_pill_rects.append((x0, ruler_y, mw, ruler_h, t0))
        elif snap.trace.sections:
            secs = snap.trace.sections
            for s in secs:
                if s.start_sec >= total_dur:
                    continue
                x0 = bar_x + (s.start_sec / total_dur) * bar_w
                x1 = bar_x + (min(total_dur, s.end_sec) / total_dur) * bar_w
                sw_s = min(max(4.0, x1 - x0 - 2.0), (bar_x + bar_w) - x0)
                is_cur = snap.section is not None and snap.section.start_sec == s.start_sec
                self._rounded_rect(x0, ruler_y, sw_s, ruler_h, 4.0)
                c.cairo_set_source_rgba(
                    ctx,
                    *(0.16, 0.19, 0.29, 0.95) if is_cur else (0.09, 0.11, 0.16, 0.85),
                )
                c.cairo_fill_preserve(ctx)
                c.cairo_set_source_rgba(ctx, *(C_GOLD if is_cur else C_BORDER), 0.80 if is_cur else 0.55)
                c.cairo_set_line_width(ctx, 1.0 if is_cur else 0.8)
                c.cairo_stroke(ctx)
                if sw_s >= 40.0:
                    self._text(
                        x0 + 6.0,
                        ruler_y + 3.0,
                        s.name,
                        self._f_xs,
                        (*(C_GOLD if is_cur else C_MUTED), 0.96 if is_cur else 0.82),
                        max_w=sw_s - 10.0,
                    )
                self.span_pill_rects.append((x0, ruler_y, sw_s, ruler_h, s.start_sec))
        else:
            self._text(bar_x, ruler_y + 3.0, "TIMELINE BUFFER (click or drag to scrub)", self._f_xs, (*C_MUTED, 0.85))

        # Row 2 inside footer: Draggable Timeline Scrubber Track (separated from ruler pills above)
        track_y = fy + 38.0
        track_h = 12.0
        self.scrubber_rect = (bar_x, track_y - 3.0, bar_w, track_h + 6.0)

        self._rounded_rect(bar_x, track_y, bar_w, track_h, 6.0)
        c.cairo_set_source_rgba(ctx, 0.11, 0.13, 0.20, 0.98)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_BORDER, 0.9)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)

        prog_frac = max(0.0, min(1.0, snap.abs_seconds / total_dur))
        prog_w = prog_frac * bar_w
        if prog_w > 1.5:
            self._rounded_rect(bar_x, track_y, max(track_h, prog_w), track_h, 6.0)
            grad = c.cairo_pattern_create_linear(bar_x, 0.0, bar_x + prog_w, 0.0)
            c.cairo_pattern_add_color_stop_rgba(grad, 0.0, C_GOLD[0] * 0.72, C_GOLD[1] * 0.72, C_GOLD[2] * 0.72, 0.95)
            c.cairo_pattern_add_color_stop_rgba(grad, 1.0, C_GOLD[0], C_GOLD[1], C_GOLD[2], 0.98)
            c.cairo_set_source(ctx, grad)
            c.cairo_fill(ctx)
            c.cairo_pattern_destroy(grad)

        # Playhead knob
        knob_x = bar_x + prog_w
        knob_y = track_y + track_h * 0.5
        c.cairo_set_source_rgba(ctx, *C_IVORY, 0.98)
        c.cairo_arc(ctx, knob_x, knob_y, 7.5 if snap.scrubbing else 6.5, 0.0, 2.0 * math.pi)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_BG, 0.9)
        c.cairo_set_line_width(ctx, 1.8)
        c.cairo_stroke(ctx)

        # Hover time tooltip on scrubber
        if self.hover_xy is not None:
            hx, hy = self.hover_xy
            sx_r, sy_r, sw_r, sh_r = self.scrubber_rect
            if sx_r <= hx <= sx_r + sw_r and sy_r - 6.0 <= hy <= sy_r + sh_r + 6.0:
                h_sec = max(0.0, min(total_dur, ((hx - bar_x) / bar_w) * total_dur))
                h_mvt = self.controller.movement_at(h_sec)
                h_tr = self.controller.get_trace(h_mvt)
                h_pos = h_tr.meter_map.position_at(max(0.0, h_sec - h_mvt.suite_start))
                tip = f"Bar {h_pos.bar}.{int(h_pos.beat_in_bar)} · {format_mmss(h_sec)}"
                ttw, tth = self._text_size(tip, self._f_xs)
                tx = max(bar_x, min(bar_x + bar_w - ttw - 12.0, hx - (ttw + 12.0) * 0.5))
                ty = track_y - tth - 10.0
                self._rounded_rect(tx, ty, ttw + 12.0, tth + 5.0, 4.0)
                c.cairo_set_source_rgba(ctx, 0.05, 0.06, 0.10, 0.95)
                c.cairo_fill_preserve(ctx)
                c.cairo_set_source_rgba(ctx, *C_TEAL, 0.85)
                c.cairo_set_line_width(ctx, 0.9)
                c.cairo_stroke(ctx)
                self._text(tx + 6.0, ty + 2.5, tip, self._f_xs, (*C_IVORY, 0.98))

        # Row 3 inside footer: Hotkeys
        hk_y = fy + 60.0
        hotkeys = (
            "[Space] Play/Stop    [←/→] ±5s    [↑/↓] ±1 Bar    [A/D] Section    "
            "[W/S] Movement    [1-9/0] Audio    [Click Stem / c] Copy Ref    "
            "[F11] Fullscreen    [q / Esc] Quit"
        )
        self._text(fx + fw * 0.5, hk_y, hotkeys, self._f_xs, (*C_MUTED, 0.88), align="center", max_w=fw - 24.0)


# ---------------------------------------------------------------------------
# 4. Sample-Accurate SDL2 Seekable Audio Transport
# ---------------------------------------------------------------------------


def _build_cli_pcm_command(sr: int) -> Optional[List[str]]:
    """Builds a seek-capable raw stereo S16_LE pipe command (`pw-cat`/`paplay`/`aplay`) when SDL audio is unavailable."""
    if os.environ.get("SDL_AUDIODRIVER", "").lower() == "dummy":
        return None
    if shutil.which("pw-cat"):
        return ["pw-cat", "-p", "--rate", str(sr), "--channels", "2", "--format", "s16", "-"]
    if shutil.which("paplay"):
        return ["paplay", "--raw", f"--rate={sr}", "--channels=2", "--format=s16le"]
    if shutil.which("aplay"):
        return ["aplay", "-q", "-t", "raw", "-r", str(sr), "-c", "2", "-f", "S16_LE"]
    return None


class SDLSeekableAudio:
    """Streams float32 stereo slices from `SeekableWavReader` via `SDL_QueueAudio` (or CLI pipe fallback) with instant seek."""

    CHUNK_FRAMES = 2048
    TARGET_QUEUE_SEC = 0.115  # ~115 ms queued ahead for low-latency scrub + underrun safety
    FADE_MS = 3.5

    def __init__(self, sdl_lib: _SDLLib, wav_reader: SeekableWavReader) -> None:
        self._sdl = sdl_lib.sdl
        self.reader = wav_reader
        self.sr = wav_reader.sample_rate
        self.total_frames = wav_reader.n_frames
        self._frame_bytes = 8  # stereo float32 = 2 * 4 bytes

        self._dev_id: int = 0
        self._open_sdl_device(self.sr)

        self._cli_cmd: Optional[List[str]] = (
            _build_cli_pcm_command(self.sr) if self._dev_id == 0 else None
        )
        self._cli_proc: Optional[subprocess.Popen] = None
        self._cli_thread: Optional[threading.Thread] = None
        self._cli_stop: Optional[threading.Event] = None

        self._anchor_frame = 0
        self._feed_cursor = 0
        self._queued_frames = 0
        self._playing = False
        self._needs_fade_in = True
        self._wall_anchor_time = time.monotonic()
        self._wall_anchor_sec = 0.0

        self._fade_ramp = self._build_fade_ramp(self.sr)

    def _build_fade_ramp(self, sr: int) -> np.ndarray:
        fade_len = max(8, int(round(sr * (self.FADE_MS / 1000.0))))
        return (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float32)))[:, None]

    def _open_sdl_device(self, sr: int) -> None:
        desired = _SDLAudioSpec(
            freq=int(sr),
            format=AUDIO_F32LSB,
            channels=2,
            silence=0,
            samples=1024,
            padding=0,
            size=0,
            callback=None,
            userdata=None,
        )
        obtained = _SDLAudioSpec()
        if self._sdl.SDL_InitSubSystem(SDL_INIT_AUDIO) == 0:
            dev = self._sdl.SDL_OpenAudioDevice(
                None, 0, ctypes.byref(desired), ctypes.byref(obtained), 0
            )
            if dev != 0:
                self._dev_id = int(dev)

    def swap_reader(self, new_reader: SeekableWavReader, current_sec: float) -> None:
        """Swaps the active audio reader in flight at `current_sec` with a 3.5 ms raised-cosine ramp.

        Keeps the open SDL audio device when sample rate matches, and reopens it seamlessly
        when the sample rate differs.
        """
        if self._dev_id == 0:
            self._stop_cli_pipe()
        old_sr = self.sr
        self.reader = new_reader
        self.total_frames = new_reader.n_frames
        if new_reader.sample_rate != old_sr:
            self.sr = new_reader.sample_rate
            self._fade_ramp = self._build_fade_ramp(self.sr)
            if self._dev_id != 0:
                self._sdl.SDL_PauseAudioDevice(self._dev_id, 1)
                self._sdl.SDL_ClearQueuedAudio(self._dev_id)
                self._sdl.SDL_CloseAudioDevice(self._dev_id)
                self._dev_id = 0
                self._open_sdl_device(self.sr)
                if self._dev_id == 0:
                    self._cli_cmd = _build_cli_pcm_command(self.sr)
            else:
                self._cli_cmd = _build_cli_pcm_command(self.sr)
        self.seek(current_sec)

    @property
    def has_hardware_audio(self) -> bool:
        return self._dev_id != 0 or self._cli_cmd is not None

    def _stop_cli_pipe(self) -> None:
        ev = self._cli_stop
        if ev is not None:
            ev.set()
        proc = self._cli_proc
        self._cli_proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=0.2)
                except OSError:
                    pass
            except OSError:
                pass
        thr = self._cli_thread
        self._cli_thread = None
        if thr is not None and thr.is_alive():
            thr.join(timeout=0.3)
        self._cli_stop = None

    def _start_cli_pipe(self, start_sec: float) -> None:
        self._stop_cli_pipe()
        if not self._cli_cmd:
            return
        start_f = max(0, min(self.total_frames, int(round(start_sec * self.sr))))
        if start_f >= self.total_frames:
            return
        try:
            proc = subprocess.Popen(
                self._cli_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._cli_cmd = None
            return

        stop_ev = threading.Event()
        self._cli_proc = proc
        self._cli_stop = stop_ev
        self._wall_anchor_sec = start_f / float(max(1, self.sr))
        self._wall_anchor_time = time.monotonic()

        reader = self.reader
        total_frames = self.total_frames
        fade_ramp = self._fade_ramp

        def _feed() -> None:
            cur = start_f
            first = True
            stdin = proc.stdin
            if stdin is None:
                return
            try:
                while not stop_ev.is_set() and cur < total_frames:
                    chunk = reader.read_stereo_f32(cur, 1024)
                    got = len(chunk)
                    if got <= 0:
                        break
                    if first:
                        m = min(got, len(fade_ramp))
                        chunk = chunk.copy()
                        chunk[:m] *= fade_ramp[:m]
                        first = False
                    pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2")
                    stdin.write(pcm16.tobytes())
                    cur += got
                stdin.flush()
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stdin.close()
                except OSError:
                    pass

        thr = threading.Thread(target=_feed, name="monochord-cli-audio", daemon=True)
        self._cli_thread = thr
        thr.start()

    def set_playing(self, playing: bool, current_sec: float) -> None:
        if playing == self._playing:
            return
        f_cur = float(current_sec)
        safe_sec = max(0.0, min(self.reader.duration_seconds, f_cur)) if math.isfinite(f_cur) else 0.0
        self._playing = bool(playing)
        if self._dev_id != 0:
            if playing:
                self.seek(safe_sec)
                self._pump_chunks()
                self._sdl.SDL_PauseAudioDevice(self._dev_id, 0)
            else:
                self._sdl.SDL_PauseAudioDevice(self._dev_id, 1)
                self._sdl.SDL_ClearQueuedAudio(self._dev_id)
                f = max(0, min(self.total_frames, int(round(safe_sec * self.sr))))
                self._anchor_frame = f
                self._feed_cursor = f
                self._queued_frames = 0
                self._needs_fade_in = True
        else:
            self._wall_anchor_sec = safe_sec
            self._wall_anchor_time = time.monotonic()
            if playing:
                self._start_cli_pipe(safe_sec)
            else:
                self._stop_cli_pipe()

    def seek(self, seconds: float) -> None:
        f_sec = float(seconds)
        if not math.isfinite(f_sec):
            return
        clamped_s = max(0.0, min(self.reader.duration_seconds, f_sec))
        frame = max(0, min(self.total_frames, int(round(clamped_s * self.sr))))
        if self._dev_id != 0:
            self._sdl.SDL_ClearQueuedAudio(self._dev_id)
            self._anchor_frame = frame
            self._feed_cursor = frame
            self._queued_frames = 0
            self._needs_fade_in = True
            if self._playing:
                self._pump_chunks()
                self._sdl.SDL_PauseAudioDevice(self._dev_id, 0)
        else:
            self._wall_anchor_sec = clamped_s
            self._wall_anchor_time = time.monotonic()
            if self._playing:
                self._start_cli_pipe(clamped_s)

    def _pump_chunks(self) -> None:
        if self._dev_id == 0 or not self._playing:
            return
        queued_bytes = int(self._sdl.SDL_GetQueuedAudioSize(self._dev_id))
        queued_f = queued_bytes // self._frame_bytes
        target_f = int(self.TARGET_QUEUE_SEC * self.sr)

        while queued_f < target_f and self._feed_cursor < self.total_frames:
            chunk = self.reader.read_stereo_f32(self._feed_cursor, self.CHUNK_FRAMES)
            got = len(chunk)
            if got <= 0:
                self._feed_cursor = self.total_frames
                break
            chunk = np.clip(chunk, -1.0, 1.0)
            if self._needs_fade_in:
                m = min(got, len(self._fade_ramp))
                chunk[:m] *= self._fade_ramp[:m]
                self._needs_fade_in = False
            n_bytes = got * self._frame_bytes
            self._sdl.SDL_QueueAudio(
                self._dev_id,
                chunk.ctypes.data_as(ctypes.c_void_p),
                n_bytes,
            )
            self._feed_cursor += got
            self._queued_frames += got
            queued_f += got

    def poll_position(self) -> Tuple[float, bool]:
        """Feeds audio queue and returns `(current_seconds, reached_eof)`."""
        if not self._playing:
            if self._dev_id != 0:
                return self._anchor_frame / float(max(1, self.sr)), False
            return self._wall_anchor_sec, False

        if self._dev_id != 0:
            self._pump_chunks()
            rem_bytes = int(self._sdl.SDL_GetQueuedAudioSize(self._dev_id))
            rem_frames = rem_bytes // self._frame_bytes
            played_f = self._anchor_frame + max(0, self._queued_frames - rem_frames)
            played_f = min(self.total_frames, played_f)
            eof = self._feed_cursor >= self.total_frames and rem_frames == 0
            if eof:
                self._playing = False
                self._sdl.SDL_PauseAudioDevice(self._dev_id, 1)
            return played_f / float(max(1, self.sr)), eof

        elapsed = time.monotonic() - self._wall_anchor_time
        cur_s = self._wall_anchor_sec + elapsed
        if cur_s >= self.reader.duration_seconds:
            cur_s = self.reader.duration_seconds
            self._wall_anchor_sec = cur_s
            self._playing = False
            self._stop_cli_pipe()
            return cur_s, True
        return cur_s, False

    def close(self) -> None:
        self._stop_cli_pipe()
        if self._dev_id != 0:
            self._sdl.SDL_PauseAudioDevice(self._dev_id, 1)
            self._sdl.SDL_ClearQueuedAudio(self._dev_id)
            self._sdl.SDL_CloseAudioDevice(self._dev_id)
            self._dev_id = 0
        self._sdl.SDL_QuitSubSystem(SDL_INIT_AUDIO)


def _copy_to_clipboard(sdl_lib: _SDLLib, text: str) -> None:
    """Copies `text` via SDL2 and (on Wayland) `wl-copy` without leaving unreaped child processes."""
    raw = text.encode("utf-8")
    sdl_lib.sdl.SDL_SetClipboardText(raw)
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        try:
            subprocess.run(
                ["wl-copy"],
                input=raw,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass


# ---------------------------------------------------------------------------
# 5. Main Interactive SDL2 Window & Event Loop
# ---------------------------------------------------------------------------


def _dispatch_keydown(
    ksym: int,
    kmod: int,
    repeat: int,
    controller: PlayerController,
    ui_renderer: CairoFrameRenderer,
    sync_seek: Any,
    switch_slot: Any,
    toggle_play: Any,
    copy_ref: Any,
    toggle_fullscreen: Any,
) -> bool:
    """Dispatches a single SDL_KEYDOWN event. Returns `False` when the user requests quit."""
    shift = bool(kmod & KMOD_SHIFT)

    if ksym in (SDLK_q, SDLK_ESCAPE) and not repeat:
        return False
    if ksym == SDLK_SPACE and not repeat:
        toggle_play()
    elif ksym == SDLK_LEFT:
        sync_seek(controller.position_seconds - (15.0 if shift else 5.0))
    elif ksym == SDLK_RIGHT:
        sync_seek(controller.position_seconds + (15.0 if shift else 5.0))
    elif ksym == SDLK_UP:
        sync_seek(controller.jump_bars(1))
    elif ksym == SDLK_DOWN:
        sync_seek(controller.jump_bars(-1))
    elif ksym == SDLK_a:
        sync_seek(controller.jump_section(-1))
    elif ksym == SDLK_d:
        sync_seek(controller.jump_section(1))
    elif ksym == SDLK_w:
        sync_seek(controller.jump_movement(1))
    elif ksym == SDLK_s:
        sync_seek(controller.jump_movement(-1))
    elif ksym == SDLK_r and not repeat:
        ui_renderer.reset_wheel_offsets()
    elif ksym == SDLK_HOME:
        sync_seek(0.0)
    elif ksym == SDLK_END:
        sync_seek(controller.total_seconds)
    elif ksym == SDLK_TAB and not repeat:
        if not controller.is_backup_active:
            ui_renderer.cycle_stem_page(-1 if shift else 1, controller.snapshot_at())
    elif ksym in (SDLK_0, SDLK_KP_0) and not repeat:
        switch_slot(10)
    elif SDLK_1 <= ksym <= SDLK_9 and not repeat:
        switch_slot((ksym - SDLK_1) + 1)
    elif SDLK_KP_1 <= ksym <= SDLK_KP_9 and not repeat:
        switch_slot((ksym - SDLK_KP_1) + 1)
    elif ksym == SDLK_c and not repeat:
        copy_ref()
    elif ksym in (SDLK_F11, SDLK_f) and not repeat:
        toggle_fullscreen()
    return True


def _perform_slot_switch(
    slot_num: int,
    controller: PlayerController,
    audio: Any,
    ui_renderer: Any,
) -> bool:
    """Switches to `slot_num`, swapping audio only when the active slot index actually changes."""
    if not controller.has_audio_switcher:
        return False
    prev_idx = controller.active_slot_index
    ok, msg = controller.switch_audio_slot(slot_num)
    changed = bool(ok and controller.active_slot_index != prev_idx)
    if changed:
        audio.swap_reader(controller.wav_reader, controller.position_seconds)
        ui_renderer.reset_wheel_offsets()
    if msg:
        ui_renderer.set_toast(msg)
    return changed


def run_player_app(
    target: str = ".",
    start_seconds: float = 0.0,
    fullscreen: bool = True,
    max_frames: Optional[int] = None,
    auto_play: bool = True,
) -> int:
    """Resolves `target` and runs the interactive full-screen `monochord play` window."""
    init_start_sec = validate_nonneg_seconds(start_seconds, "--start")
    play_target = resolve_play_target(target)
    cp_check = _get_cp()
    assert cp_check is not None
    sdl_wrap = _get_sdl()
    sdl = sdl_wrap.sdl

    # Prefer native Wayland on Wayland compositors when user hasn't overridden SDL_VIDEODRIVER
    if os.environ.get("WAYLAND_DISPLAY") and "SDL_VIDEODRIVER" not in os.environ:
        sdl.SDL_SetHint(b"SDL_VIDEODRIVER", b"wayland,x11")

    if sdl.SDL_Init(SDL_INIT_VIDEO) != 0:
        err_msg = (sdl.SDL_GetError() or b"unknown SDL_Init error").decode("utf-8", errors="replace")
        raise RuntimeError(
            f"could not initialize graphical display ({err_msg}). "
            "Run inside a desktop Wayland/X11 session."
        )

    window = None
    renderer = None
    texture = None
    tex_size = (0, 0)
    audio: Optional[SDLSeekableAudio] = None
    ui_renderer: Optional[CairoFrameRenderer] = None

    try:
        with PlayerController(
            play_target,
            initial_seconds=init_start_sec,
            background_prefetch=(max_frames is None),
        ) as controller:
            win_flags = SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI
            is_fullscreen = bool(fullscreen)
            if is_fullscreen:
                win_flags |= SDL_WINDOW_FULLSCREEN_DESKTOP

            win_title = f"Monochord Play — {play_target.title}".encode("utf-8")
            window = sdl.SDL_CreateWindow(
                win_title,
                SDL_WINDOWPOS_CENTERED,
                SDL_WINDOWPOS_CENTERED,
                1600,
                940,
                win_flags,
            )
            if not window:
                err_msg = (sdl.SDL_GetError() or b"SDL_CreateWindow failed").decode("utf-8", errors="replace")
                raise RuntimeError(f"failed to create player window: {err_msg}")
            sdl.SDL_SetWindowMinimumSize(window, 800, 520)

            renderer = sdl.SDL_CreateRenderer(
                window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC
            )
            if not renderer:
                renderer = sdl.SDL_CreateRenderer(window, -1, SDL_RENDERER_SOFTWARE)
            if not renderer:
                err_msg = (sdl.SDL_GetError() or b"SDL_CreateRenderer failed").decode("utf-8", errors="replace")
                raise RuntimeError(f"failed to create SDL2 renderer: {err_msg}")

            lw = ctypes.c_int(1600)
            lh = ctypes.c_int(940)
            pw = ctypes.c_int(1600)
            ph = ctypes.c_int(940)
            sdl.SDL_GetWindowSize(window, ctypes.byref(lw), ctypes.byref(lh))
            sdl.SDL_GetRendererOutputSize(renderer, ctypes.byref(pw), ctypes.byref(ph))

            ui_renderer = CairoFrameRenderer(
                controller,
                logical_w=max(640, lw.value),
                logical_h=max(420, lh.value),
                phys_w=max(640, pw.value),
                phys_h=max(420, ph.value),
            )
            audio = SDLSeekableAudio(sdl_wrap, controller.wav_reader)

            if auto_play:
                controller.set_playing(True)
                audio.set_playing(True, controller.position_seconds)

            ev_buf = ctypes.create_string_buffer(64)
            running = True
            frame_count = 0

            def _sync_seek(new_sec: float) -> None:
                clamped = controller.seek(new_sec)
                assert audio is not None
                audio.seek(clamped)
                assert ui_renderer is not None
                ui_renderer.reset_wheel_offsets()

            def _switch_slot(slot_num: int) -> None:
                assert audio is not None
                assert ui_renderer is not None
                _perform_slot_switch(slot_num, controller, audio, ui_renderer)

            def _toggle_play() -> None:
                now_p = controller.toggle_play()
                assert audio is not None
                audio.set_playing(now_p, controller.position_seconds)
                if now_p:
                    assert ui_renderer is not None
                    ui_renderer.reset_wheel_offsets()

            def _copy_ref() -> None:
                snap_now = controller.snapshot_at()
                _copy_to_clipboard(sdl_wrap, snap_now.agent_ref)
                assert ui_renderer is not None
                ui_renderer.set_toast("✓ Copied Ref!")

            def _toggle_fullscreen() -> None:
                nonlocal is_fullscreen
                is_fullscreen = not is_fullscreen
                sdl.SDL_SetWindowFullscreen(
                    window, SDL_WINDOW_FULLSCREEN_DESKTOP if is_fullscreen else 0
                )

            def _win_to_logical(raw_x: int, raw_y: int) -> Tuple[float, float]:
                assert ui_renderer is not None
                sx_m = ui_renderer.logical_w / float(max(1, lw.value))
                sy_m = ui_renderer.logical_h / float(max(1, lh.value))
                return raw_x * sx_m, raw_y * sy_m

            cur_mx_i = ctypes.c_int(0)
            cur_my_i = ctypes.c_int(0)

            while running:
                while sdl.SDL_PollEvent(ev_buf) != 0:
                    ev_type = struct.unpack_from("<I", ev_buf, 0)[0]
                    if ev_type == SDL_QUIT:
                        running = False
                        break

                    if ev_type == SDL_WINDOWEVENT:
                        w_ev = struct.unpack_from("<B", ev_buf, 12)[0]
                        if w_ev in (SDL_WINDOWEVENT_RESIZED, SDL_WINDOWEVENT_SIZE_CHANGED, SDL_WINDOWEVENT_EXPOSED):
                            sdl.SDL_GetWindowSize(window, ctypes.byref(lw), ctypes.byref(lh))
                            sdl.SDL_GetRendererOutputSize(renderer, ctypes.byref(pw), ctypes.byref(ph))
                            ui_renderer.resize(lw.value, lh.value, pw.value, ph.value)

                    elif ev_type == SDL_KEYDOWN:
                        ksym, kmod = struct.unpack_from("<iH", ev_buf, 20)
                        repeat = struct.unpack_from("<B", ev_buf, 13)[0]
                        if not _dispatch_keydown(
                            ksym=ksym,
                            kmod=kmod,
                            repeat=repeat,
                            controller=controller,
                            ui_renderer=ui_renderer,
                            sync_seek=_sync_seek,
                            switch_slot=_switch_slot,
                            toggle_play=_toggle_play,
                            copy_ref=_copy_ref,
                            toggle_fullscreen=_toggle_fullscreen,
                        ):
                            running = False
                            break

                    elif ev_type == SDL_MOUSEBUTTONDOWN:
                        btn = struct.unpack_from("<B", ev_buf, 16)[0]
                        raw_mx, raw_my = struct.unpack_from("<ii", ev_buf, 20)
                        mx, my = _win_to_logical(raw_mx, raw_my)
                        if btn == 1:
                            audio_pill = ui_renderer.hit_test_audio_pill(mx, my)
                            if audio_pill is not None:
                                _switch_slot(audio_pill["slot_index"])
                                continue
                        if btn in (1, 3):
                            stem_pill = ui_renderer.hit_test_stem_pill(mx, my)
                            if stem_pill is not None:
                                snap_now = controller.snapshot_at()
                                if stem_pill["action"] == "reset":
                                    msg = ui_renderer.reset_stem_selection(
                                        snap_now.movement.index, snap_now.trace.stems
                                    )
                                    ui_renderer.set_toast(msg)
                                elif stem_pill["action"] == "toggle":
                                    is_solo = (btn == 3) or bool(sdl.SDL_GetModState() & KMOD_SHIFT)
                                    msg = ui_renderer.toggle_stem(
                                        snap_now.movement.index,
                                        snap_now.trace.stems,
                                        stem_pill["stem_name"],
                                        solo=is_solo,
                                    )
                                    if msg:
                                        ui_renderer.set_toast(msg)
                                continue
                        if btn == 1:
                            if ui_renderer.hit_test_copy_btn(mx, my):
                                _copy_ref()
                            else:
                                pill_t = ui_renderer.hit_test_span_pill(mx, my)
                                if pill_t is not None:
                                    _sync_seek(pill_t)
                                else:
                                    scrub_t = ui_renderer.hit_test_scrubber(mx, my)
                                    if scrub_t is not None:
                                        audio.set_playing(False, scrub_t)
                                        controller.begin_scrub(scrub_t)
                                        ui_renderer.reset_wheel_offsets()
                                        sdl.SDL_CaptureMouse(1)
                                    else:
                                        spec_t = ui_renderer.hit_test_spectrogram(mx, my)
                                        if spec_t is not None:
                                            _sync_seek(spec_t)
                                        else:
                                            stem_hit = ui_renderer.hit_test_stem_line(mx, my)
                                            if stem_hit is not None:
                                                st_nm, st_ln = stem_hit
                                                snap_now = controller.snapshot_at()
                                                script_nm = (
                                                    os.path.basename(snap_now.trace.script_path)
                                                    if snap_now.trace.script_path
                                                    else snap_now.movement.name
                                                )
                                                targeted_ref = (
                                                    f"{script_nm}:{st_ln} (stem '{st_nm}', "
                                                    f"Bar {snap_now.position.bar} "
                                                    f"Beat {format_beat_in_bar(snap_now.position)}, "
                                                    f"{format_mmss(snap_now.rel_seconds)})"
                                                )
                                                _copy_to_clipboard(sdl_wrap, targeted_ref)
                                                ui_renderer.set_toast(f"✓ Copied {st_nm}:L{st_ln}")

                    elif ev_type == SDL_MOUSEMOTION:
                        raw_mx, raw_my = struct.unpack_from("<ii", ev_buf, 20)
                        mx, my = _win_to_logical(raw_mx, raw_my)
                        ui_renderer.hover_xy = (mx, my)
                        if controller.scrubbing:
                            sx_r, _sy_r, sw_r, _sh_r = ui_renderer.scrubber_rect
                            frac = max(0.0, min(1.0, (mx - sx_r) / max(1.0, sw_r)))
                            controller.update_scrub(frac * controller.total_seconds)

                    elif ev_type == SDL_MOUSEBUTTONUP:
                        btn = struct.unpack_from("<B", ev_buf, 16)[0]
                        if btn == 1 and controller.scrubbing:
                            sdl.SDL_CaptureMouse(0)
                            resume = controller.end_scrub()
                            audio.seek(controller.position_seconds)
                            if resume:
                                audio.set_playing(True, controller.position_seconds)

                    elif ev_type == SDL_MOUSEWHEEL:
                        _wx, wy, wdir = struct.unpack_from("<iiI", ev_buf, 16)
                        sdl.SDL_GetMouseState(ctypes.byref(cur_mx_i), ctypes.byref(cur_my_i))
                        wmx, wmy = _win_to_logical(cur_mx_i.value, cur_my_i.value)
                        eff_wy = -wy if wdir == 1 else wy
                        if eff_wy != 0:
                            ui_renderer.scroll_stem_at(wmx, wmy, float(eff_wy))

                if not running:
                    break

                # Advance playhead from hardware audio queue when playing (and not dragging scrubber)
                if controller.playing and not controller.scrubbing:
                    cur_s, eof = audio.poll_position()
                    controller.seek(cur_s)
                    if eof:
                        controller.set_playing(False)

                ui_renderer.render_frame()

                need_size = (ui_renderer.phys_w, ui_renderer.phys_h)
                if texture is None or tex_size != need_size:
                    if texture is not None:
                        sdl.SDL_DestroyTexture(texture)
                    texture = sdl.SDL_CreateTexture(
                        renderer,
                        SDL_PIXELFORMAT_ARGB8888,
                        SDL_TEXTUREACCESS_STREAMING,
                        need_size[0],
                        need_size[1],
                    )
                    tex_size = need_size

                if texture is not None:
                    sdl.SDL_UpdateTexture(
                        texture,
                        None,
                        ui_renderer.pixels.ctypes.data_as(ctypes.c_void_p),
                        need_size[0] * 4,
                    )
                    sdl.SDL_RenderClear(renderer)
                    sdl.SDL_RenderCopy(renderer, texture, None, None)
                    sdl.SDL_RenderPresent(renderer)

                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    break

                # Cap CPU usage when software renderer or dummy driver lacks VSync block
                sdl.SDL_Delay(14)

    finally:
        if audio is not None:
            audio.close()
        if ui_renderer is not None:
            ui_renderer.close()
        if texture is not None:
            sdl.SDL_DestroyTexture(texture)
        if renderer is not None:
            sdl.SDL_DestroyRenderer(renderer)
        if window is not None:
            sdl.SDL_DestroyWindow(window)
        sdl.SDL_Quit()

    return 0


# ---------------------------------------------------------------------------
# 6. Decluttered Suggestion Review UI (`monochord suggest` — Priority 1.3)
# ---------------------------------------------------------------------------

_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@")


def _decision_palette(status: str) -> Tuple[Tuple[float, float, float], str]:
    st = (status or "pending").strip().lower()
    if st == "accepted":
        return C_GREEN, "✔"
    if st == "rejected":
        return C_CORAL, "✘"
    return C_GOLD, "·"


class SDLSuggestAudio:
    """Streams `SuggestController.read_audio_frames` via `SDL_QueueAudio` with instant `flush_epoch` clearing."""

    CHUNK_FRAMES = 1024
    TARGET_QUEUE_SEC = 0.095
    FADE_MS = 3.0

    def __init__(self, sdl_lib: _SDLLib, controller: SuggestController) -> None:
        self._sdl = sdl_lib.sdl
        self.controller = controller
        self.sr = int(controller.sample_rate)
        self._frame_bytes = 8  # stereo float32 = 2 * 4 bytes

        self._dev_id: int = 0
        self._open_sdl_device(self.sr)

        self._cli_cmd: Optional[List[str]] = (
            _build_cli_pcm_command(self.sr) if self._dev_id == 0 else None
        )
        self._cli_proc: Optional[subprocess.Popen] = None
        self._cli_thread: Optional[threading.Thread] = None
        self._cli_stop: Optional[threading.Event] = None

        self._last_flush_epoch: int = controller.flush_epoch
        self._device_unpaused: bool = False
        self._needs_fade_in: bool = True
        self._wall_last_time: float = time.monotonic()
        self.flush_count: int = 0

        fade_len = max(8, int(round(self.sr * (self.FADE_MS / 1000.0))))
        self._fade_ramp = (
            0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_len, dtype=np.float32))
        )[:, None]

    def _open_sdl_device(self, sr: int) -> None:
        desired = _SDLAudioSpec(
            freq=int(sr),
            format=AUDIO_F32LSB,
            channels=2,
            silence=0,
            samples=1024,
            padding=0,
            size=0,
            callback=None,
            userdata=None,
        )
        obtained = _SDLAudioSpec()
        if self._sdl.SDL_InitSubSystem(SDL_INIT_AUDIO) == 0:
            dev = self._sdl.SDL_OpenAudioDevice(
                None, 0, ctypes.byref(desired), ctypes.byref(obtained), 0
            )
            if dev != 0:
                self._dev_id = int(dev)

    def queued_seconds(self) -> float:
        """Returns exact buffered seconds currently sitting in SDL's hardware queue."""
        if self._dev_id == 0:
            return 0.0
        q_bytes = int(self._sdl.SDL_GetQueuedAudioSize(self._dev_id))
        return (q_bytes // self._frame_bytes) / float(max(1, self.sr))

    def arm_fade_in(self) -> None:
        """Arms a short click-free ramp after a hard seek/audition jump (not used on A/B crossfades)."""
        self._needs_fade_in = True

    def _stop_cli_pipe(self) -> None:
        ev = self._cli_stop
        if ev is not None:
            ev.set()
        proc = self._cli_proc
        self._cli_proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=0.2)
                except OSError:
                    pass
            except OSError:
                pass
        thr = self._cli_thread
        self._cli_thread = None
        if thr is not None and thr.is_alive():
            thr.join(timeout=0.3)
        self._cli_stop = None

    def _start_cli_pipe(self) -> None:
        self._stop_cli_pipe()
        if not self._cli_cmd:
            return
        try:
            proc = subprocess.Popen(
                self._cli_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._cli_cmd = None
            return

        stop_ev = threading.Event()
        self._cli_proc = proc
        self._cli_stop = stop_ev
        ctrl = self.controller
        fade_ramp = self._fade_ramp
        apply_fade = self._needs_fade_in
        self._needs_fade_in = False

        def _feed() -> None:
            first = apply_fade
            stdin = proc.stdin
            if stdin is None:
                return
            try:
                while not stop_ev.is_set() and ctrl.playing:
                    chunk = ctrl.read_audio_frames(512)
                    if len(chunk) <= 0:
                        break
                    if first:
                        m = min(len(chunk), len(fade_ramp))
                        chunk = chunk.copy()
                        chunk[:m] *= fade_ramp[:m]
                        first = False
                    pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2")
                    stdin.write(pcm16.tobytes())
                stdin.flush()
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stdin.close()
                except OSError:
                    pass

        thr = threading.Thread(target=_feed, name="monochord-suggest-cli-audio", daemon=True)
        self._cli_thread = thr
        thr.start()

    def sync(self) -> None:
        """Flushes stale queued audio when `controller.flush_epoch` increments and tops up the queue."""
        cur_epoch = self.controller.flush_epoch
        flushed = cur_epoch != self._last_flush_epoch
        if flushed:
            self._last_flush_epoch = cur_epoch
            self.flush_count += 1
            if self._dev_id != 0:
                self._sdl.SDL_ClearQueuedAudio(self._dev_id)
            else:
                self._stop_cli_pipe()
            self._wall_last_time = time.monotonic()

        if self._dev_id != 0:
            if self.controller.playing and not self.controller.scrubbing:
                q_bytes = int(self._sdl.SDL_GetQueuedAudioSize(self._dev_id))
                queued_f = q_bytes // self._frame_bytes
                target_f = max(self.CHUNK_FRAMES, int(round(self.TARGET_QUEUE_SEC * self.sr)))
                while queued_f < target_f and self.controller.playing:
                    chunk = self.controller.read_audio_frames(self.CHUNK_FRAMES)
                    got = len(chunk)
                    if got <= 0:
                        break
                    chunk = np.clip(chunk, -1.0, 1.0)
                    if self._needs_fade_in:
                        m = min(got, len(self._fade_ramp))
                        chunk = chunk.copy()
                        chunk[:m] *= self._fade_ramp[:m]
                        self._needs_fade_in = False
                    self._sdl.SDL_QueueAudio(
                        self._dev_id,
                        chunk.ctypes.data_as(ctypes.c_void_p),
                        got * self._frame_bytes,
                    )
                    queued_f += got
                if queued_f > 0 and not self._device_unpaused:
                    self._sdl.SDL_PauseAudioDevice(self._dev_id, 0)
                    self._device_unpaused = True
            else:
                rem_bytes = int(self._sdl.SDL_GetQueuedAudioSize(self._dev_id))
                if flushed or self.controller.scrubbing or rem_bytes == 0:
                    if self._device_unpaused:
                        self._sdl.SDL_PauseAudioDevice(self._dev_id, 1)
                        self._device_unpaused = False
        else:
            if self.controller.playing and not self.controller.scrubbing:
                if self._cli_cmd is not None:
                    if self._cli_proc is None or self._cli_proc.poll() is not None:
                        self._start_cli_pipe()
                else:
                    now = time.monotonic()
                    dt = max(0.0, min(0.25, now - self._wall_last_time))
                    self._wall_last_time = now
                    n_adv = int(round(dt * self.sr))
                    if n_adv > 0:
                        self.controller.read_audio_frames(n_adv)
                        self._needs_fade_in = False
            else:
                self._stop_cli_pipe()
                self._wall_last_time = time.monotonic()

    def close(self) -> None:
        self._stop_cli_pipe()
        if self._dev_id != 0:
            self._sdl.SDL_PauseAudioDevice(self._dev_id, 1)
            self._sdl.SDL_ClearQueuedAudio(self._dev_id)
            self._sdl.SDL_CloseAudioDevice(self._dev_id)
            self._dev_id = 0
            self._device_unpaused = False
        self._sdl.SDL_QuitSubSystem(SDL_INIT_AUDIO)


class SuggestCairoRenderer(_CairoCanvasBase):
    """Decluttered three-zone `Cairo` + `Pango` renderer for `monochord suggest` (no spectrogram)."""

    MAX_VISIBLE_DIFF_STEMS = 4
    MAX_CACHED_STEM_SURFACES = 24

    def __init__(
        self,
        controller: SuggestController,
        logical_w: int = 1920,
        logical_h: int = 1080,
        phys_w: Optional[int] = None,
        phys_h: Optional[int] = None,
    ) -> None:
        super().__init__(
            logical_w=logical_w,
            logical_h=logical_h,
            phys_w=phys_w,
            phys_h=phys_h,
        )
        self.controller = controller
        self.diff_mode: bool = False
        self.diff_stem_page_offset: int = 0

        # Surface cache keyed by (source_tag, trace_key, stem_name, surf_w, tier, page_idx)
        self._stem_surfaces: OrderedDict[
            Tuple[str, str, str, int, str, int], _PreRenderedStemSurface
        ] = OrderedDict()
        self._stem_scroll: Dict[Tuple[str, str, str], float] = {}
        self._stem_wheel_offset: Dict[str, float] = {}
        self._stem_energy_smooth: Dict[str, float] = {}

        self._list_scroll_px: float = 0.0
        self._list_max_scroll_px: float = 0.0
        self._last_auto_sel_idx: int = -2
        self._rationale_scroll_px: float = 0.0
        self._rationale_max_scroll_px: float = 0.0
        self._diff_scroll_px: float = 0.0
        self._diff_max_scroll_px: float = 0.0
        self._last_selected_id: Optional[str] = None

        # Hit-test rectangles in logical coordinates
        self.play_btn_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.mode_pill_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.copy_btn_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.scrubber_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self.region_pill_rects: List[Dict[str, Any]] = []

        self.sidebar_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.suggestion_list_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.suggestion_row_rects: List[Dict[str, Any]] = []
        self.rationale_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.decision_btn_rects: List[Dict[str, Any]] = []

        self.code_area_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.diff_toggle_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.diff_stem_pill_rects: List[Dict[str, Any]] = []
        self.stem_panel_hit: List[Dict[str, Any]] = []
        self.diff_view_rect: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._last_snap: Optional[SuggestSnapshot] = None

    def close(self) -> None:
        self.clear_surface_cache()
        self._close_canvas()

    def clear_surface_cache(self) -> None:
        for surf_obj in self._stem_surfaces.values():
            surf_obj.destroy()
        self._stem_surfaces.clear()
        self._stem_scroll.clear()

    def reset_scroll_offsets(self) -> None:
        self._stem_wheel_offset.clear()
        self._rationale_scroll_px = 0.0
        self._diff_scroll_px = 0.0

    def reset_wheel_offsets(self) -> None:
        self._stem_wheel_offset.clear()

    @staticmethod
    def has_audible_diff_stems(snap: SuggestSnapshot) -> bool:
        return bool(snap.diff_stems) and any(len(st.events) > 0 for st in snap.diff_stems)

    def is_effective_diff_mode(self, snap: SuggestSnapshot) -> bool:
        if snap.selected is None:
            return False
        return self.diff_mode or not self.has_audible_diff_stems(snap)

    def toggle_diff_mode(self) -> bool:
        self.diff_mode = not self.diff_mode
        self._diff_scroll_px = 0.0
        return self.diff_mode

    def cycle_diff_stem_page(self, delta: int) -> None:
        self.diff_stem_page_offset += int(delta)

    def scroll_diff(self, delta_px: float) -> None:
        self._diff_scroll_px = max(
            0.0, min(self._diff_max_scroll_px, self._diff_scroll_px + float(delta_px))
        )

    def scroll_rationale(self, delta_px: float) -> None:
        self._rationale_scroll_px = max(
            0.0, min(self._rationale_max_scroll_px, self._rationale_scroll_px + float(delta_px))
        )

    def scroll_list(self, delta_px: float) -> None:
        self._list_scroll_px = max(
            0.0, min(self._list_max_scroll_px, self._list_scroll_px + float(delta_px))
        )

    def handle_mouse_wheel(
        self,
        mx: float,
        my: float,
        wheel_y: float,
        snap: Optional[SuggestSnapshot] = None,
    ) -> bool:
        eff_snap = snap if snap is not None else self._last_snap
        step = -float(wheel_y) * 34.0

        lx, ly, lw, lh = self.suggestion_list_rect
        if lw > 0 and lx <= mx <= lx + lw and ly <= my <= ly + lh:
            self.scroll_list(step)
            return True

        rx, ry, rw, rh = self.rationale_rect
        if rw > 0 and rx <= mx <= rx + rw and ry <= my <= ry + rh:
            self.scroll_rationale(step)
            return True

        if eff_snap is not None and self.is_effective_diff_mode(eff_snap):
            dx, dy, dw, dh = self.diff_view_rect
            if dw > 0 and dx <= mx <= dx + dw and dy <= my <= dy + dh:
                self.scroll_diff(step)
                return True

        for ph in self.stem_panel_hit:
            px, py, pw, ph_h = ph["rect"]
            if px <= mx <= px + pw and py <= my <= py + ph_h:
                st_name = ph["stem_name"]
                cur = self._stem_wheel_offset.get(st_name, 0.0)
                self._stem_wheel_offset[st_name] = max(-250.0, min(250.0, cur - float(wheel_y) * 3.0))
                return True
        return False

    # -- Hit-testing -----------------------------------------------------------

    @staticmethod
    def _pt_in_rect(mx: float, my: float, rect: Tuple[float, float, float, float]) -> bool:
        rx, ry, rw, rh = rect
        return rw > 0.0 and rh > 0.0 and rx <= mx <= rx + rw and ry <= my <= ry + rh

    def hit_test_play_btn(self, mx: float, my: float) -> bool:
        return self._pt_in_rect(mx, my, self.play_btn_rect)

    def hit_test_mode_pill(self, mx: float, my: float) -> bool:
        return self._pt_in_rect(mx, my, self.mode_pill_rect)

    def hit_test_copy_btn(self, mx: float, my: float) -> bool:
        return self._pt_in_rect(mx, my, self.copy_btn_rect)

    def hit_test_region_pill(self, mx: float, my: float) -> Optional[Dict[str, Any]]:
        for pill in reversed(self.region_pill_rects):
            if self._pt_in_rect(mx, my, pill["rect"]):
                return pill
        return None

    def hit_test_scrubber(self, mx: float, my: float) -> Optional[float]:
        sx, sy, sw, sh = self.scrubber_rect
        if sw > 0.0 and sx - 10.0 <= mx <= sx + sw + 10.0 and sy - 2.0 <= my <= sy + sh + 6.0:
            frac = max(0.0, min(1.0, (mx - sx) / max(1.0, sw)))
            total_s = self._last_snap.total_seconds if self._last_snap is not None else self.controller.total_seconds
            return frac * total_s
        return None

    def hit_test_suggestion_row(self, mx: float, my: float) -> Optional[Dict[str, Any]]:
        for row in self.suggestion_row_rects:
            if self._pt_in_rect(mx, my, row["rect"]):
                play_hit = self._pt_in_rect(mx, my, row["play_rect"])
                return {**row, "play_hit": play_hit}
        return None

    def hit_test_decision_btn(self, mx: float, my: float) -> Optional[str]:
        for btn in self.decision_btn_rects:
            if self._pt_in_rect(mx, my, btn["rect"]):
                return str(btn["status"])
        return None

    def hit_test_diff_toggle(self, mx: float, my: float) -> bool:
        return self._pt_in_rect(mx, my, self.diff_toggle_rect)

    def hit_test_diff_stem_pill(self, mx: float, my: float) -> Optional[Dict[str, Any]]:
        for pill in self.diff_stem_pill_rects:
            if self._pt_in_rect(mx, my, pill["rect"]):
                return pill
        return None

    def hit_test_stem_line(self, mx: float, my: float) -> Optional[Tuple[str, int]]:
        for ph in self.stem_panel_hit:
            if self._pt_in_rect(mx, my, ph["vp_rect"]):
                ln = int(math.floor((my - ph["offset_y"] - _PreRenderedStemSurface.TOP_PAD) / ph["line_h"])) + 1
                if 1 <= ln <= ph["max_line"]:
                    return (ph["stem_name"], ln)
        return None

    # -- Surface Cache ---------------------------------------------------------

    def _get_suggest_stem_surface(
        self,
        snap: SuggestSnapshot,
        stem: StemTrace,
        col_w: float,
        center_line: float,
    ) -> _PreRenderedStemSurface:
        surf_w = max(130, int(round(col_w)))
        tier = _pick_code_tier(col_w)
        page_idx, win_start, win_end = _PreRenderedStemSurface.page_bounds(
            stem,
            len(snap.trace.source_lines),
            center_line,
            expand_full_file=True,
        )
        if snap.suggestion_audible and snap.selected is not None:
            source_tag = "sug"
            trace_key = f"{snap.selected.id}:{snap.selected.rendered_at or ''}:{id(snap.trace)}"
            line_status: Optional[Dict[str, Any]] = snap.line_status
        else:
            source_tag = "orig"
            trace_key = f"orig:{self.controller.baseline_sha or id(snap.trace)}"
            line_status = None

        key = (source_tag, trace_key, stem.name, surf_w, tier, page_idx)
        cached = self._stem_surfaces.get(key)
        if cached is not None:
            self._stem_surfaces.move_to_end(key)
            return cached

        stale_keys = [
            k
            for k in self._stem_surfaces
            if k[0] == source_tag and k[1] == trace_key and k[2] == stem.name and (k[3] != surf_w or k[4] != tier)
        ]
        for sk in stale_keys:
            self._stem_surfaces.pop(sk).destroy()

        built = _PreRenderedStemSurface(
            self.cp,
            snap.trace,
            stem,
            surf_w,
            tier,
            win_start,
            win_end,
            line_status=line_status,
        )
        self._stem_surfaces[key] = built
        while len(self._stem_surfaces) > self.MAX_CACHED_STEM_SURFACES:
            _old_k, old_surf = self._stem_surfaces.popitem(last=False)
            old_surf.destroy()
        return built

    # -- Full Frame Render -----------------------------------------------------

    def render_frame(self, queued_seconds: float = 0.0) -> SuggestSnapshot:
        snap = self.controller.snapshot(queued_seconds=queued_seconds)
        self._last_snap = snap

        cur_sel_id = snap.selected.id if snap.selected is not None else None
        if cur_sel_id != self._last_selected_id:
            self._last_selected_id = cur_sel_id
            self._rationale_scroll_px = 0.0
            self._diff_scroll_px = 0.0
            self._stem_wheel_offset.clear()
            self.diff_stem_page_offset = 0

        c = self.cp.cairo
        ctx = self._ctx
        W = float(self.logical_w)
        H = float(self.logical_h)
        sx = self.phys_w / W
        sy = self.phys_h / H

        self.region_pill_rects.clear()
        self.suggestion_row_rects.clear()
        self.decision_btn_rects.clear()
        self.diff_stem_pill_rects.clear()
        self.stem_panel_hit.clear()
        self.diff_toggle_rect = (0.0, 0.0, 0.0, 0.0)
        self.diff_view_rect = (0.0, 0.0, 0.0, 0.0)

        compact = W < 960.0 or H < 600.0
        margin = 10.0 if compact else 16.0
        gap = 10.0 if compact else 14.0

        # Check whether any two suggestion regions overlap on the timeline
        has_region_overlap = False
        if len(snap.suggestions) >= 2:
            sorted_wins = sorted((s.start_s, s.effective_end_s) for s in snap.suggestions)
            for idx_w in range(1, len(sorted_wins)):
                if sorted_wins[idx_w][0] < sorted_wins[idx_w - 1][1] - 0.05:
                    has_region_overlap = True
                    break

        top_h = (96.0 if has_region_overlap else 88.0) if compact else (112.0 if has_region_overlap else 102.0)
        footer_h = 26.0 if compact else 32.0
        body_y = top_h + gap
        footer_y = H - footer_h
        body_h = max(140.0, footer_y - body_y - (8.0 if compact else 10.0))

        sidebar_w = max(205.0, min(520.0, round((W - 2.0 * margin - gap) * 0.32)))
        sidebar_x = margin
        code_x = sidebar_x + sidebar_w + gap
        code_w = max(220.0, W - margin - code_x)

        c.cairo_save(ctx)
        try:
            c.cairo_scale(ctx, sx, sy)
            c.cairo_set_source_rgb(ctx, *C_BG)
            c.cairo_paint(ctx)

            self._draw_top_transport_and_timeline(
                snap, W, top_h, margin, compact, has_region_overlap
            )
            self._draw_sidebar(snap, sidebar_x, body_y, sidebar_w, body_h, compact)
            self._draw_code_zone(snap, code_x, body_y, code_w, body_h, compact)
            self._draw_footer_bar(snap, 0.0, footer_y, W, footer_h, margin)

            c.cairo_surface_flush(self._surf)
        finally:
            c.cairo_restore(ctx)
        return snap

    def _draw_top_transport_and_timeline(
        self,
        snap: SuggestSnapshot,
        W: float,
        top_h: float,
        margin: float,
        compact: bool,
        has_region_overlap: bool,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx

        c.cairo_set_source_rgb(ctx, *C_HEADER)
        c.cairo_rectangle(ctx, 0.0, 0.0, W, top_h)
        c.cairo_fill(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_move_to(ctx, 0.0, top_h + 0.5)
        c.cairo_line_to(ctx, W, top_h + 0.5)
        c.cairo_stroke(ctx)

        row1_y = 6.0 if compact else 8.0
        pill_h = 22.0 if compact else 25.0

        # 1. Play / Pause pill (left)
        play_lbl = "▶ PLAYING" if snap.playing else ("⇄ SCRUB" if snap.scrubbing else "⏸ PAUSED")
        p_col = C_GOLD if snap.playing else (C_TEAL if snap.scrubbing else C_MUTED)
        pw_t, _ = self._text_size(play_lbl, self._f_xs if compact else self._f_sm)
        play_w = pw_t + (14.0 if compact else 18.0)
        self.play_btn_rect = (margin, row1_y, play_w, pill_h)
        self._rounded_rect(margin, row1_y, play_w, pill_h, 5.0)
        if snap.playing:
            c.cairo_set_source_rgba(ctx, p_col[0], p_col[1], p_col[2], 0.92)
            c.cairo_fill(ctx)
            self._text(
                margin + play_w * 0.5,
                row1_y + 4.0,
                play_lbl,
                self._f_xs if compact else self._f_sm,
                (*C_BG, 1.0),
                align="center",
            )
        else:
            c.cairo_set_source_rgba(ctx, 0.11, 0.13, 0.20, 0.95)
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, p_col[0], p_col[1], p_col[2], 0.78)
            c.cairo_set_line_width(ctx, 1.0)
            c.cairo_stroke(ctx)
            self._text(
                margin + play_w * 0.5,
                row1_y + 4.0,
                play_lbl,
                self._f_xs if compact else self._f_sm,
                (*p_col, 0.96),
                align="center",
            )

        # 2. Copy Ref button + Timestamp (far right)
        copy_lbl = "Copy Ref"
        cw_t, _ = self._text_size(copy_lbl, self._f_xs)
        copy_w = cw_t + 16.0
        copy_x = W - margin - copy_w
        self.copy_btn_rect = (copy_x, row1_y, copy_w, pill_h)
        self._rounded_rect(copy_x, row1_y, copy_w, pill_h, 5.0)
        c.cairo_set_source_rgba(ctx, 0.10, 0.13, 0.20, 0.95)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_BORDER, 0.90)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)
        self._text(
            copy_x + copy_w * 0.5,
            row1_y + (4.0 if compact else 5.0),
            copy_lbl,
            self._f_xs,
            (*C_MUTED, 0.95),
            align="center",
        )

        time_txt = f"{format_mmss(snap.position_seconds)} / {format_mmss(snap.total_seconds)}"
        tw_time, _ = self._text(
            copy_x - 10.0,
            row1_y + (3.5 if compact else 4.0),
            time_txt,
            self._f_xs if compact else self._f_md,
            (*C_IVORY, 0.96),
            align="right",
        )
        right_limit = copy_x - 10.0 - tw_time - 12.0

        # 3. Prominent ORIGINAL vs SUGGESTION mode pill (clickable, right of center)
        if snap.suggestion_audible:
            mode_lbl = "● SUGGESTION ACTIVE [Tab]" if not compact else "● SUG ACTIVE"
            m_fill = (0.14, 0.64, 0.42, 0.96)
            m_border = (*C_GREEN, 1.0)
            m_fg = (*C_BG, 1.0)
        elif snap.source_mode == "suggestion":
            if snap.selected is not None:
                mode_lbl = "◎ SUGGESTION ARMED [Tab]" if not compact else "◎ SUG ARMED"
                m_fill = (0.08, 0.16, 0.20, 0.95)
                m_border = (*C_TEAL, 0.90)
                m_fg = (*C_TEAL, 0.98)
            else:
                mode_lbl = "○ ORIGINAL (0 suggestions)" if not compact else "○ ORIGINAL"
                m_fill = (0.10, 0.12, 0.18, 0.92)
                m_border = (*C_BORDER, 0.80)
                m_fg = (*C_MUTED, 0.90)
        else:
            mode_lbl = "◉ ORIGINAL (BYPASS) [Tab]" if not compact else "◉ ORIGINAL"
            m_fill = (0.17, 0.14, 0.09, 0.95)
            m_border = (*C_GOLD, 0.92)
            m_fg = (*C_GOLD, 0.98)

        mw_t, _ = self._text_size(mode_lbl, self._f_xs if compact else self._f_sm)
        mode_w = mw_t + (18.0 if compact else 24.0)
        mode_x = max(margin + play_w + 80.0, right_limit - mode_w)
        self.mode_pill_rect = (mode_x, row1_y, mode_w, pill_h)
        self._rounded_rect(mode_x, row1_y, mode_w, pill_h, 6.0)
        c.cairo_set_source_rgba(ctx, *m_fill)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *m_border)
        c.cairo_set_line_width(ctx, 1.4 if snap.suggestion_audible else 1.1)
        c.cairo_stroke(ctx)
        self._text(
            mode_x + mode_w * 0.5,
            row1_y + 4.0,
            mode_lbl,
            self._f_xs if compact else self._f_sm,
            m_fg,
            align="center",
        )

        # 4. Track Title + Bar / Beat / BPM / Meter / Section readout (between play pill & mode pill)
        info_x = margin + play_w + 10.0
        avail_info_w = max(40.0, mode_x - info_x - 10.0)
        title_max_w = min(avail_info_w * 0.34, 240.0)
        tw_title, _ = self._text(
            info_x,
            row1_y + (3.0 if compact else 2.0),
            snap.title,
            self._f_md if compact else self._f_title,
            (*C_GOLD, 0.96),
            max_w=max(36.0, title_max_w),
        )

        pos = snap.position
        sec_part = f"  ·  {snap.section.name}" if snap.section is not None else ""
        pos_txt = (
            f"Bar {pos.bar} Beat {format_beat_in_bar(pos)}  ·  "
            f"{pos.bpm:.0f} BPM  ·  {pos.ts_num}/{pos.ts_den}{sec_part}"
        )
        rem_meta_w = avail_info_w - tw_title - 12.0
        if rem_meta_w >= 60.0:
            self._text(
                info_x + tw_title + 12.0,
                row1_y + (4.5 if compact else 5.0),
                pos_txt,
                self._f_xs if compact else self._f_sm,
                (*C_IVORY, 0.92),
                max_w=rem_meta_w,
            )

        # 5. Full-Song Suggestion Region Band + Scrubber Track
        bar_x = margin
        bar_w = max(80.0, W - 2.0 * margin)
        total_dur = max(0.001, snap.total_seconds)

        region_top = row1_y + pill_h + (6.0 if compact else 8.0)
        band_h = (28.0 if has_region_overlap else 20.0) if compact else (32.0 if has_region_overlap else 22.0)
        track_h = 10.0 if compact else 12.0
        track_y = region_top + band_h + (7.0 if compact else 8.0)
        self.scrubber_rect = (bar_x, track_y - 3.0, bar_w, track_h + 6.0)

        # Subtle background lane behind suggestion region pills
        self._rounded_rect(bar_x, region_top, bar_w, band_h, 4.0)
        c.cairo_set_source_rgba(ctx, 0.075, 0.085, 0.125, 0.85)
        c.cairo_fill(ctx)

        # Subtle section ticks inside region lane
        for sec in snap.trace.sections:
            if 0.0 < sec.start_sec < total_dur:
                sx_sec = bar_x + (sec.start_sec / total_dur) * bar_w
                c.cairo_set_source_rgba(ctx, *C_BORDER, 0.65)
                c.cairo_set_line_width(ctx, 0.8)
                c.cairo_move_to(ctx, sx_sec, region_top + 1.0)
                c.cairo_line_to(ctx, sx_sec, region_top + band_h - 1.0)
                c.cairo_stroke(ctx)

        # 3s pre-roll bracket for the selected suggestion
        sel = snap.selected
        if sel is not None:
            pre_s = max(0.0, sel.start_s - self.controller.DEFAULT_PREROLL_SECONDS)
            if sel.start_s > pre_s + 0.05:
                px0 = bar_x + (pre_s / total_dur) * bar_w
                px1 = bar_x + (min(total_dur, sel.start_s) / total_dur) * bar_w
                dash_pre = (ctypes.c_double * 2)(3.0, 2.5)
                c.cairo_save(ctx)
                c.cairo_set_dash(ctx, dash_pre, 2, 0.0)
                c.cairo_set_source_rgba(ctx, *C_TEAL, 0.55)
                c.cairo_set_line_width(ctx, 1.0)
                mid_py = region_top + band_h * 0.5
                c.cairo_move_to(ctx, px0, mid_py)
                c.cairo_line_to(ctx, px1, mid_py)
                c.cairo_move_to(ctx, px0, region_top + 3.0)
                c.cairo_line_to(ctx, px0, region_top + band_h - 3.0)
                c.cairo_stroke(ctx)
                c.cairo_restore(ctx)

        # Suggestion [start_s, effective_end_s] clickable region pills (assign lanes in start_s order, draw selected last)
        if snap.suggestions:
            row_edges = [-1e9, -1e9]
            pill_specs: List[Tuple[bool, int, SuggestionItem, float, float, float, float]] = []
            sub_h = (band_h - 3.0) * 0.5 if has_region_overlap else band_h
            ordered_items = sorted(
                snap.suggestions,
                key=lambda it: (it.start_s, it.effective_end_s, it.index),
            )
            for order_i, item in enumerate(ordered_items):
                x0 = bar_x + (max(0.0, min(total_dur, item.start_s)) / total_dur) * bar_w
                x1 = bar_x + (max(0.0, min(total_dur, item.effective_end_s)) / total_dur) * bar_w
                pw_r = min(max(10.0, x1 - x0), (bar_x + bar_w) - x0)
                if has_region_overlap:
                    r_slot = 0 if x0 >= row_edges[0] + 3.0 else 1
                    row_edges[r_slot] = max(row_edges[r_slot], x0 + pw_r)
                    py_r = region_top + r_slot * (sub_h + 2.0)
                else:
                    py_r = region_top
                pill_specs.append((item.index == snap.selected_index, order_i, item, x0, py_r, pw_r, sub_h))

            hx, hy = self.hover_xy if self.hover_xy is not None else (-1e9, -1e9)
            for is_sel, _order_i, item, x0, py_r, pw_r, ph_r in sorted(
                pill_specs, key=lambda t: (t[0], t[1])
            ):
                col, sym = _decision_palette(item.status)
                is_hov = x0 <= hx <= x0 + pw_r and py_r <= hy <= py_r + ph_r
                self._rounded_rect(x0, py_r, pw_r, ph_r, 4.0)
                tint_w = 0.34 if is_sel else (0.25 if is_hov else 0.17)
                bg_r = C_PANEL[0] * (1.0 - tint_w) + col[0] * tint_w
                bg_g = C_PANEL[1] * (1.0 - tint_w) + col[1] * tint_w
                bg_b = C_PANEL[2] * (1.0 - tint_w) + col[2] * tint_w
                c.cairo_set_source_rgba(ctx, bg_r, bg_g, bg_b, 0.98)
                c.cairo_fill_preserve(ctx)
                stroke_col = C_IVORY if (is_sel and snap.suggestion_audible) else col
                c.cairo_set_source_rgba(ctx, stroke_col[0], stroke_col[1], stroke_col[2], 0.98 if is_sel else 0.72)
                c.cairo_set_line_width(ctx, 1.8 if is_sel else 1.0)
                c.cairo_stroke(ctx)

                if pw_r >= 24.0 and ph_r >= 12.0:
                    lbl_p = f"{sym} {item.title}" if pw_r >= 68.0 else f"{sym}"
                    self._text(
                        x0 + 5.0,
                        py_r + max(0.5, (ph_r - 13.0) * 0.5),
                        lbl_p,
                        self._f_xs,
                        (*(C_IVORY if is_sel else col), 0.98 if is_sel else 0.88),
                        max_w=max(10.0, pw_r - 8.0),
                    )

                self.region_pill_rects.append({
                    "rect": (x0, py_r, pw_r, ph_r),
                    "index": item.index,
                    "id": item.id,
                    "status": item.status,
                    "start_s": item.start_s,
                    "end_s": item.effective_end_s,
                })
        else:
            self._text(
                bar_x + 8.0,
                region_top + 3.0,
                "No suggestion markers yet — full-song baseline timeline",
                self._f_xs,
                (*C_DIM, 0.90),
                max_w=bar_w - 16.0,
            )

        # Scrubber track
        self._rounded_rect(bar_x, track_y, bar_w, track_h, 5.0)
        c.cairo_set_source_rgba(ctx, 0.11, 0.13, 0.20, 0.98)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_BORDER, 0.90)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)

        # Highlight selected suggestion's [start_s, effective_end_s] window directly on scrubber
        if sel is not None:
            sx0 = bar_x + (max(0.0, min(total_dur, sel.start_s)) / total_dur) * bar_w
            sx1 = bar_x + (max(0.0, min(total_dur, sel.effective_end_s)) / total_dur) * bar_w
            if sx1 > sx0 + 1.0:
                w_col = C_GREEN if snap.suggestion_audible else C_TEAL
                c.cairo_set_source_rgba(ctx, w_col[0], w_col[1], w_col[2], 0.36 if snap.suggestion_audible else 0.22)
                c.cairo_rectangle(ctx, sx0, track_y + 1.0, sx1 - sx0, track_h - 2.0)
                c.cairo_fill(ctx)

        prog_frac = max(0.0, min(1.0, snap.position_seconds / total_dur))
        prog_w = prog_frac * bar_w
        if prog_w > 1.5:
            p_bar_col = C_GREEN if snap.suggestion_audible else C_GOLD
            self._rounded_rect(bar_x, track_y, max(track_h, prog_w), track_h, 5.0)
            c.cairo_set_source_rgba(ctx, p_bar_col[0], p_bar_col[1], p_bar_col[2], 0.92)
            c.cairo_fill(ctx)

        # Distinct vertical change marker at selected.start_s
        if sel is not None:
            mark_x = bar_x + (max(0.0, min(total_dur, sel.start_s)) / total_dur) * bar_w
            mark_col = C_GREEN if snap.suggestion_audible else C_GOLD
            c.cairo_set_source_rgba(ctx, mark_col[0], mark_col[1], mark_col[2], 0.98)
            c.cairo_set_line_width(ctx, 2.0)
            c.cairo_move_to(ctx, mark_x, region_top - 1.0)
            c.cairo_line_to(ctx, mark_x, track_y + track_h + 2.0)
            c.cairo_stroke(ctx)

        # Playhead knob
        knob_x = bar_x + prog_w
        knob_y = track_y + track_h * 0.5
        c.cairo_set_source_rgba(ctx, *C_IVORY, 0.98)
        c.cairo_arc(ctx, knob_x, knob_y, 6.8 if snap.scrubbing else 5.8, 0.0, 2.0 * math.pi)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *C_BG, 0.92)
        c.cairo_set_line_width(ctx, 1.6)
        c.cairo_stroke(ctx)

    def _draw_sidebar(
        self,
        snap: SuggestSnapshot,
        sx: float,
        sy: float,
        sw: float,
        sh: float,
        compact: bool,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        self.sidebar_rect = (sx, sy, sw, sh)

        if not snap.suggestions:
            self.suggestion_list_rect = (sx, sy, sw, sh)
            self.rationale_rect = (0.0, 0.0, 0.0, 0.0)
            self._panel_box(sx, sy, sw, sh, hdr_h=34.0)
            self._text(sx + 14.0, sy + 9.0, "SUGGESTIONS (0)", self._f_md, (*C_IVORY, 0.95))
            msg = (
                "No rendered proposals in _suggestions/.\n\n"
                "Ask your composing agent to propose a 10–20 s change "
                "(mention 'monochord-suggest'), or render drafted items with:\n\n"
                "  monochord suggest render --all\n\n"
                "Press [Space] to listen to the baseline track or [r] to reload."
            )
            self._wrapped_text(
                sx + 14.0,
                sy + 48.0,
                msg,
                self._f_xs if compact else self._f_sm,
                (*C_MUTED, 0.92),
                max_w=sw - 28.0,
            )
            return

        sub_gap = 8.0 if compact else 10.0
        list_h = max(110.0, round((sh - sub_gap) * 0.45))
        rat_y = sy + list_h + sub_gap
        rat_h = max(90.0, sh - list_h - sub_gap)
        self.suggestion_list_rect = (sx, sy, sw, list_h)
        self.rationale_rect = (sx, rat_y, sw, rat_h)

        # -- Top Box: Suggestion List --
        hdr_h = 30.0 if compact else 34.0
        self._panel_box(sx, sy, sw, list_h, hdr_h=hdr_h)
        self._text(sx + 12.0, sy + (7.0 if compact else 9.0), "SUGGESTIONS", self._f_xs if compact else self._f_md, (*C_IVORY, 0.95))

        n_acc = sum(1 for s in snap.suggestions if s.status == "accepted")
        n_rej = sum(1 for s in snap.suggestions if s.status == "rejected")
        n_pend = len(snap.suggestions) - n_acc - n_rej
        counts_txt = f"✔ {n_acc}  ✘ {n_rej}  · {n_pend}"
        self._text(
            sx + sw - 12.0,
            sy + (8.0 if compact else 10.0),
            counts_txt,
            self._f_xs,
            (*C_MUTED, 0.92),
            align="right",
            max_w=max(40.0, sw - 130.0),
        )

        row_h = 38.0 if compact else 46.0
        vp_y = sy + hdr_h + 2.0
        vp_h = max(20.0, list_h - hdr_h - 4.0)
        total_list_h = len(snap.suggestions) * row_h
        self._list_max_scroll_px = max(0.0, total_list_h - vp_h)

        if snap.selected_index != self._last_auto_sel_idx and snap.selected_index >= 0:
            self._last_auto_sel_idx = snap.selected_index
            sel_top = snap.selected_index * row_h
            sel_bot = sel_top + row_h
            if sel_top < self._list_scroll_px:
                self._list_scroll_px = sel_top
            elif sel_bot > self._list_scroll_px + vp_h:
                self._list_scroll_px = sel_bot - vp_h
        self._list_scroll_px = max(0.0, min(self._list_max_scroll_px, self._list_scroll_px))

        hx, hy = self.hover_xy if self.hover_xy is not None else (-1e9, -1e9)
        c.cairo_save(ctx)
        c.cairo_rectangle(ctx, sx + 2.0, vp_y, sw - 4.0, vp_h)
        c.cairo_clip(ctx)
        for item in snap.suggestions:
            ry = vp_y + item.index * row_h - self._list_scroll_px
            if ry + row_h < vp_y or ry > vp_y + vp_h:
                continue
            is_sel = item.index == snap.selected_index
            col, sym = _decision_palette(item.status)
            vis_y0 = max(vp_y, ry)
            vis_y1 = min(vp_y + vp_h, ry + row_h)
            row_rect = (sx + 4.0, vis_y0, sw - 8.0, max(1.0, vis_y1 - vis_y0))
            is_hov = self._pt_in_rect(hx, hy, row_rect)

            if is_sel or is_hov:
                self._rounded_rect(sx + 4.0, ry + 1.5, sw - 8.0, row_h - 3.0, 5.0)
                c.cairo_set_source_rgba(
                    ctx,
                    *(0.13, 0.16, 0.25, 0.96) if is_sel else (0.09, 0.11, 0.17, 0.85),
                )
                c.cairo_fill(ctx)
            if is_sel:
                c.cairo_set_source_rgba(ctx, col[0], col[1], col[2], 0.96)
                c.cairo_rectangle(ctx, sx + 5.0, ry + 4.0, 3.2, row_h - 8.0)
                c.cairo_fill(ctx)

            # Status glyph + Title + Audition [▶] pill
            play_btn_w = 22.0 if compact else 26.0
            play_btn_h = 18.0 if compact else 20.0
            play_bx = sx + sw - 10.0 - play_btn_w
            play_by = ry + (row_h - play_btn_h) * 0.5
            play_rect = (play_bx, max(vp_y, play_by), play_btn_w, min(play_btn_h, max(1.0, vis_y1 - max(vp_y, play_by))))

            self._rounded_rect(play_bx, play_by, play_btn_w, play_btn_h, 4.0)
            c.cairo_set_source_rgba(ctx, 0.12, 0.16, 0.24, 0.92)
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, *(C_GREEN if (is_sel and snap.suggestion_audible) else C_BORDER), 0.85)
            c.cairo_set_line_width(ctx, 0.9)
            c.cairo_stroke(ctx)
            self._text(
                play_bx + play_btn_w * 0.5,
                play_by + (2.0 if compact else 3.0),
                "▶",
                self._f_xs,
                (*(C_GREEN if (is_sel and snap.suggestion_audible) else C_TEAL), 0.95),
                align="center",
            )

            self._text(sx + 13.0, ry + 4.0, sym, self._f_sm, (*col, 0.98))
            self._text(
                sx + 27.0,
                ry + 4.0,
                item.title,
                self._f_xs if compact else self._f_sm,
                (*(C_IVORY if is_sel else C_MUTED), 0.98 if is_sel else 0.88),
                max_w=max(30.0, play_bx - (sx + 32.0)),
            )

            sub_parts = [f"{item.id}  ·  {format_mmss(item.start_s, False)} (+{item.duration_s:g}s)"]
            if not item.timing_matches:
                sub_parts.append("Δtime")
            if item.stale:
                sub_parts.append("STALE")
            sub_col = C_AMBER if (item.stale or not item.timing_matches) else C_DIM
            self._text(
                sx + 27.0,
                ry + (20.0 if compact else 24.0),
                "  ·  ".join(sub_parts),
                self._f_xs,
                (*sub_col, 0.92),
                max_w=max(30.0, play_bx - (sx + 32.0)),
            )

            self.suggestion_row_rects.append({
                "rect": row_rect,
                "play_rect": play_rect,
                "index": item.index,
                "id": item.id,
            })
        c.cairo_restore(ctx)

        # -- Bottom Box: Selected Suggestion Rationale & Decision Controls --
        sel = snap.selected
        if sel is None:
            return
        self._panel_box(sx, rat_y, sw, rat_h, hdr_h=hdr_h)
        st_col, st_sym = _decision_palette(sel.status)
        st_lbl = f"{st_sym} {sel.status.upper()}"
        self._text(
            sx + 12.0,
            rat_y + (8.0 if compact else 9.0),
            st_lbl,
            self._f_xs if compact else self._f_sm,
            (*st_col, 0.98),
            max_w=max(40.0, sw * 0.42),
        )

        # Clickable [y] [x] [u] decision pills in rationale header
        btn_cur_x = sx + sw - 10.0
        for b_status, b_lbl, b_col in (
            ("pending", "u", C_GOLD),
            ("rejected", "x Reject" if not compact else "x", C_CORAL),
            ("accepted", "y Accept" if not compact else "y", C_GREEN),
        ):
            btw, _ = self._text_size(b_lbl, self._f_xs)
            bw = btw + 12.0
            bx = btn_cur_x - bw
            by = rat_y + (hdr_h - 20.0) * 0.5
            is_active_dec = sel.status == b_status
            self._rounded_rect(bx, by, bw, 20.0, 4.0)
            c.cairo_set_source_rgba(
                ctx,
                *(b_col[0] * 0.22 + 0.06, b_col[1] * 0.22 + 0.06, b_col[2] * 0.22 + 0.08, 0.96)
                if is_active_dec
                else (0.10, 0.12, 0.18, 0.90),
            )
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, *(b_col if is_active_dec else C_BORDER), 0.90 if is_active_dec else 0.70)
            c.cairo_set_line_width(ctx, 1.1 if is_active_dec else 0.85)
            c.cairo_stroke(ctx)
            self._text(
                bx + bw * 0.5,
                by + 3.0,
                b_lbl,
                self._f_xs,
                (*(b_col if is_active_dec else C_MUTED), 0.96),
                align="center",
            )
            self.decision_btn_rects.append({"rect": (bx, by, bw, 20.0), "status": b_status})
            btn_cur_x = bx - 5.0

        # Scrollable wrapped rationale text
        rv_x = sx + 12.0
        rv_y = rat_y + hdr_h + 6.0
        rv_w = max(40.0, sw - 24.0)
        rv_h = max(20.0, rat_h - hdr_h - 10.0)

        blocks: List[Tuple[str, int, Tuple[float, float, float, float], float]] = []
        blocks.append((sel.title, self._f_sm if compact else self._f_md, (*C_IVORY, 0.98), 6.0))

        meta_bits = [f"Window {format_mmss(sel.start_s)}–{format_mmss(sel.effective_end_s)} ({sel.duration_s:g}s)"]
        if sel.section:
            meta_bits.append(f"Section: {sel.section}")
        if sel.scope:
            meta_bits.append(f"Scope: {sel.scope}")
        stems_lbl = ", ".join(sel.diff_stems) if sel.diff_stems else "top-level / helpers"
        meta_bits.append(f"Stems: {stems_lbl}")
        blocks.append((" · ".join(meta_bits), self._f_xs, (*C_TEAL, 0.92), 8.0))

        if sel.stale:
            blocks.append(("⚠ Stale: song.py was modified since this proposal was rendered.", self._f_xs, (*C_CORAL, 0.96), 6.0))
        if not sel.timing_matches:
            blocks.append(("Δ Timing altered: fades out and pauses cleanly at window end.", self._f_xs, (*C_AMBER, 0.95), 6.0))
        for w_msg in sel.warnings:
            blocks.append((f"Note: {w_msg}", self._f_xs, (*C_AMBER, 0.90), 5.0))

        blocks.append(("SUMMARY", self._f_xs, (*C_GOLD, 0.92), 2.0))
        blocks.append((sel.summary, self._f_xs if compact else self._f_sm, (*C_IVORY, 0.92), 8.0))
        blocks.append(("RATIONALE", self._f_xs, (*C_GOLD, 0.92), 2.0))
        blocks.append((sel.rationale, self._f_xs if compact else self._f_sm, (*C_MUTED, 0.95), 8.0))
        if sel.implementation:
            blocks.append(("IMPLEMENTATION", self._f_xs, (*C_GOLD, 0.92), 2.0))
            blocks.append((sel.implementation, self._f_xs, (*C_MUTED, 0.90), 4.0))

        total_rat_h = 0.0
        measured: List[Tuple[str, int, Tuple[float, float, float, float], int, float]] = []
        for b_txt, b_font, b_rgba, b_pad in blocks:
            _bw, bh = self._wrapped_text(rv_x, 0.0, b_txt, b_font, b_rgba, rv_w, draw=False)
            measured.append((b_txt, b_font, b_rgba, bh, b_pad))
            total_rat_h += bh + b_pad

        self._rationale_max_scroll_px = max(0.0, total_rat_h - rv_h)
        self._rationale_scroll_px = max(0.0, min(self._rationale_max_scroll_px, self._rationale_scroll_px))

        c.cairo_save(ctx)
        c.cairo_rectangle(ctx, sx + 2.0, rv_y, sw - 4.0, rv_h)
        c.cairo_clip(ctx)
        cur_by = rv_y - self._rationale_scroll_px
        for b_txt, b_font, b_rgba, bh, b_pad in measured:
            if cur_by + bh >= rv_y - 4.0 and cur_by <= rv_y + rv_h + 4.0:
                self._wrapped_text(rv_x, cur_by, b_txt, b_font, b_rgba, rv_w, draw=True)
            cur_by += bh + b_pad
        c.cairo_restore(ctx)

    def _draw_code_zone(
        self,
        snap: SuggestSnapshot,
        cx: float,
        cy: float,
        cw: float,
        ch: float,
        compact: bool,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx
        self.code_area_rect = (cx, cy, cw, ch)

        if snap.selected is None:
            self._panel_box(cx, cy, cw, ch, hdr_h=34.0)
            self._text(cx + 14.0, cy + 9.0, "DIFFED STEMS & PATCH VIEW", self._f_md, (*C_IVORY, 0.95))
            script_nm = os.path.basename(snap.script_path)
            info_line = (
                f"{script_nm}  ·  {format_mmss(snap.baseline_seconds)}  ·  "
                f"{len(snap.orig_trace.stems)} stem(s) in baseline"
            )
            mid_y = cy + ch * 0.42
            self._text(cx + cw * 0.5, mid_y, info_line, self._f_md, (*C_GOLD, 0.95), align="center", max_w=cw - 40.0)
            sub_line = "Unchanged stems are hidden by design. Generate suggestions to compare changed stems or unified diffs."
            self._text(cx + cw * 0.5, mid_y + 28.0, sub_line, self._f_sm, (*C_MUTED, 0.88), align="center", max_w=cw - 40.0)
            return

        has_stems = self.has_audible_diff_stems(snap)
        eff_diff = self.is_effective_diff_mode(snap)

        # Top context bar inside Zone 3
        bar_h = 30.0 if compact else 32.0
        self._rounded_rect(cx, cy, cw, bar_h, 7.0)
        c.cairo_set_source_rgb(ctx, *C_PANEL)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)

        # Right-side [Diff (d)] / [Stems (d)] toggle button
        if has_stems:
            tog_lbl = "Stems [d]" if eff_diff else "Full Diff [d]"
            tog_col = C_TEAL if eff_diff else C_GOLD
        else:
            tog_lbl = "Auto Diff (0 stem events)" if not compact else "Auto Diff"
            tog_col = C_MUTED
        ttw, _ = self._text_size(tog_lbl, self._f_xs)
        tog_w = ttw + 16.0
        tog_x = cx + cw - 8.0 - tog_w
        tog_y = cy + (bar_h - 20.0) * 0.5
        self.diff_toggle_rect = (tog_x, tog_y, tog_w, 20.0)
        self._rounded_rect(tog_x, tog_y, tog_w, 20.0, 4.0)
        c.cairo_set_source_rgba(ctx, 0.11, 0.14, 0.22, 0.95)
        c.cairo_fill_preserve(ctx)
        c.cairo_set_source_rgba(ctx, *tog_col, 0.85)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_stroke(ctx)
        self._text(tog_x + tog_w * 0.5, tog_y + 3.0, tog_lbl, self._f_xs, (*tog_col, 0.98), align="center")

        # Left-side trace/diff status indicator
        sel = snap.selected
        if eff_diff:
            hdr_txt = f"UNIFIED DIFF  ·  _suggestions/{sel.id}/song.diff"
            hdr_col = C_TEAL
        elif snap.suggestion_audible:
            hdr_txt = f"SUGGESTION TRACE ({sel.id}/song.py)  ·  + added  ~ modified  ▸ deleted"
            hdr_col = C_GREEN
        else:
            hdr_txt = f"ORIGINAL TRACE (song.py)  ·  only changed stems ({len(snap.diff_stems)})"
            hdr_col = C_IVORY
        self._text(
            cx + 12.0,
            cy + (7.5 if compact else 8.5),
            hdr_txt,
            self._f_xs,
            (*hdr_col, 0.96),
            max_w=max(40.0, tog_x - (cx + 20.0)),
        )

        content_y = cy + bar_h + (6.0 if compact else 8.0)
        content_h = max(80.0, ch - bar_h - (6.0 if compact else 8.0))

        if eff_diff:
            self._draw_unified_diff_panel(snap, cx, content_y, cw, content_h, compact)
        else:
            self._draw_diff_stems_columns(snap, cx, content_y, cw, content_h, compact, tog_x)

    def _draw_diff_stems_columns(
        self,
        snap: SuggestSnapshot,
        cx: float,
        cy: float,
        cw: float,
        ch: float,
        compact: bool,
        right_btn_x: float,
    ) -> None:
        stems = snap.diff_stems
        states = snap.diff_stem_states
        n_total = len(stems)
        if n_total == 0:
            return

        max_cols = 2 if cw < 560.0 else (3 if cw < 820.0 else self.MAX_VISIBLE_DIFF_STEMS)
        if n_total <= max_cols:
            self.diff_stem_page_offset = 0
            vis_indices = list(range(n_total))
        else:
            self.diff_stem_page_offset = self.diff_stem_page_offset % n_total
            vis_indices = [(self.diff_stem_page_offset + i) % n_total for i in range(max_cols)]
            # Pager pills in context bar just left of `right_btn_x`
            pg_lbl = f"[{vis_indices[0] + 1}–{vis_indices[-1] + 1}/{n_total} ◀/▶]"
            pw_pg, _ = self._text_size(pg_lbl, self._f_xs)
            pg_w = pw_pg + 14.0
            pg_x = right_btn_x - 8.0 - pg_w
            pg_y = self.diff_toggle_rect[1]
            if pg_x > cx + 180.0:
                self._rounded_rect(pg_x, pg_y, pg_w, 20.0, 4.0)
                self.cp.cairo.cairo_set_source_rgba(self._ctx, 0.10, 0.12, 0.19, 0.94)
                self.cp.cairo.cairo_fill_preserve(self._ctx)
                self.cp.cairo.cairo_set_source_rgba(self._ctx, *C_GOLD, 0.78)
                self.cp.cairo.cairo_set_line_width(self._ctx, 0.9)
                self.cp.cairo.cairo_stroke(self._ctx)
                self._text(pg_x + pg_w * 0.5, pg_y + 3.0, pg_lbl, self._f_xs, (*C_GOLD, 0.95), align="center")
                self.diff_stem_pill_rects.append({"rect": (pg_x, pg_y, pg_w, 20.0), "action": "next_page"})

        n_vis = len(vis_indices)
        col_gap = 8.0 if compact else 12.0
        col_w = (cw - col_gap * (n_vis - 1)) / float(n_vis)

        for slot_i, st_i in enumerate(vis_indices):
            stem = stems[st_i]
            state = states[st_i]
            col_x = cx + slot_i * (col_w + col_gap)
            color = STEM_COLORS[st_i % len(STEM_COLORS)]
            self._draw_single_diff_stem_panel(
                snap=snap,
                stem=stem,
                state=state,
                color=color,
                cx=col_x,
                cy=cy,
                cw=col_w,
                ch=ch,
            )

    def _draw_single_diff_stem_panel(
        self,
        snap: SuggestSnapshot,
        stem: StemTrace,
        state: ActiveStemState,
        color: Tuple[float, float, float],
        cx: float,
        cy: float,
        cw: float,
        ch: float,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx

        src_tag = "sug" if snap.suggestion_audible else "orig"
        sel_id = snap.selected.id if snap.selected is not None else "none"
        scroll_key = (src_tag, sel_id, stem.name)

        prev_e = self._stem_energy_smooth.get(stem.name, 0.0)
        cur_e = state.level if state.level >= prev_e else (prev_e * 0.82 + state.level * 0.18)
        self._stem_energy_smooth[stem.name] = cur_e

        target_ln = 0.5 * (state.stmt_start + state.stmt_end)
        prev_scroll = self._stem_scroll.get(scroll_key, target_ln)
        if abs(target_ln - prev_scroll) > 60.0 or snap.scrubbing:
            cur_scroll = target_ln
        else:
            cur_scroll = prev_scroll + (target_ln - prev_scroll) * 0.24
        self._stem_scroll[scroll_key] = cur_scroll
        eff_scroll = cur_scroll + self._stem_wheel_offset.get(stem.name, 0.0)

        hdr_h = 32.0
        self._panel_box(cx, cy, cw, ch, hdr_h=hdr_h)
        if snap.suggestion_audible:
            self._rounded_rect(cx, cy, cw, ch, 9.0)
            c.cairo_set_source_rgba(ctx, *C_GREEN, 0.55)
            c.cairo_set_line_width(ctx, 1.2)
            c.cairo_stroke(ctx)

        dot_col = C_GREEN if snap.suggestion_audible else color
        dot_alpha = 0.98 if state.playing else 0.45
        c.cairo_set_source_rgba(ctx, dot_col[0], dot_col[1], dot_col[2], dot_alpha)
        c.cairo_arc(ctx, cx + 14.0, cy + 16.0, 4.0 if state.playing else 3.0, 0.0, 2.0 * math.pi)
        c.cairo_fill(ctx)

        tw_nm, _ = self._text(
            cx + 24.0,
            cy + 8.0,
            stem.name,
            self._f_md,
            (*(color if state.playing else C_MUTED), 0.98 if state.playing else 0.80),
            max_w=max(30.0, cw * 0.52),
        )
        line_lbl = f"L{state.line}" + ("" if state.playing else " · resting")
        self._text(
            cx + 24.0 + tw_nm + 8.0,
            cy + 10.0,
            line_lbl,
            self._f_xs,
            (*C_MUTED, 0.88 if state.playing else 0.55),
            max_w=max(16.0, cw - tw_nm - 90.0),
        )

        meter_w = 40.0
        meter_x = cx + cw - meter_w - 10.0
        meter_y = cy + 13.0
        if meter_x > cx + 70.0:
            self._rounded_rect(meter_x, meter_y, meter_w, 6.0, 3.0)
            c.cairo_set_source_rgba(ctx, 0.14, 0.16, 0.24, 0.9)
            c.cairo_fill(ctx)
            if cur_e > 0.02:
                fill_w = max(3.0, min(meter_w, cur_e * meter_w))
                self._rounded_rect(meter_x, meter_y, fill_w, 6.0, 3.0)
                c.cairo_set_source_rgba(ctx, dot_col[0], dot_col[1], dot_col[2], 0.95)
                c.cairo_fill(ctx)

        surf_obj = self._get_suggest_stem_surface(snap, stem, cw - 4.0, eff_scroll)
        lh = float(surf_obj.line_h)
        vp_x, vp_y = cx + 2.0, cy + hdr_h + 2.0
        vp_w, vp_h = max(20.0, cw - 4.0), max(20.0, ch - hdr_h - 4.0)

        anchor_y = vp_y + vp_h * 0.42
        rel_idx = eff_scroll - surf_obj.start_line
        offset_y = anchor_y - (_PreRenderedStemSurface.TOP_PAD + (rel_idx + 0.5) * lh)

        self.stem_panel_hit.append({
            "stem_name": stem.name,
            "source_tag": src_tag,
            "rect": (cx, cy, cw, ch),
            "vp_rect": (vp_x, vp_y, vp_w, vp_h),
            "offset_y": offset_y - (surf_obj.start_line - 1) * lh,
            "line_h": lh,
            "max_line": len(snap.trace.source_lines),
        })

        c.cairo_save(ctx)
        c.cairo_rectangle(ctx, vp_x, vp_y, vp_w, vp_h)
        c.cairo_clip(ctx)

        # Active AST statement highlight box
        s0_rel = state.stmt_start - surf_obj.start_line
        s1_rel = state.stmt_end - surf_obj.start_line
        y0 = offset_y + _PreRenderedStemSurface.TOP_PAD + s0_rel * lh - 1.5
        y1 = offset_y + _PreRenderedStemSurface.TOP_PAD + (s1_rel + 1) * lh + 1.5
        strength = 1.0 if state.playing else 0.35
        if y1 >= vp_y and y0 <= vp_y + vp_h:
            c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], 0.12 * strength + 0.02)
            c.cairo_rectangle(ctx, vp_x, y0, vp_w, y1 - y0)
            c.cairo_fill(ctx)
            c.cairo_set_source_rgba(ctx, color[0], color[1], color[2], 0.90 * strength)
            c.cairo_rectangle(ctx, vp_x + 4.5, y0, 3.0 if state.playing else 2.0, y1 - y0)
            c.cairo_fill(ctx)

        c.cairo_set_source_surface(ctx, surf_obj.surf, vp_x, offset_y)
        c.cairo_paint(ctx)

        if not state.playing:
            c.cairo_set_source_rgba(ctx, C_PANEL[0], C_PANEL[1], C_PANEL[2], 0.26)
            c.cairo_rectangle(ctx, vp_x, vp_y, vp_w, vp_h)
            c.cairo_fill(ctx)

        for ya, yb, a0, a1 in (
            (vp_y, vp_y + 22.0, 0.92, 0.0),
            (vp_y + vp_h - 24.0, vp_y + vp_h, 0.0, 0.92),
        ):
            grad = c.cairo_pattern_create_linear(0.0, ya, 0.0, yb)
            c.cairo_pattern_add_color_stop_rgba(grad, 0.0, C_PANEL[0], C_PANEL[1], C_PANEL[2], a0)
            c.cairo_pattern_add_color_stop_rgba(grad, 1.0, C_PANEL[0], C_PANEL[1], C_PANEL[2], a1)
            c.cairo_set_source(ctx, grad)
            c.cairo_rectangle(ctx, vp_x, ya, vp_w, yb - ya)
            c.cairo_fill(ctx)
            c.cairo_pattern_destroy(grad)

        c.cairo_restore(ctx)

    def _draw_unified_diff_panel(
        self,
        snap: SuggestSnapshot,
        cx: float,
        cy: float,
        cw: float,
        ch: float,
        compact: bool,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx

        hdr_h = 30.0 if compact else 32.0
        self._panel_box(cx, cy, cw, ch, hdr_h=hdr_h)

        raw_lines = snap.diff_lines
        n_add = sum(1 for ln in raw_lines if ln.startswith("+") and not ln.startswith("+++"))
        n_rem = sum(1 for ln in raw_lines if ln.startswith("-") and not ln.startswith("---"))
        stats_txt = f"+{n_add}  −{n_rem}"
        self._text(cx + 12.0, cy + 8.0, stats_txt, self._f_xs if compact else self._f_sm, (*C_GREEN, 0.95))
        hint_txt = "Scroll: wheel / ↑↓ / PgUp/PgDn" + (
            "  ·  [d / Esc] return to stems" if self.has_audible_diff_stems(snap) else ""
        )
        self._text(
            cx + cw - 12.0,
            cy + 9.0,
            hint_txt,
            self._f_xs,
            (*C_MUTED, 0.88),
            align="right",
            max_w=max(40.0, cw - 110.0),
        )

        vp_x, vp_y = cx + 2.0, cy + hdr_h + 2.0
        vp_w, vp_h = max(20.0, cw - 4.0), max(20.0, ch - hdr_h - 4.0)
        self.diff_view_rect = (vp_x, vp_y, vp_w, vp_h)

        if not raw_lines:
            self._text(
                cx + cw * 0.5,
                vp_y + vp_h * 0.45,
                "No unified diff lines recorded for this suggestion.",
                self._f_sm,
                (*C_MUTED, 0.88),
                align="center",
                max_w=cw - 32.0,
            )
            self._diff_max_scroll_px = 0.0
            return

        line_h = 17.0 if compact else 19.0
        font_row = self._f_xs if compact else self._f_sm
        gutter_w = 72.0 if compact else 86.0

        # Precompute (old_ln_str, new_ln_str, kind, display_text)
        parsed_rows: List[Tuple[str, str, str, str]] = []
        old_ln = 0
        new_ln = 0
        for raw in raw_lines:
            clean = _sanitize_code_line(raw)
            if clean.startswith("---") or clean.startswith("+++"):
                parsed_rows.append(("", "", "file", clean))
                continue
            m_hunk = _HUNK_HEADER_RE.match(clean)
            if m_hunk:
                old_ln = int(m_hunk.group(1))
                new_ln = int(m_hunk.group(2))
                parsed_rows.append(("···", "···", "hunk", clean))
                continue
            if clean.startswith("+"):
                parsed_rows.append(("", str(new_ln), "add", clean))
                new_ln += 1
            elif clean.startswith("-"):
                parsed_rows.append((str(old_ln), "", "del", clean))
                old_ln += 1
            else:
                o_s = str(old_ln) if old_ln > 0 else ""
                n_s = str(new_ln) if new_ln > 0 else ""
                parsed_rows.append((o_s, n_s, "ctx", clean))
                if old_ln > 0:
                    old_ln += 1
                if new_ln > 0:
                    new_ln += 1

        total_h = len(parsed_rows) * line_h + 16.0
        self._diff_max_scroll_px = max(0.0, total_h - vp_h)
        self._diff_scroll_px = max(0.0, min(self._diff_max_scroll_px, self._diff_scroll_px))

        c.cairo_save(ctx)
        c.cairo_rectangle(ctx, vp_x, vp_y, vp_w, vp_h)
        c.cairo_clip(ctx)

        start_idx = max(0, int(math.floor((self._diff_scroll_px - 8.0) / line_h)))
        end_idx = min(len(parsed_rows), int(math.ceil((self._diff_scroll_px + vp_h + 8.0) / line_h)) + 1)

        for idx in range(start_idx, end_idx):
            o_str, n_str, kind, txt = parsed_rows[idx]
            ry = vp_y + 8.0 + idx * line_h - self._diff_scroll_px
            if kind == "add":
                c.cairo_set_source_rgba(ctx, 0.15, 0.65, 0.36, 0.20)
                c.cairo_rectangle(ctx, vp_x, ry, vp_w, line_h)
                c.cairo_fill(ctx)
                c.cairo_set_source_rgba(ctx, *C_GREEN, 0.92)
                c.cairo_rectangle(ctx, vp_x + 1.0, ry + 0.5, 3.0, line_h - 1.0)
                c.cairo_fill(ctx)
                fg = (0.62, 0.94, 0.70, 0.98)
                ln_col = (*C_GREEN, 0.90)
            elif kind == "del":
                c.cairo_set_source_rgba(ctx, 0.72, 0.22, 0.26, 0.20)
                c.cairo_rectangle(ctx, vp_x, ry, vp_w, line_h)
                c.cairo_fill(ctx)
                c.cairo_set_source_rgba(ctx, *C_CORAL, 0.92)
                c.cairo_rectangle(ctx, vp_x + 1.0, ry + 0.5, 3.0, line_h - 1.0)
                c.cairo_fill(ctx)
                fg = (0.96, 0.62, 0.65, 0.98)
                ln_col = (*C_CORAL, 0.90)
            elif kind == "hunk":
                c.cairo_set_source_rgba(ctx, 0.10, 0.18, 0.25, 0.75)
                c.cairo_rectangle(ctx, vp_x, ry, vp_w, line_h)
                c.cairo_fill(ctx)
                fg = (*C_TEAL, 0.96)
                ln_col = (*C_TEAL, 0.75)
            elif kind == "file":
                fg = (*C_GOLD, 0.92)
                ln_col = (*C_DIM, 0.75)
            else:
                fg = (*C_IVORY, 0.86)
                ln_col = (*C_DIM, 0.80)

            if o_str:
                self._text(vp_x + gutter_w * 0.46, ry + 2.0, o_str, self._f_xs, ln_col, align="right")
            if n_str:
                self._text(vp_x + gutter_w - 6.0, ry + 2.0, n_str, self._f_xs, ln_col, align="right")

            self._text(
                vp_x + gutter_w + 4.0,
                ry + 1.0,
                txt,
                font_row,
                fg,
                max_w=max(20.0, vp_w - gutter_w - 14.0),
            )

        # Subtle scrollbar indicator when diff exceeds viewport
        if self._diff_max_scroll_px > 1.0:
            thumb_h = max(22.0, vp_h * (vp_h / max(vp_h, total_h)))
            scroll_frac = self._diff_scroll_px / self._diff_max_scroll_px
            thumb_y = vp_y + 4.0 + scroll_frac * max(0.0, vp_h - 8.0 - thumb_h)
            self._rounded_rect(vp_x + vp_w - 6.0, thumb_y, 4.0, thumb_h, 2.0)
            c.cairo_set_source_rgba(ctx, *C_MUTED, 0.55)
            c.cairo_fill(ctx)

        c.cairo_restore(ctx)

    def _draw_footer_bar(
        self,
        snap: SuggestSnapshot,
        fx: float,
        fy: float,
        fw: float,
        fh: float,
        margin: float,
    ) -> None:
        c = self.cp.cairo
        ctx = self._ctx

        c.cairo_set_source_rgb(ctx, *C_HEADER)
        c.cairo_rectangle(ctx, fx, fy, fw, fh)
        c.cairo_fill(ctx)
        c.cairo_set_source_rgb(ctx, *C_BORDER)
        c.cairo_set_line_width(ctx, 1.0)
        c.cairo_move_to(ctx, fx, fy + 0.5)
        c.cairo_line_to(ctx, fx + fw, fy + 0.5)
        c.cairo_stroke(ctx)

        now_mono = time.monotonic()
        toast_active = now_mono < self.toast_until and bool(self.toast_text)
        avail_leg_w = fw - 2.0 * margin

        if toast_active:
            ttw, _ = self._text_size(self.toast_text, self._f_xs)
            tw_pill = ttw + 18.0
            tx = fx + fw - margin - tw_pill
            ty = fy + (fh - 19.0) * 0.5
            self._rounded_rect(tx, ty, tw_pill, 19.0, 4.0)
            c.cairo_set_source_rgba(ctx, 0.11, 0.20, 0.17, 0.96)
            c.cairo_fill_preserve(ctx)
            c.cairo_set_source_rgba(ctx, *C_GREEN, 0.90)
            c.cairo_set_line_width(ctx, 1.0)
            c.cairo_stroke(ctx)
            self._text(tx + tw_pill * 0.5, ty + 2.5, self.toast_text, self._f_xs, (*C_GREEN, 0.98), align="center")
            avail_leg_w = max(60.0, tx - (fx + margin) - 12.0)

        legend = (
            "j/k browse  ·  Enter play (-3s)  ·  Tab flip A/B  ·  a/b sug/orig  ·  c at mark  ·  "
            "Space play/pause  ·  ←/→ ±5s  ·  y accept  ·  x reject  ·  u pending  ·  d diff  ·  q quit"
        )
        self._text(
            fx + margin,
            fy + (fh - 13.0) * 0.5,
            legend,
            self._f_xs,
            (*C_MUTED, 0.92),
            max_w=avail_leg_w,
        )


def _dispatch_suggest_keydown(
    ksym: int,
    kmod: int,
    repeat: int,
    controller: SuggestController,
    ui_renderer: SuggestCairoRenderer,
    queued_seconds: float = 0.0,
    sync_audio: Optional[Any] = None,
    arm_fade: Optional[Any] = None,
    copy_ref: Optional[Any] = None,
    toggle_fullscreen: Optional[Any] = None,
) -> bool:
    """Dispatches a single `SDL_KEYDOWN` event for `monochord suggest`. Returns `False` on quit."""
    shift = bool(kmod & KMOD_SHIFT)
    ctrl_mod = bool(kmod & KMOD_CTRL)

    def _do_sync(hard_jump: bool = False) -> None:
        if hard_jump and callable(arm_fade):
            arm_fade()
        if callable(sync_audio):
            sync_audio()

    if ksym == SDLK_q and not repeat:
        return False
    if ksym == SDLK_ESCAPE and not repeat:
        if ui_renderer.diff_mode:
            ui_renderer.diff_mode = False
            return True
        return False

    if ksym == SDLK_SPACE and not repeat:
        was_playing = controller.playing
        now_p = controller.toggle_play_pause(queued_seconds=queued_seconds)
        _do_sync(hard_jump=(now_p and not was_playing))
        if now_p:
            ui_renderer.reset_wheel_offsets()
    elif ksym == SDLK_j:
        controller.select_delta(1, queued_seconds=queued_seconds)
        _do_sync(hard_jump=False)
    elif ksym == SDLK_k:
        controller.select_delta(-1, queued_seconds=queued_seconds)
        _do_sync(hard_jump=False)
    elif ksym == SDLK_DOWN:
        if ui_renderer.diff_mode:
            ui_renderer.scroll_diff(28.0)
        else:
            controller.select_delta(1, queued_seconds=queued_seconds)
            _do_sync(hard_jump=False)
    elif ksym == SDLK_UP:
        if ui_renderer.diff_mode:
            ui_renderer.scroll_diff(-28.0)
        else:
            controller.select_delta(-1, queued_seconds=queued_seconds)
            _do_sync(hard_jump=False)
    elif ksym == SDLK_PAGEDOWN:
        snap_cur = ui_renderer._last_snap or controller.snapshot(queued_seconds=queued_seconds)
        if ui_renderer.is_effective_diff_mode(snap_cur):
            ui_renderer.scroll_diff(180.0)
        else:
            ui_renderer.scroll_rationale(120.0)
    elif ksym == SDLK_PAGEUP:
        snap_cur = ui_renderer._last_snap or controller.snapshot(queued_seconds=queued_seconds)
        if ui_renderer.is_effective_diff_mode(snap_cur):
            ui_renderer.scroll_diff(-180.0)
        else:
            ui_renderer.scroll_rationale(-120.0)
    elif ksym in (SDLK_RETURN, SDLK_KP_ENTER) and not repeat:
        if controller.selected_suggestion is None:
            ui_renderer.set_toast("No suggestions loaded")
        else:
            controller.audition_selected(preroll_seconds=controller.DEFAULT_PREROLL_SECONDS)
            ui_renderer.reset_wheel_offsets()
            _do_sync(hard_jump=True)
            sel = controller.selected_suggestion
            if sel is not None:
                ui_renderer.set_toast(f"▶ Audition {sel.id} (-3s pre-roll)")
    elif ksym == SDLK_TAB and not repeat:
        new_mode = controller.flip_source(queued_seconds=queued_seconds)
        _do_sync(hard_jump=False)
        ui_renderer.set_toast(f"Source → {new_mode.upper()}")
    elif ksym == SDLK_a and not repeat:
        controller.set_source_mode("suggestion", queued_seconds=queued_seconds)
        _do_sync(hard_jump=False)
        ui_renderer.set_toast("Source → SUGGESTION")
    elif ksym == SDLK_b and not repeat:
        controller.set_source_mode("original", queued_seconds=queued_seconds)
        _do_sync(hard_jump=False)
        ui_renderer.set_toast("Source → ORIGINAL")
    elif ksym == SDLK_c and not repeat:
        if ctrl_mod or shift:
            if callable(copy_ref):
                copy_ref()
        elif controller.selected_suggestion is None:
            ui_renderer.set_toast("No suggestions loaded")
        else:
            controller.jump_to_change()
            ui_renderer.reset_wheel_offsets()
            _do_sync(hard_jump=True)
            sel = controller.selected_suggestion
            if sel is not None:
                ui_renderer.set_toast(f"▶ At change ({format_mmss(sel.start_s)})")
    elif ksym == SDLK_LEFT:
        controller.seek_delta(-(15.0 if shift else 5.0), queued_seconds=queued_seconds)
        ui_renderer.reset_wheel_offsets()
        _do_sync(hard_jump=True)
    elif ksym == SDLK_RIGHT:
        controller.seek_delta(15.0 if shift else 5.0, queued_seconds=queued_seconds)
        ui_renderer.reset_wheel_offsets()
        _do_sync(hard_jump=True)
    elif ksym == SDLK_HOME:
        controller.seek(0.0)
        ui_renderer.reset_wheel_offsets()
        _do_sync(hard_jump=True)
    elif ksym == SDLK_END:
        controller.seek(controller.total_seconds)
        ui_renderer.reset_wheel_offsets()
        _do_sync(hard_jump=True)
    elif ksym in (SDLK_y, SDLK_x, SDLK_u) and not repeat:
        if controller.selected_suggestion is None:
            ui_renderer.set_toast("No suggestion selected")
        else:
            st_target = (
                "accepted"
                if ksym == SDLK_y
                else ("rejected" if ksym == SDLK_x else "pending")
            )
            updated = controller.set_decision(st_target)
            _col, sym = _decision_palette(updated.status)
            ui_renderer.set_toast(f"{sym} {updated.id}: {updated.status}")
    elif ksym == SDLK_d and not repeat:
        snap_cur = ui_renderer._last_snap or controller.snapshot(queued_seconds=queued_seconds)
        if snap_cur.selected is not None and ui_renderer.has_audible_diff_stems(snap_cur):
            now_diff = ui_renderer.toggle_diff_mode()
            ui_renderer.set_toast("Unified diff view" if now_diff else "Diffed stems view")
        else:
            ui_renderer.diff_mode = False
    elif ksym == SDLK_LEFTBRACKET and not repeat:
        ui_renderer.cycle_diff_stem_page(-1)
    elif ksym == SDLK_RIGHTBRACKET and not repeat:
        ui_renderer.cycle_diff_stem_page(1)
    elif ksym == SDLK_r and not repeat:
        n_loaded = controller.reload_suggestions()
        ui_renderer.clear_surface_cache()
        ui_renderer.reset_scroll_offsets()
        _do_sync(hard_jump=True)
        ui_renderer.set_toast(f"↻ Reloaded ({n_loaded} suggestion{'s' if n_loaded != 1 else ''})")
    elif ksym in (SDLK_F11, SDLK_f) and not repeat:
        if callable(toggle_fullscreen):
            toggle_fullscreen()
    return True


def run_suggest_gui(
    target: Any = ".",
    baseline_wav: Optional[str] = None,
    start_seconds: float = 0.0,
    fullscreen: bool = True,
    max_frames: Optional[int] = None,
    auto_play: bool = False,
) -> int:
    """Runs the decluttered `SDL2` + `Cairo` suggestion review window (`monochord suggest`)."""
    init_start_sec = validate_nonneg_seconds(start_seconds, "--start")
    suggest_target = (
        target if isinstance(target, SuggestTarget) else resolve_suggest_target(str(target))
    )
    resolved_wav = (
        os.path.abspath(baseline_wav)
        if baseline_wav is not None
        else resolve_baseline_wav(suggest_target, render_baseline=False)
    )

    cp_check = _get_cp()
    assert cp_check is not None
    sdl_wrap = _get_sdl()
    sdl = sdl_wrap.sdl

    if os.environ.get("WAYLAND_DISPLAY") and "SDL_VIDEODRIVER" not in os.environ:
        sdl.SDL_SetHint(b"SDL_VIDEODRIVER", b"wayland,x11")

    if sdl.SDL_Init(SDL_INIT_VIDEO) != 0:
        err_msg = (sdl.SDL_GetError() or b"unknown SDL_Init error").decode("utf-8", errors="replace")
        raise RuntimeError(
            f"could not initialize graphical display ({err_msg}). "
            "Run inside a desktop Wayland/X11 session."
        )

    window = None
    renderer = None
    texture = None
    tex_size = (0, 0)
    audio: Optional[SDLSuggestAudio] = None
    ui_renderer: Optional[SuggestCairoRenderer] = None

    try:
        with SuggestController(
            target=suggest_target,
            baseline_wav=resolved_wav,
            initial_seconds=init_start_sec,
        ) as controller:
            win_flags = SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI
            is_fullscreen = bool(fullscreen)
            if is_fullscreen:
                win_flags |= SDL_WINDOW_FULLSCREEN_DESKTOP

            win_title = f"Monochord Suggest — {suggest_target.title}".encode("utf-8")
            window = sdl.SDL_CreateWindow(
                win_title,
                SDL_WINDOWPOS_CENTERED,
                SDL_WINDOWPOS_CENTERED,
                1600,
                940,
                win_flags,
            )
            if not window:
                err_msg = (sdl.SDL_GetError() or b"SDL_CreateWindow failed").decode("utf-8", errors="replace")
                raise RuntimeError(f"failed to create suggestion review window: {err_msg}")
            sdl.SDL_SetWindowMinimumSize(window, 640, 420)

            renderer = sdl.SDL_CreateRenderer(
                window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC
            )
            if not renderer:
                renderer = sdl.SDL_CreateRenderer(window, -1, SDL_RENDERER_SOFTWARE)
            if not renderer:
                err_msg = (sdl.SDL_GetError() or b"SDL_CreateRenderer failed").decode("utf-8", errors="replace")
                raise RuntimeError(f"failed to create SDL2 renderer: {err_msg}")

            lw = ctypes.c_int(1600)
            lh = ctypes.c_int(940)
            pw = ctypes.c_int(1600)
            ph = ctypes.c_int(940)
            sdl.SDL_GetWindowSize(window, ctypes.byref(lw), ctypes.byref(lh))
            sdl.SDL_GetRendererOutputSize(renderer, ctypes.byref(pw), ctypes.byref(ph))

            ui_renderer = SuggestCairoRenderer(
                controller,
                logical_w=max(640, lw.value),
                logical_h=max(420, lh.value),
                phys_w=max(640, pw.value),
                phys_h=max(420, ph.value),
            )
            audio = SDLSuggestAudio(sdl_wrap, controller)

            if auto_play:
                controller.set_playing(True)
                audio.arm_fade_in()
                audio.sync()

            ev_buf = ctypes.create_string_buffer(64)
            running = True
            frame_count = 0

            def _copy_ref() -> None:
                assert audio is not None
                assert ui_renderer is not None
                snap_now = controller.snapshot(queued_seconds=audio.queued_seconds())
                _copy_to_clipboard(sdl_wrap, snap_now.agent_ref)
                ui_renderer.set_toast("✓ Copied Ref!")

            def _toggle_fullscreen() -> None:
                nonlocal is_fullscreen
                is_fullscreen = not is_fullscreen
                sdl.SDL_SetWindowFullscreen(
                    window, SDL_WINDOW_FULLSCREEN_DESKTOP if is_fullscreen else 0
                )

            def _win_to_logical(raw_x: int, raw_y: int) -> Tuple[float, float]:
                assert ui_renderer is not None
                sx_m = ui_renderer.logical_w / float(max(1, lw.value))
                sy_m = ui_renderer.logical_h / float(max(1, lh.value))
                return raw_x * sx_m, raw_y * sy_m

            cur_mx_i = ctypes.c_int(0)
            cur_my_i = ctypes.c_int(0)

            while running:
                while sdl.SDL_PollEvent(ev_buf) != 0:
                    ev_type = struct.unpack_from("<I", ev_buf, 0)[0]
                    if ev_type == SDL_QUIT:
                        running = False
                        break

                    if ev_type == SDL_WINDOWEVENT:
                        w_ev = struct.unpack_from("<B", ev_buf, 12)[0]
                        if w_ev in (
                            SDL_WINDOWEVENT_RESIZED,
                            SDL_WINDOWEVENT_SIZE_CHANGED,
                            SDL_WINDOWEVENT_EXPOSED,
                        ):
                            sdl.SDL_GetWindowSize(window, ctypes.byref(lw), ctypes.byref(lh))
                            sdl.SDL_GetRendererOutputSize(renderer, ctypes.byref(pw), ctypes.byref(ph))
                            ui_renderer.resize(lw.value, lh.value, pw.value, ph.value)

                    elif ev_type == SDL_KEYDOWN:
                        ksym, kmod = struct.unpack_from("<iH", ev_buf, 20)
                        repeat = struct.unpack_from("<B", ev_buf, 13)[0]
                        if not _dispatch_suggest_keydown(
                            ksym=ksym,
                            kmod=kmod,
                            repeat=repeat,
                            controller=controller,
                            ui_renderer=ui_renderer,
                            queued_seconds=audio.queued_seconds(),
                            sync_audio=audio.sync,
                            arm_fade=audio.arm_fade_in,
                            copy_ref=_copy_ref,
                            toggle_fullscreen=_toggle_fullscreen,
                        ):
                            running = False
                            break

                    elif ev_type == SDL_MOUSEBUTTONDOWN:
                        btn = struct.unpack_from("<B", ev_buf, 16)[0]
                        clicks = struct.unpack_from("<B", ev_buf, 18)[0]
                        raw_mx, raw_my = struct.unpack_from("<ii", ev_buf, 20)
                        mx, my = _win_to_logical(raw_mx, raw_my)
                        if btn == 1:
                            q_sec = audio.queued_seconds()
                            if ui_renderer.hit_test_play_btn(mx, my):
                                was_p = controller.playing
                                now_p = controller.toggle_play_pause(queued_seconds=q_sec)
                                if now_p and not was_p:
                                    audio.arm_fade_in()
                                audio.sync()
                            elif ui_renderer.hit_test_mode_pill(mx, my):
                                new_m = controller.flip_source(queued_seconds=q_sec)
                                audio.sync()
                                ui_renderer.set_toast(f"Source → {new_m.upper()}")
                            elif ui_renderer.hit_test_copy_btn(mx, my):
                                _copy_ref()
                            else:
                                reg_pill = ui_renderer.hit_test_region_pill(mx, my)
                                if reg_pill is not None:
                                    controller.audition_suggestion(reg_pill["index"])
                                    ui_renderer.reset_wheel_offsets()
                                    audio.arm_fade_in()
                                    audio.sync()
                                    ui_renderer.set_toast(f"▶ Audition {reg_pill['id']} (-3s)")
                                    continue

                                scrub_t = ui_renderer.hit_test_scrubber(mx, my)
                                if scrub_t is not None:
                                    controller.begin_scrub(scrub_t, queued_seconds=q_sec)
                                    ui_renderer.reset_wheel_offsets()
                                    audio.sync()
                                    sdl.SDL_CaptureMouse(1)
                                    continue

                                sug_row = ui_renderer.hit_test_suggestion_row(mx, my)
                                if sug_row is not None:
                                    if sug_row["play_hit"] or clicks >= 2:
                                        controller.audition_suggestion(sug_row["index"])
                                        ui_renderer.reset_wheel_offsets()
                                        audio.arm_fade_in()
                                        audio.sync()
                                        ui_renderer.set_toast(f"▶ Audition {sug_row['id']} (-3s)")
                                    else:
                                        controller.select_suggestion(sug_row["index"], queued_seconds=q_sec)
                                        audio.sync()
                                    continue

                                dec_hit = ui_renderer.hit_test_decision_btn(mx, my)
                                if dec_hit is not None and controller.selected_suggestion is not None:
                                    upd = controller.set_decision(dec_hit)
                                    _dc, dsym = _decision_palette(upd.status)
                                    ui_renderer.set_toast(f"{dsym} {upd.id}: {upd.status}")
                                    continue

                                if ui_renderer.hit_test_diff_toggle(mx, my):
                                    snap_now = ui_renderer._last_snap or controller.snapshot(queued_seconds=q_sec)
                                    if ui_renderer.has_audible_diff_stems(snap_now):
                                        now_d = ui_renderer.toggle_diff_mode()
                                        ui_renderer.set_toast("Unified diff view" if now_d else "Diffed stems view")
                                    continue

                                st_pill = ui_renderer.hit_test_diff_stem_pill(mx, my)
                                if st_pill is not None:
                                    ui_renderer.cycle_diff_stem_page(1)
                                    continue

                                stem_hit = ui_renderer.hit_test_stem_line(mx, my)
                                if stem_hit is not None:
                                    st_nm, st_ln = stem_hit
                                    snap_now = controller.snapshot(queued_seconds=q_sec)
                                    script_nm = (
                                        os.path.basename(snap_now.trace.script_path)
                                        if snap_now.trace.script_path
                                        else snap_now.title
                                    )
                                    src_lbl = (
                                        f"_suggestions/{snap_now.selected.id}/{script_nm}"
                                        if (snap_now.suggestion_audible and snap_now.selected is not None)
                                        else script_nm
                                    )
                                    targeted_ref = (
                                        f"{src_lbl}:{st_ln} (stem '{st_nm}', "
                                        f"Bar {snap_now.position.bar} "
                                        f"Beat {format_beat_in_bar(snap_now.position)}, "
                                        f"{format_mmss(snap_now.position_seconds)})"
                                    )
                                    _copy_to_clipboard(sdl_wrap, targeted_ref)
                                    ui_renderer.set_toast(f"✓ Copied {st_nm}:L{st_ln}")

                    elif ev_type == SDL_MOUSEMOTION:
                        raw_mx, raw_my = struct.unpack_from("<ii", ev_buf, 20)
                        mx, my = _win_to_logical(raw_mx, raw_my)
                        ui_renderer.hover_xy = (mx, my)
                        if controller.scrubbing:
                            sx_r, _sy_r, sw_r, _sh_r = ui_renderer.scrubber_rect
                            frac = max(0.0, min(1.0, (mx - sx_r) / max(1.0, sw_r)))
                            controller.update_scrub(frac * controller.total_seconds)
                            audio.sync()

                    elif ev_type == SDL_MOUSEBUTTONUP:
                        btn = struct.unpack_from("<B", ev_buf, 16)[0]
                        if btn == 1 and controller.scrubbing:
                            sdl.SDL_CaptureMouse(0)
                            resumed = controller.end_scrub()
                            if resumed:
                                audio.arm_fade_in()
                            audio.sync()

                    elif ev_type == SDL_MOUSEWHEEL:
                        _wx, wy, wdir = struct.unpack_from("<iiI", ev_buf, 16)
                        sdl.SDL_GetMouseState(ctypes.byref(cur_mx_i), ctypes.byref(cur_my_i))
                        wmx, wmy = _win_to_logical(cur_mx_i.value, cur_my_i.value)
                        eff_wy = -wy if wdir == 1 else wy
                        if eff_wy != 0:
                            ui_renderer.handle_mouse_wheel(wmx, wmy, float(eff_wy))

                if not running:
                    break

                audio.sync()
                ui_renderer.render_frame(queued_seconds=audio.queued_seconds())

                need_size = (ui_renderer.phys_w, ui_renderer.phys_h)
                if texture is None or tex_size != need_size:
                    if texture is not None:
                        sdl.SDL_DestroyTexture(texture)
                    texture = sdl.SDL_CreateTexture(
                        renderer,
                        SDL_PIXELFORMAT_ARGB8888,
                        SDL_TEXTUREACCESS_STREAMING,
                        need_size[0],
                        need_size[1],
                    )
                    tex_size = need_size

                if texture is not None:
                    sdl.SDL_UpdateTexture(
                        texture,
                        None,
                        ui_renderer.pixels.ctypes.data_as(ctypes.c_void_p),
                        need_size[0] * 4,
                    )
                    sdl.SDL_RenderClear(renderer)
                    sdl.SDL_RenderCopy(renderer, texture, None, None)
                    sdl.SDL_RenderPresent(renderer)

                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    break

                sdl.SDL_Delay(14)

    finally:
        if audio is not None:
            audio.close()
        if ui_renderer is not None:
            ui_renderer.close()
        if texture is not None:
            sdl.SDL_DestroyTexture(texture)
        if renderer is not None:
            sdl.SDL_DestroyRenderer(renderer)
        if window is not None:
            sdl.SDL_DestroyWindow(window)
        sdl.SDL_Quit()

    return 0


run_suggest_gui_app = run_suggest_gui
