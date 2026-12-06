"""Headless `Cairo` + `SDL2` tests for Priority 1.3 (`monochord suggest` review GUI)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import ctypes
import ctypes.util
import io
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from monochord.cli import main as cli_main
from monochord.player import _trace_movement_script_impl
from monochord.suggest import (
    SuggestController,
    load_decisions,
    resolve_suggest_target,
    run_suggest_app,
    save_decision,
)


def _has_cairo_pango() -> bool:
    return all(
        ctypes.util.find_library(name)
        for name in ("cairo", "pango-1.0", "pangocairo-1.0", "gobject-2.0")
    )


def _has_sdl2() -> bool:
    return bool(ctypes.util.find_library("SDL2-2.0")) and _has_cairo_pango()


_TEMPLATE_SONG = """from monochord import *

LEAD_AMP = 0.24


with run_track("render/song.wav", play_after=False):
    use_bpm(120)

    @in_thread
    def drums():
        for _ in range(7):
            play("C2", synth="tri", sustain=0.08, release=0.05, amp=0.20)
            sleep(2.0)

    @in_thread
    def bass():
        for _ in range(14):
            play("C2", synth="sine", sustain=0.55, release=0.10, amp=0.24)
            sleep(1.0)

    @in_thread
    def pad():
        for _ in range(4):
            play(["C3", "G3"], synth="sine", sustain=2.8, release=0.3, amp=0.14)
            sleep(3.5)

    @in_thread
    def lead():
        # removable opening comment
        for _ in range(7):
            play("E4", synth="sine", sustain=0.60, release=0.15, amp=LEAD_AMP)
            sleep(1.0)
            play("G4", synth="sine", sustain=0.60, release=0.15, amp=LEAD_AMP)
            sleep(1.0)

    @in_thread
    def arp():
        for _ in range(14):
            play("B4", synth="tri", sustain=0.25, release=0.10, amp=0.14)
            sleep(1.0)
"""


def _write_proposal(
    proj_dir: str,
    sug_id: str,
    code: str,
    meta: dict,
) -> str:
    sug_dir = os.path.join(proj_dir, "_suggestions", sug_id)
    os.makedirs(sug_dir, exist_ok=True)
    with open(os.path.join(sug_dir, "song.py"), "w", encoding="utf-8") as f:
        f.write(code)
    payload = {
        "id": sug_id,
        "title": f"Proposal {sug_id}",
        "summary": "Sculpt harmonic presence in middle passage.",
        "rationale": "Improves melodic clarity without masking low frequencies.",
        "start_s": 2.0,
        "duration_s": 10.0,
        "section": "Development",
        "scope": "lead",
        **meta,
    }
    with open(os.path.join(sug_dir, "suggestion.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return sug_dir


def _surface_rgba_array(cp: object, surf_ptr: int, width: int, height: int) -> np.ndarray:
    """Reads an offscreen Cairo ARGB32 surface into `(height, width, 4)` `(R, G, B, A)` uint8."""
    c = cp.cairo  # type: ignore[attr-defined]
    c.cairo_surface_flush(surf_ptr)
    c.cairo_image_surface_get_data.argtypes = [ctypes.c_void_p]
    c.cairo_image_surface_get_data.restype = ctypes.c_void_p
    c.cairo_image_surface_get_stride.argtypes = [ctypes.c_void_p]
    c.cairo_image_surface_get_stride.restype = ctypes.c_int
    data_ptr = c.cairo_image_surface_get_data(surf_ptr)
    stride = c.cairo_image_surface_get_stride(surf_ptr)
    raw = ctypes.string_at(data_ptr, stride * height)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, stride // 4, 4))[:, :width, :]
    # Little-endian ARGB32 in memory is [B, G, R, A]
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 2]
    out[..., 1] = arr[..., 1]
    out[..., 2] = arr[..., 0]
    out[..., 3] = arr[..., 3]
    return out


def _rect_rgb_mean(
    pixels_argb: np.ndarray,
    rect: tuple[float, float, float, float],
    sx: float = 1.0,
    sy: float = 1.0,
) -> tuple[float, float, float]:
    x, y, w, h = rect
    x0 = max(0, int(round(x * sx)))
    y0 = max(0, int(round(y * sy)))
    x1 = min(pixels_argb.shape[1], max(x0 + 1, int(round((x + w) * sx))))
    y1 = min(pixels_argb.shape[0], max(y0 + 1, int(round((y + h) * sy))))
    sub = pixels_argb[y0:y1, x0:x1]
    r = float(np.mean((sub >> 16) & 0xFF))
    g = float(np.mean((sub >> 8) & 0xFF))
    b = float(np.mean(sub & 0xFF))
    return r, g, b


@unittest.skipUnless(_has_cairo_pango(), "Cairo/Pango shared libraries not installed")
class TestSuggestGui(unittest.TestCase):
    """Tests `SuggestCairoRenderer`, `SDLSuggestAudio`, hit-testing, and keyboard/mouse dispatch."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_tmp = tempfile.TemporaryDirectory()
        cls.template_proj = os.path.join(cls._shared_tmp.name, "suggest_gui_proj")
        os.makedirs(cls.template_proj, exist_ok=True)
        script_path = os.path.join(cls.template_proj, "song.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(_TEMPLATE_SONG)

        _, sess = _trace_movement_script_impl(script_path, raise_on_error=True)
        assert sess is not None
        sess.backend.compute_lufs = False
        sess.backend.render_wav(
            os.path.join(cls.template_proj, "render", "song.wav"),
            collect_stem_stats=False,
        )

        # s01: deletes a line, modifies a line, and inserts a new line strictly inside `def lead()`
        s01_code = (
            _TEMPLATE_SONG.replace("        # removable opening comment\n", "")
            .replace(
                '            play("E4", synth="sine", sustain=0.60, release=0.15, amp=LEAD_AMP)',
                '            play("B4", synth="tri", sustain=0.55, release=0.15, amp=0.36)',
            )
            .replace(
                '            play("G4", synth="sine", sustain=0.60, release=0.15, amp=LEAD_AMP)\n'
                "            sleep(1.0)",
                '            play("G4", synth="sine", sustain=0.60, release=0.15, amp=LEAD_AMP)\n'
                "            # added upper-register articulation note\n"
                '            play("D5", synth="tri", sustain=0.25, release=0.10, amp=0.24)\n'
                "            sleep(1.0)",
            )
        )
        _write_proposal(
            cls.template_proj,
            "s01_lead_focus",
            s01_code,
            {
                "title": "Upper-third triangle lead",
                "start_s": 1.0,
                "duration_s": 6.0,
            },
        )

        # s02: edits `bass` and `arp` ONLY (`sleep(1.5)` in `arp` sets `timing_matches=False` while keeping `drums`/`pad`/`lead` untouched)
        s02_code = (
            _TEMPLATE_SONG.replace(
                '            play("C2", synth="sine", sustain=0.55, release=0.10, amp=0.24)\n'
                "            sleep(1.0)",
                '            play("G1", synth="tri", sustain=0.80, release=0.15, amp=0.32)\n            sleep(1.0)',
            )
            .replace(
                '            play("B4", synth="tri", sustain=0.25, release=0.10, amp=0.14)\n'
                "            sleep(1.0)",
                '            play("E5", synth="sine", sustain=0.35, release=0.10, amp=0.22)\n            sleep(1.5)',
            )
        )
        _write_proposal(
            cls.template_proj,
            "s02_bass_arp_tempo",
            s02_code,
            {
                "title": "Slower grounded bass & arp",
                "start_s": 1.5,
                "duration_s": 6.0,
                "scope": "bass, arp",
            },
        )

        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli_main(["suggest", "render", cls.template_proj, "--all", "--json"])
        if rc != 0:
            raise RuntimeError(f"template suggest render failed: {err.getvalue() or out.getvalue()}")

        # s03: top-level / zero-diff-stems proposal (copies s01 clip, sets diff_stems=[] to test auto-diff fallback)
        s03_dir = os.path.join(cls.template_proj, "_suggestions", "s03_toplevel_only")
        shutil.copytree(
            os.path.join(cls.template_proj, "_suggestions", "s01_lead_focus"),
            s03_dir,
        )
        s03_meta_p = os.path.join(s03_dir, "suggestion.json")
        with open(s03_meta_p, "r", encoding="utf-8") as f:
            s03_meta = json.load(f)
        s03_meta["id"] = "s03_toplevel_only"
        s03_meta["title"] = "Top-level constant tweak"
        s03_meta["diff_stems"] = []
        s03_meta["start_s"] = 1.0
        s03_meta["duration_s"] = 6.0
        with open(s03_meta_p, "w", encoding="utf-8") as f:
            json.dump(s03_meta, f, indent=2)

        # s04: 5 diff_stems (> MAX_VISIBLE_DIFF_STEMS=4) to test `[` / `]` diff-stem paging
        s04_dir = os.path.join(cls.template_proj, "_suggestions", "s04_five_stems")
        shutil.copytree(
            os.path.join(cls.template_proj, "_suggestions", "s01_lead_focus"),
            s04_dir,
        )
        s04_meta_p = os.path.join(s04_dir, "suggestion.json")
        with open(s04_meta_p, "r", encoding="utf-8") as f:
            s04_meta = json.load(f)
        s04_meta["id"] = "s04_five_stems"
        s04_meta["title"] = "Full-ensemble five-stem variation"
        s04_meta["diff_stems"] = ["drums", "bass", "pad", "lead", "arp"]
        s04_meta["start_s"] = 1.0
        s04_meta["duration_s"] = 6.0
        with open(s04_meta_p, "w", encoding="utf-8") as f:
            json.dump(s04_meta, f, indent=2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _clone_project(self, name: str = "proj") -> str:
        dst = os.path.join(self.tmp.name, name)
        shutil.copytree(self.template_proj, dst)
        return dst

    def test_resolutions_hidpi_zero_spectrogram_and_clean_close(self) -> None:
        from monochord.player_gui import SuggestCairoRenderer

        with mock.patch(
            "monochord.player.StreamingSpectrogram",
            side_effect=AssertionError("StreamingSpectrogram must never be instantiated in suggest GUI"),
        ):
            with SuggestController(self.template_proj, initial_seconds=3.5) as ctrl:
                self.assertFalse(hasattr(ctrl, "spectrogram"))
                self.assertFalse(hasattr(ctrl, "get_spectrogram_tile"))

                # 1. 1920x1080 standard 1x
                ui = SuggestCairoRenderer(ctrl, logical_w=1920, logical_h=1080)
                try:
                    self.assertFalse(hasattr(ui, "_draw_spectrogram_panel"))
                    snap_1080 = ui.render_frame()
                    self.assertEqual(ui.pixels.shape, (1080, 1920))
                    self.assertGreater(int(np.count_nonzero(ui.pixels)), 200_000)
                    self.assertTrue(snap_1080.suggestion_audible)

                    # 2. 1280x720 logical @ 2x HiDPI (2560x1440 physical)
                    ui.resize(1280, 720, 2560, 1440)
                    ui.render_frame()
                    self.assertEqual(ui.pixels.shape, (1440, 2560))
                    self.assertGreater(int(np.count_nonzero(ui.pixels)), 400_000)

                    # 3. 640x420 minimum window size
                    ui.resize(640, 420, 640, 420)
                    ui.render_frame()
                    self.assertEqual(ui.pixels.shape, (420, 640))
                    self.assertGreater(int(np.count_nonzero(ui.pixels)), 40_000)

                    png_path = os.path.join(self.tmp.name, "frame_640.png")
                    ui.write_png(png_path)
                    self.assertTrue(os.path.isfile(png_path))
                    self.assertGreater(os.path.getsize(png_path), 1000)
                finally:
                    ui.close()
                    self.assertEqual(len(ui._stem_surfaces), 0)
                    self.assertIsNone(ui._surf)
                    self.assertIsNone(ui._ctx)
                    self.assertIsNone(ui._layout)

    def test_diff_stems_only_trace_switching_cache_separation_and_line_tints(self) -> None:
        from monochord.player_gui import SuggestCairoRenderer

        with SuggestController(self.template_proj, initial_seconds=0.5) as ctrl:
            ui = SuggestCairoRenderer(ctrl, logical_w=1600, logical_h=900)
            try:
                # 1. At t=0.5s (before s01's start_s=2.0): SUGGESTION is ARMED, ORIGINAL is audible
                snap_pre = ui.render_frame()
                self.assertEqual(snap_pre.selected.id, "s01_lead_focus")
                self.assertEqual(snap_pre.source_mode, "suggestion")
                self.assertFalse(snap_pre.suggestion_audible)
                self.assertIs(snap_pre.trace, snap_pre.orig_trace)
                # Strictly `lead` rendered; unchanged `drums`, `bass`, `pad`, `arp` excluded!
                self.assertEqual(len(snap_pre.orig_trace.stems), 5)
                self.assertEqual([p["stem_name"] for p in ui.stem_panel_hit], ["lead"])
                self.assertEqual(ui.stem_panel_hit[0]["source_tag"], "orig")
                rgb_armed = _rect_rgb_mean(ui.pixels, ui.mode_pill_rect)

                # 2. Seek to t=4.0s (inside [2.0, 12.0]): SUGGESTION is ACTIVE & AUDIBLE
                ctrl.seek(4.0)
                snap_act = ui.render_frame()
                self.assertTrue(snap_act.suggestion_audible)
                self.assertIs(snap_act.trace, snap_act.sug_trace)
                self.assertEqual([p["stem_name"] for p in ui.stem_panel_hit], ["lead"])
                self.assertEqual(ui.stem_panel_hit[0]["source_tag"], "sug")
                rgb_active = _rect_rgb_mean(ui.pixels, ui.mode_pill_rect)

                # Mode pill lights up bright emerald green when suggestion_audible == True
                self.assertGreater(rgb_active[1], rgb_armed[1] + 40.0)
                self.assertGreater(rgb_active[1], rgb_active[0] + 35.0)

                # Verify surface cache holds distinct ("orig", ...) and ("sug", ...) entries (zero collision)
                cache_tags = {k[0] for k in ui._stem_surfaces.keys()}
                self.assertEqual(cache_tags, {"orig", "sug"})

                # Inspect pre-rendered suggestion stem surface vs original surface for green/amber/coral tints
                orig_surf = next(v for k, v in ui._stem_surfaces.items() if k[0] == "orig")
                sug_surf = next(v for k, v in ui._stem_surfaces.items() if k[0] == "sug")
                orig_rgba = _surface_rgba_array(ui.cp, orig_surf.surf, orig_surf.surf_w, orig_surf.surf_h)
                sug_rgba = _surface_rgba_array(ui.cp, sug_surf.surf, sug_surf.surf_w, sug_surf.surf_h)

                lines_map = snap_act.line_status["lines"]
                added_lns = [int(k) for k, v in lines_map.items() if v == "added"]
                mod_lns = [int(k) for k, v in lines_map.items() if v == "modified"]
                self.assertTrue(added_lns, f"expected added lines in {lines_map}")
                self.assertTrue(mod_lns, f"expected modified lines in {lines_map}")

                # Check right-half background strip of an added line (green tint: G >> R, B)
                add_ln = added_lns[0]
                ay0 = sug_surf.TOP_PAD + (add_ln - sug_surf.start_line) * sug_surf.line_h + 2
                ay1 = ay0 + sug_surf.line_h - 4
                add_bg = sug_rgba[ay0:ay1, int(sug_surf.surf_w * 0.78) : sug_surf.surf_w - 10]
                self.assertGreater(float(np.mean(add_bg[..., 1])), float(np.mean(add_bg[..., 0])) + 20.0)
                self.assertGreater(float(np.mean(add_bg[..., 3])), 35.0)

                # Check right-half background strip of a modified line (amber tint: R > G >> B)
                mod_ln = mod_lns[0]
                my0 = sug_surf.TOP_PAD + (mod_ln - sug_surf.start_line) * sug_surf.line_h + 2
                my1 = my0 + sug_surf.line_h - 4
                mod_bg = sug_rgba[my0:my1, int(sug_surf.surf_w * 0.78) : sug_surf.surf_w - 10]
                self.assertGreater(float(np.mean(mod_bg[..., 0])), float(np.mean(mod_bg[..., 2])) + 30.0)
                self.assertGreater(float(np.mean(mod_bg[..., 1])), float(np.mean(mod_bg[..., 2])) + 15.0)

                # Unchanged line on baseline surface has transparent background (alpha == 0) in right margin
                unch_bg = orig_rgba[ay0:ay1, int(orig_surf.surf_w * 0.85) : orig_surf.surf_w - 10]
                self.assertEqual(float(np.mean(unch_bg[..., 3])), 0.0)

                # Check coral deletion hairline at computed deleted_after boundary
                del_after_map = snap_act.line_status["deleted_after"]
                self.assertTrue(del_after_map, f"expected deleted_after in {snap_act.line_status}")
                del_ln = int(next(iter(del_after_map.keys())))
                del_y = sug_surf.TOP_PAD + (del_ln - sug_surf.start_line + 1) * sug_surf.line_h
                del_strip = sug_rgba[max(0, del_y - 1) : del_y + 2, int(sug_surf.surf_w * 0.5) : int(sug_surf.surf_w * 0.7)]
                self.assertGreater(float(np.max(del_strip[..., 0])), 180.0)
                self.assertGreater(float(np.max(del_strip[..., 0])), float(np.max(del_strip[..., 1])) + 50.0)

                # Regression: `pango_layout_set_markup` must NOT leak PangoAttrList colors/alpha into
                # subsequent line numbers (`pango_layout_set_attributes(layout, None)`).
                # Find `def lead():` (which starts with keyword `<span foreground="#B294BB">def</span>` at bytes 0..2)
                # and verify the very next unchanged line's line-number pixels use C_DIM (B >= R), not purple!
                lead_stem_orig = next(s for s in snap_act.orig_trace.stems if s.name == "lead")
                def_ln = next(
                    i + 1
                    for i, s in enumerate(snap_act.orig_trace.source_lines)
                    if s.strip().startswith("def lead(")
                )
                next_unchanged_ln = def_ln + 1
                ly0 = orig_surf.TOP_PAD + (next_unchanged_ln - orig_surf.start_line) * orig_surf.line_h
                ly1 = ly0 + orig_surf.line_h
                lnum_box = orig_rgba[ly0:ly1, : orig_surf.code_x - 8]
                ink_mask = lnum_box[..., 3] > 20
                self.assertTrue(np.any(ink_mask))
                # C_DIM = (0.310, 0.320, 0.390) has B > R, whereas leaked #B294BB / #F0C674 has R > G + 15
                mean_r = float(np.mean(lnum_box[..., 0][ink_mask]))
                mean_g = float(np.mean(lnum_box[..., 1][ink_mask]))
                mean_b = float(np.mean(lnum_box[..., 2][ink_mask]))
                self.assertGreater(mean_b, mean_r + 4.0)
                self.assertLess(abs(mean_r - mean_g), 8.0)

                # Also check a dimmed line outside `lead_stem_orig.fn_start..fn_end` right after `def pad():`
                def_pad_ln = next(
                    i + 1
                    for i, s in enumerate(snap_act.orig_trace.source_lines)
                    if s.strip().startswith("def pad(")
                )
                self.assertLess(def_pad_ln + 1, lead_stem_orig.fn_start)
                dy0 = orig_surf.TOP_PAD + (def_pad_ln + 1 - orig_surf.start_line) * orig_surf.line_h
                dy1 = dy0 + orig_surf.line_h
                dim_lnum_box = orig_rgba[dy0:dy1, : orig_surf.code_x - 8]
                self.assertLessEqual(int(np.max(dim_lnum_box[..., 3])), 90)
                dim_ink = dim_lnum_box[..., 3] > 10
                self.assertTrue(np.any(dim_ink))
                self.assertGreater(
                    float(np.mean(dim_lnum_box[..., 2][dim_ink])),
                    float(np.mean(dim_lnum_box[..., 0][dim_ink])) + 1.5,
                )

                # Regression: `hit_test_stem_line` uses `math.floor` so clicking at 85% down line L still hits L (not L+1)
                ph0 = ui.stem_panel_hit[0]
                vx, vy, vw, vh = ph0["vp_rect"]
                probe_ln = snap_act.diff_stem_states[0].line
                line_top_y = ph0["offset_y"] + sug_surf.TOP_PAD + (probe_ln - 1) * ph0["line_h"]
                self.assertTrue(vy + 2.0 <= line_top_y <= vy + vh - ph0["line_h"] - 2.0)
                hit_top_half = ui.hit_test_stem_line(vx + vw * 0.5, line_top_y + ph0["line_h"] * 0.15)
                hit_bot_half = ui.hit_test_stem_line(vx + vw * 0.5, line_top_y + ph0["line_h"] * 0.85)
                self.assertEqual(hit_top_half, ("lead", probe_ln))
                self.assertEqual(hit_bot_half, ("lead", probe_ln))

                # 3. Flip to ORIGINAL mode (`Tab`) at t=4.0s -> mode badge switches to gold/bypass
                ctrl.flip_source()
                snap_orig = ui.render_frame()
                self.assertEqual(snap_orig.source_mode, "original")
                self.assertFalse(snap_orig.suggestion_audible)
                self.assertIs(snap_orig.trace, snap_orig.orig_trace)
                self.assertEqual(ui.stem_panel_hit[0]["source_tag"], "orig")
                rgb_bypass = _rect_rgb_mean(ui.pixels, ui.mode_pill_rect)
                self.assertGreater(rgb_bypass[0], rgb_bypass[2] + 15.0)
                self.assertLess(rgb_bypass[1], rgb_active[1] - 35.0)

                # 4. Select s02 -> strictly renders `bass` and `arp`
                ctrl.select_suggestion(1)
                ui.render_frame()
                self.assertEqual([p["stem_name"] for p in ui.stem_panel_hit], ["bass", "arp"])
            finally:
                ui.close()

    def test_hit_testing_timeline_regions_sidebar_rows_diff_toggle_and_auto_fallback(self) -> None:
        from monochord.player_gui import (
            SDLK_DOWN,
            SDLK_ESCAPE,
            SDLK_PAGEDOWN,
            SDLK_RIGHTBRACKET,
            SDLK_UP,
            SDLK_d,
            SuggestCairoRenderer,
            _dispatch_suggest_keydown,
        )

        proj_dir = self._clone_project("hit_proj")
        sug_root = os.path.join(proj_dir, "_suggestions")
        save_decision(sug_root, "s01_lead_focus", "accepted")
        save_decision(sug_root, "s02_bass_arp_tempo", "rejected")

        with SuggestController(proj_dir, initial_seconds=2.5) as ctrl:
            ui = SuggestCairoRenderer(ctrl, logical_w=1600, logical_h=900)
            try:
                snap = ui.render_frame()
                self.assertEqual(len(ui.region_pill_rects), 4)
                self.assertEqual(len(ui.suggestion_row_rects), 4)

                # Region pills & scrubber must never collide; selected pill is drawn last (top-most)
                self.assertEqual(ui.region_pill_rects[-1]["id"], "s01_lead_focus")
                lanes_with_s01 = {p["id"]: p["rect"][1] for p in ui.region_pill_rects}
                for pill in ui.region_pill_rects:
                    rx, ry, rw, rh = pill["rect"]
                    mx, my = rx + rw * 0.5, ry + rh * 0.5
                    hit_r = ui.hit_test_region_pill(mx, my)
                    self.assertIsNotNone(hit_r)
                    self.assertIsNone(ui.hit_test_scrubber(mx, my))

                # Overlapping >=3 suggestions (`s01`, `s03`, `s04` all start at 1.0s):
                # Selecting `s04_five_stems` keeps identical lane assignments (`start_s` order) while z-raising `s04` to top!
                ctrl.select_suggestion(3)
                ui.render_frame()
                lanes_with_s04 = {p["id"]: p["rect"][1] for p in ui.region_pill_rects}
                self.assertEqual(lanes_with_s01, lanes_with_s04)
                self.assertEqual(ui.region_pill_rects[-1]["id"], "s04_five_stems")
                s04_rx, s04_ry, s04_rw, s04_rh = ui.region_pill_rects[-1]["rect"]
                top_hit = ui.hit_test_region_pill(s04_rx + s04_rw * 0.5, s04_ry + s04_rh * 0.5)
                self.assertIsNotNone(top_hit)
                assert top_hit is not None
                self.assertEqual(top_hit["id"], "s04_five_stems")
                ctrl.select_suggestion(0)
                snap = ui.render_frame()

                # Scrubber hit-test maps middle to 0.5 * total_seconds
                sx, sy, sw, sh = ui.scrubber_rect
                scrub_mid = ui.hit_test_scrubber(sx + sw * 0.5, sy + sh * 0.5)
                self.assertIsNotNone(scrub_mid)
                assert scrub_mid is not None
                self.assertAlmostEqual(scrub_mid, snap.total_seconds * 0.5, places=2)

                # Play pill, Mode pill, Copy button hit-testing
                for rect, fn in (
                    (ui.play_btn_rect, ui.hit_test_play_btn),
                    (ui.mode_pill_rect, ui.hit_test_mode_pill),
                    (ui.copy_btn_rect, ui.hit_test_copy_btn),
                ):
                    bx, by, bw, bh = rect
                    self.assertTrue(fn(bx + bw * 0.5, by + bh * 0.5))

                # Sidebar suggestion row click vs [▶] play button click
                row1 = next(r for r in ui.suggestion_row_rects if r["index"] == 1)
                rx, ry, rw, rh = row1["rect"]
                hit_body = ui.hit_test_suggestion_row(rx + 24.0, ry + rh * 0.5)
                self.assertIsNotNone(hit_body)
                assert hit_body is not None
                self.assertEqual(hit_body["id"], "s02_bass_arp_tempo")
                self.assertFalse(hit_body["play_hit"])

                px, py, pw, ph = row1["play_rect"]
                hit_play = ui.hit_test_suggestion_row(px + pw * 0.5, py + ph * 0.5)
                self.assertIsNotNone(hit_play)
                assert hit_play is not None
                self.assertTrue(hit_play["play_hit"])

                # Rationale header decision pills
                statuses_found = set()
                for d_btn in ui.decision_btn_rects:
                    dx, dy, dw, dh = d_btn["rect"]
                    st_hit = ui.hit_test_decision_btn(dx + dw * 0.5, dy + dh * 0.5)
                    self.assertEqual(st_hit, d_btn["status"])
                    statuses_found.add(st_hit)
                self.assertEqual(statuses_found, {"accepted", "rejected", "pending"})

                # [d] Unified diff toggle + scrolling + Escape back to stems
                self.assertFalse(ui.diff_mode)
                _dispatch_suggest_keydown(SDLK_d, 0, 0, ctrl, ui)
                self.assertTrue(ui.diff_mode)
                ui.render_frame()
                self.assertEqual(ui.stem_panel_hit, [])
                self.assertGreater(ui.diff_view_rect[2], 200.0)

                # Add extra diff lines on s01 in memory check via wheel/key scroll clamping
                _dispatch_suggest_keydown(SDLK_DOWN, 0, 0, ctrl, ui)
                _dispatch_suggest_keydown(SDLK_PAGEDOWN, 0, 0, ctrl, ui)
                vx, vy, vw, vh = ui.diff_view_rect
                self.assertTrue(ui.handle_mouse_wheel(vx + vw * 0.5, vy + vh * 0.5, -2.0))

                # Escape exits diff_mode without quitting (returns True)
                keep_running = _dispatch_suggest_keydown(SDLK_ESCAPE, 0, 0, ctrl, ui)
                self.assertTrue(keep_running)
                self.assertFalse(ui.diff_mode)

                # Auto-fallback to Unified Diff when `diff_stems` is empty (`s03_toplevel_only`) or has 0 events
                ctrl.select_suggestion(2)
                snap_s03 = ui.render_frame()
                self.assertEqual(snap_s03.selected.id, "s03_toplevel_only")
                self.assertEqual(snap_s03.diff_stems, ())
                self.assertFalse(ui.diff_mode)
                self.assertTrue(ui.is_effective_diff_mode(snap_s03))
                self.assertEqual(ui.stem_panel_hit, [])
                self.assertGreater(ui.diff_view_rect[2], 200.0)

                # Regression: `SDLK_d` on a 0-stem auto-fallback suggestion must NOT toggle phantom `diff_mode=True`
                _dispatch_suggest_keydown(SDLK_d, 0, 0, ctrl, ui)
                self.assertFalse(ui.diff_mode)
                ui.diff_mode = True
                _dispatch_suggest_keydown(SDLK_d, 0, 0, ctrl, ui)
                self.assertFalse(ui.diff_mode)

                # Regression: `SDLK_DOWN` / `SDLK_UP` must NOT get trapped in diff scroll on auto-fallback `s03`!
                _dispatch_suggest_keydown(SDLK_DOWN, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_index, 3)
                ui.render_frame()
                _dispatch_suggest_keydown(SDLK_UP, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_index, 2)
                ui.render_frame()
                _dispatch_suggest_keydown(SDLK_UP, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_index, 1)

                import dataclasses
                from monochord.player import StemTrace

                zero_ev_stem = StemTrace(name="helper_only", fn_name="helper_only", fn_start=1, fn_end=4, events=())
                snap_zero_ev = dataclasses.replace(snap_s03, diff_stems=(zero_ev_stem,))
                self.assertFalse(ui.has_audible_diff_stems(snap_zero_ev))
                self.assertTrue(ui.is_effective_diff_mode(snap_zero_ev))

                # `]` pages diff_stems when len(diff_stems) > MAX_VISIBLE_DIFF_STEMS (`s04_five_stems`)
                ctrl.select_suggestion(3)
                ui.render_frame()
                self.assertEqual(
                    [p["stem_name"] for p in ui.stem_panel_hit],
                    ["drums", "bass", "pad", "lead"],
                )
                self.assertEqual(len(ui.diff_stem_pill_rects), 1)
                _dispatch_suggest_keydown(SDLK_RIGHTBRACKET, 0, 0, ctrl, ui)
                ui.render_frame()
                self.assertEqual(
                    [p["stem_name"] for p in ui.stem_panel_hit],
                    ["bass", "pad", "lead", "arp"],
                )
            finally:
                ui.close()

    def test_empty_suggestions_state_and_full_keyboard_dispatch(self) -> None:
        from monochord.player_gui import (
            KMOD_CTRL,
            SDLK_ESCAPE,
            SDLK_LEFT,
            SDLK_RETURN,
            SDLK_RIGHT,
            SDLK_SPACE,
            SDLK_TAB,
            SDLK_a,
            SDLK_b,
            SDLK_c,
            SDLK_j,
            SDLK_k,
            SDLK_q,
            SDLK_r,
            SDLK_u,
            SDLK_x,
            SDLK_y,
            SuggestCairoRenderer,
            _dispatch_suggest_keydown,
        )

        # 1. Empty `_suggestions/` directory renders calm empty state & Space plays baseline
        empty_proj = self._clone_project("empty_proj")
        shutil.rmtree(os.path.join(empty_proj, "_suggestions"))
        with SuggestController(empty_proj) as ctrl_empty:
            ui_e = SuggestCairoRenderer(ctrl_empty, logical_w=1280, logical_h=720)
            try:
                snap_e = ui_e.render_frame()
                self.assertEqual(snap_e.suggestions, ())
                self.assertIsNone(snap_e.selected)
                self.assertEqual(ui_e.stem_panel_hit, [])
                self.assertEqual(ui_e.region_pill_rects, [])
                self.assertEqual(ui_e.suggestion_row_rects, [])

                # None of the suggestion hotkeys crash when 0 suggestions exist
                for ksym in (SDLK_j, SDLK_k, SDLK_RETURN, SDLK_TAB, SDLK_y, SDLK_x, SDLK_u, SDLK_c, SDLK_SPACE):
                    self.assertTrue(_dispatch_suggest_keydown(ksym, 0, 0, ctrl_empty, ui_e))
                self.assertTrue(ctrl_empty.playing)
            finally:
                ui_e.close()

        # 2. Full keyboard workflow on populated project
        proj = self._clone_project("keys_proj")
        copied_refs: list[str] = []
        with SuggestController(proj, initial_seconds=0.0) as ctrl:
            ui = SuggestCairoRenderer(ctrl, logical_w=1280, logical_h=720)
            try:
                ui.render_frame()
                self.assertEqual(ctrl.selected_index, 0)

                # j / k browse without starting or interrupting transport
                _dispatch_suggest_keydown(SDLK_j, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_index, 1)
                self.assertFalse(ctrl.playing)
                _dispatch_suggest_keydown(SDLK_k, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_index, 0)

                # Enter auditions selected (s01 start_s=1.0 -> pre-roll max(0, 1.0-3.0) = 0.0, playing=True)
                _dispatch_suggest_keydown(SDLK_RETURN, 0, 0, ctrl, ui)
                self.assertTrue(ctrl.playing)
                self.assertEqual(ctrl.source_mode, "suggestion")
                self.assertAlmostEqual(ctrl.position_seconds, 0.0, places=2)

                # c jumps straight to change mark (start_s=1.0)
                _dispatch_suggest_keydown(SDLK_c, 0, 0, ctrl, ui)
                self.assertAlmostEqual(ctrl.position_seconds, 1.0, places=2)
                self.assertTrue(ctrl.playing)

                # Ctrl+C copies agent_ref
                _dispatch_suggest_keydown(
                    SDLK_c,
                    KMOD_CTRL,
                    0,
                    ctrl,
                    ui,
                    copy_ref=lambda: copied_refs.append(ctrl.snapshot().agent_ref),
                )
                self.assertEqual(len(copied_refs), 1)
                self.assertIn("s01_lead_focus", copied_refs[0])

                # Tab / b / a source flips
                _dispatch_suggest_keydown(SDLK_TAB, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.source_mode, "original")
                _dispatch_suggest_keydown(SDLK_a, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.source_mode, "suggestion")
                _dispatch_suggest_keydown(SDLK_b, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.source_mode, "original")

                # Right / Left ±5s seek
                _dispatch_suggest_keydown(SDLK_RIGHT, 0, 0, ctrl, ui)
                self.assertAlmostEqual(ctrl.position_seconds, 6.0, places=2)
                _dispatch_suggest_keydown(SDLK_LEFT, 0, 0, ctrl, ui)
                self.assertAlmostEqual(ctrl.position_seconds, 1.0, places=2)

                # y / x / u persist to decisions.json immediately
                _dispatch_suggest_keydown(SDLK_y, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_suggestion.status, "accepted")
                _dispatch_suggest_keydown(SDLK_x, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_suggestion.status, "rejected")
                dec = load_decisions(os.path.join(proj, "_suggestions"))
                self.assertEqual(dec["s01_lead_focus"]["status"], "rejected")
                _dispatch_suggest_keydown(SDLK_u, 0, 0, ctrl, ui)
                self.assertEqual(ctrl.selected_suggestion.status, "pending")

                # r reloads suggestions and clears both stem surfaces AND controller trace caches
                ctrl.seek(2.5)
                ctrl.set_source_mode("suggestion")
                ui.render_frame()
                self.assertGreater(len(ui._stem_surfaces), 0)
                self.assertIsNotNone(ctrl._orig_trace)
                self.assertGreater(len(ctrl._sug_traces), 0)
                _dispatch_suggest_keydown(SDLK_r, 0, 0, ctrl, ui)
                self.assertEqual(len(ui._stem_surfaces), 0)
                self.assertIsNone(ctrl._orig_trace)
                self.assertEqual(ctrl._sug_traces, {})

                # Escape (when not in diff_mode) and q return False to quit
                self.assertFalse(_dispatch_suggest_keydown(SDLK_ESCAPE, 0, 0, ctrl, ui))
                self.assertFalse(_dispatch_suggest_keydown(SDLK_q, 0, 0, ctrl, ui))
            finally:
                ui.close()

    @unittest.skipUnless(_has_sdl2(), "SDL2 shared library not installed")
    def test_sdl_audio_flush_epoch_sync_and_headless_window_loop(self) -> None:
        from monochord.player_gui import SDLSuggestAudio, _get_sdl, run_suggest_gui

        prev_vd = os.environ.get("SDL_VIDEODRIVER")
        prev_ad = os.environ.get("SDL_AUDIODRIVER")
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
        threads_before = {t.ident for t in threading.enumerate()}
        try:
            # 1. Verify SDLSuggestAudio clears queued audio immediately on mid-window Tab flip
            sdl_wrap = _get_sdl()
            with SuggestController(self.template_proj, initial_seconds=3.5) as ctrl:
                audio = SDLSuggestAudio(sdl_wrap, ctrl)
                try:
                    ctrl.set_playing(True)
                    audio.sync()
                    q_before = audio.queued_seconds()
                    if audio._dev_id != 0:
                        self.assertGreater(q_before, 0.02)

                    prev_flushes = audio.flush_count
                    with mock.patch.object(
                        sdl_wrap.sdl,
                        "SDL_ClearQueuedAudio",
                        wraps=sdl_wrap.sdl.SDL_ClearQueuedAudio,
                    ) as spy_clear:
                        ctrl.flip_source(queued_seconds=q_before)
                        audio.sync()
                        self.assertEqual(audio.flush_count, prev_flushes + 1)
                        if audio._dev_id != 0:
                            spy_clear.assert_called_once_with(audio._dev_id)
                finally:
                    audio.close()

            # 2. Verify headless SDL2 window + renderer + audio loop via run_suggest_gui & run_suggest_app
            rc = run_suggest_gui(
                target=resolve_suggest_target(self.template_proj),
                start_seconds=2.5,
                fullscreen=False,
                max_frames=3,
                auto_play=True,
            )
            self.assertEqual(rc, 0)

            with mock.patch(
                "monochord.player_gui.run_suggest_gui",
                wraps=lambda **kw: run_suggest_gui(**kw, max_frames=2),
            ) as spy_gui:
                rc_app = run_suggest_app(self.template_proj, start_seconds=1.0, fullscreen=False)
                self.assertEqual(rc_app, 0)
                spy_gui.assert_called_once()
        finally:
            if prev_vd is None:
                os.environ.pop("SDL_VIDEODRIVER", None)
            else:
                os.environ["SDL_VIDEODRIVER"] = prev_vd
            if prev_ad is None:
                os.environ.pop("SDL_AUDIODRIVER", None)
            else:
                os.environ["SDL_AUDIODRIVER"] = prev_ad

        threads_after = {t.ident for t in threading.enumerate()}
        self.assertEqual(threads_after - threads_before, set())


if __name__ == "__main__":
    unittest.main()
