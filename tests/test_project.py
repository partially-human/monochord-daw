"""Unit tests for Project folder management, manifest inspection, and CLI."""

import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from monochord.project import Project, init_project
from monochord.core.midi import MidiNote, write_midi
from monochord.core.samples import (
    set_active_project_path,
    get_active_project_path,
    resolve_sample_path,
)
from monochord.dsl.api import (
    sample,
    play_midi,
    run_track,
    get_session,
    Session,
    set_session,
)
from monochord.cli import main as cli_main


def _create_pcm_wav(
    path: str,
    duration_sec: float = 0.2,
    sample_rate: int = 44100,
    channels: int = 1,
    peak_int: int = 16000,
):
    import numpy as np

    num_samples = int(duration_sec * sample_rate)
    ramp = (peak_int * (np.arange(num_samples, dtype=np.float64) / max(1, num_samples))).astype("<i2")
    if channels > 1:
        ramp = np.repeat(ramp, channels)
    data = ramp.tobytes()

    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        16,
        b"data",
        len(data),
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + data)


class TestProjectDiscovery(unittest.TestCase):
    """Tests project asset discovery and resolution."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.proj_dir = os.path.join(self.temp_dir, "my_project")
        os.makedirs(os.path.join(self.proj_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(self.proj_dir, "audio"), exist_ok=True)
        os.makedirs(os.path.join(self.proj_dir, "stems"), exist_ok=True)
        os.makedirs(os.path.join(self.proj_dir, "midi"), exist_ok=True)

        _create_pcm_wav(os.path.join(self.proj_dir, "samples", "kick_01.wav"))
        _create_pcm_wav(os.path.join(self.proj_dir, "audio", "ambience.wav"))
        _create_pcm_wav(os.path.join(self.proj_dir, "stems", "synth_lead.wav"))

        notes = [MidiNote(note=60, start_beat=0.0, duration_beats=1.0, start_time=0.0, duration=0.5)]
        write_midi(notes, os.path.join(self.proj_dir, "midi", "hook.mid"))

        with open(os.path.join(self.proj_dir, "song.py"), "w") as f:
            f.write("from monochord import *\nplay(60)\n")

    def tearDown(self):
        set_active_project_path(None)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_invalid_project_dir(self):
        with self.assertRaises(FileNotFoundError):
            Project(os.path.join(self.temp_dir, "non_existent"))

    def test_asset_listing(self):
        proj = Project(self.proj_dir)
        audio_files = proj.list_audio_files()
        self.assertEqual(len(audio_files), 2)
        self.assertTrue(any(f.endswith("kick_01.wav") for f in audio_files))
        self.assertTrue(any(f.endswith("ambience.wav") for f in audio_files))
        self.assertFalse(any(f.endswith("synth_lead.wav") for f in audio_files))

        midi_files = proj.list_midi_files()
        self.assertEqual(len(midi_files), 1)
        self.assertTrue(midi_files[0].endswith("hook.mid"))

        scripts = proj.list_scripts()
        self.assertEqual(len(scripts), 1)
        self.assertTrue(scripts[0].endswith("song.py"))

    def test_sample_resolution(self):
        proj = Project(self.proj_dir)
        # Direct relative name without extension
        self.assertIsNotNone(proj.resolve_sample("kick_01"))
        self.assertTrue(proj.resolve_sample("kick_01").endswith("kick_01.wav"))

        # Folder relative
        self.assertIsNotNone(proj.resolve_sample("audio/ambience.wav"))
        self.assertIsNotNone(proj.resolve_sample("stems/synth_lead"))

        # Bare name does not resolve rendered outputs in stems/
        self.assertIsNone(proj.resolve_sample("synth_lead"))

        # Non-existent
        self.assertIsNone(proj.resolve_sample("nonexistent_sound"))

    def test_midi_resolution(self):
        proj = Project(self.proj_dir)
        self.assertIsNotNone(proj.resolve_midi("hook"))
        self.assertTrue(proj.resolve_midi("hook").endswith("hook.mid"))
        self.assertIsNotNone(proj.resolve_midi("hook.mid"))
        self.assertIsNone(proj.resolve_midi("missing_riff"))

    def test_inspect_and_markdown(self):
        proj = Project(self.proj_dir)
        manifest = proj.inspect(analyze_audio=True)

        self.assertEqual(manifest["name"], "my_project")
        self.assertEqual(manifest["counts"]["audio"], 2)
        self.assertEqual(manifest["counts"]["midi"], 1)
        self.assertEqual(manifest["counts"]["scripts"], 1)

        # Audio entries
        audio_entry = next(a for a in manifest["audio"] if a["name"] == "kick_01.wav")
        self.assertEqual(audio_entry["channels"], 1)
        self.assertEqual(audio_entry["sample_rate"], 44100)
        self.assertGreater(audio_entry["peak"], 0.0)

        # MIDI entries
        midi_entry = manifest["midi"][0]
        self.assertEqual(midi_entry["name"], "hook.mid")
        self.assertEqual(midi_entry["notes_count"], 1)
        self.assertEqual(midi_entry["note_range"], [60, 60])

        # Markdown output
        md = proj.to_markdown(manifest)
        self.assertIn("# Project: my_project", md)
        self.assertIn("## Audio Assets", md)
        self.assertIn("kick_01.wav", md)
        self.assertIn("## MIDI Files", md)
        self.assertIn("hook.mid", md)

    def test_inspect_groups_sample_instrument_folders_and_markdown(self):
        # Create a multi-sample instrument folder with velocity subfolders (pp, ff), gaps, and varying durations
        violin_dir = os.path.join(self.proj_dir, "samples", "violin")
        _create_pcm_wav(os.path.join(violin_dir, "pp", "C4.wav"), duration_sec=0.8)
        _create_pcm_wav(os.path.join(violin_dir, "pp", "G4.wav"), duration_sec=0.35)
        _create_pcm_wav(os.path.join(violin_dir, "ff", "C4.wav"), duration_sec=0.9)
        _create_pcm_wav(os.path.join(violin_dir, "ff", "C5.wav"), duration_sec=0.6)

        proj = Project(self.proj_dir)
        manifest = proj.inspect(analyze_audio=True)

        # Unpitched one-shots remain in manifest["audio"], while violin samples are grouped into manifest["instruments"]
        self.assertEqual(manifest["counts"]["instruments"], 1)
        self.assertEqual(manifest["counts"]["audio"], 2)
        audio_names = [a["name"] for a in manifest["audio"]]
        self.assertIn("kick_01.wav", audio_names)
        self.assertIn("ambience.wav", audio_names)
        self.assertNotIn("C4.wav", audio_names)

        inst = manifest["instruments"][0]
        self.assertEqual(inst["name"], "violin")
        self.assertEqual(inst["rel_path"], "samples/violin")
        self.assertEqual(inst["sample_count"], 4)
        self.assertEqual(inst["pitch_count"], 3)
        self.assertEqual(inst["root_notes"], [60, 67, 72])
        self.assertEqual(inst["note_range"], [60, 72])
        self.assertEqual(inst["note_range_names"], ["C4 (60)", "C5 (72)"])
        self.assertEqual(inst["max_gap_semitones"], 7)
        self.assertEqual(
            inst["gaps"],
            [
                {"from_midi": 60, "to_midi": 67, "from": "C4", "to": "G4", "semitones": 7},
                {"from_midi": 67, "to_midi": 72, "from": "G4", "to": "C5", "semitones": 5},
            ],
        )
        self.assertEqual(inst["velocity_layers"], ["pp", "ff"])
        self.assertAlmostEqual(inst["shortest_sample_sec"], 0.35, places=2)
        self.assertEqual(inst["shortest_sample"], "pp/G4.wav")
        self.assertAlmostEqual(inst["longest_sample_sec"], 0.9, places=2)

        md = proj.to_markdown(manifest)
        self.assertIn("- Sample instruments: **1**", md)
        self.assertIn("## Sample Instruments", md)
        self.assertIn("`samples/violin`", md)
        self.assertIn("C4 (60) - C5 (72)", md)
        self.assertIn("C4-G4 (7st), G4-C5 (5st)", md)
        self.assertIn("pp, ff", md)
        self.assertIn("0.35s (`pp/G4.wav`)", md)

    def test_inspect_reports_region_and_layer_active_rms_and_flags_wide_spread(self):
        # 1. Multi-layer instrument with > 25 dB pooled spread across layers (pp vs ff)
        #    but <= 12 dB within each layer -> wide_rms_spread is False (no false normalize=True warning)
        layered_dir = os.path.join(self.proj_dir, "samples", "layered_piano")
        _create_pcm_wav(os.path.join(layered_dir, "pp", "C4.wav"), duration_sec=0.3, peak_int=500)
        _create_pcm_wav(os.path.join(layered_dir, "pp", "G4.wav"), duration_sec=0.3, peak_int=600)
        _create_pcm_wav(os.path.join(layered_dir, "ff", "C4.wav"), duration_sec=0.3, peak_int=18000)
        _create_pcm_wav(os.path.join(layered_dir, "ff", "G4.wav"), duration_sec=0.3, peak_int=20000)

        # 2. Single-layer instrument with > 12 dB spread across notes -> flags wide_rms_spread and normalize=True
        wide_dir = os.path.join(self.proj_dir, "samples", "wide_piano")
        _create_pcm_wav(os.path.join(wide_dir, "C4.wav"), duration_sec=0.3, peak_int=500)
        _create_pcm_wav(os.path.join(wide_dir, "G4.wav"), duration_sec=0.3, peak_int=18000)

        # 3. Single-layer instrument with <= 12 dB spread
        even_dir = os.path.join(self.proj_dir, "samples", "even_bells")
        _create_pcm_wav(os.path.join(even_dir, "C4.wav"), duration_sec=0.3, peak_int=12000)
        _create_pcm_wav(os.path.join(even_dir, "G4.wav"), duration_sec=0.3, peak_int=16000)

        proj = Project(self.proj_dir)
        manifest = proj.inspect(analyze_audio=True)
        by_name = {i["name"]: i for i in manifest["instruments"]}
        self.assertIn("layered_piano", by_name)
        self.assertIn("wide_piano", by_name)
        self.assertIn("even_bells", by_name)

        layered = by_name["layered_piano"]
        self.assertEqual(len(layered["regions"]), 4)
        for reg in layered["regions"]:
            self.assertIn("file", reg)
            self.assertIn("note", reg)
            self.assertIn("midi", reg)
            self.assertIn("layer", reg)
            self.assertIn("active_rms_db", reg)
        self.assertIn("pp", layered["layer_rms_db"])
        self.assertIn("ff", layered["layer_rms_db"])
        self.assertGreater(
            layered["layer_rms_db"]["ff"]["mean_db"] - layered["layer_rms_db"]["pp"]["mean_db"],
            25.0,
        )
        self.assertGreater(layered["rms_spread_db"], 25.0)
        self.assertFalse(layered["wide_rms_spread"])
        self.assertEqual(layered["warnings"], [])

        wide = by_name["wide_piano"]
        self.assertGreater(wide["rms_spread_db"], 25.0)
        self.assertTrue(wide["wide_rms_spread"])
        self.assertEqual(len(wide["warnings"]), 1)
        self.assertIn("normalize=True", wide["warnings"][0])

        even = by_name["even_bells"]
        self.assertLessEqual(even["rms_spread_db"], 12.0)
        self.assertFalse(even["wide_rms_spread"])
        self.assertEqual(even["warnings"], [])

        md = proj.to_markdown(manifest)
        self.assertIn("Warning (`samples/wide_piano`)", md)
        self.assertIn("normalize=True", md)
        self.assertIn("`samples/layered_piano` layer active RMS", md)
        self.assertIn("`samples/layered_piano` region active RMS", md)
        self.assertNotIn("Warning (`samples/layered_piano`)", md)
        self.assertNotIn("Warning (`samples/even_bells`)", md)

    def test_project_init(self):
        new_proj_dir = os.path.join(self.temp_dir, "brand_new_project")
        proj = Project.init(new_proj_dir)
        self.assertTrue(os.path.isdir(new_proj_dir))
        for sub in ("samples", "audio", "midi", "stems", "render"):
            self.assertTrue(os.path.isdir(os.path.join(new_proj_dir, sub)))
        self.assertTrue(os.path.isfile(os.path.join(new_proj_dir, "song.py")))

    def test_init_writes_agent_docs(self):
        d = os.path.join(self.temp_dir, "agent_project")
        Project.init(d)
        with open(os.path.join(d, "AGENTS.md"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("monochord inspect --json", text)
        self.assertIn("monochord check", text)
        self.assertIn("## Template", text)
        with open(os.path.join(d, "CLAUDE.md"), encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "@AGENTS.md")

    def test_init_keeps_existing_agent_docs(self):
        d = os.path.join(self.temp_dir, "existing_docs")
        os.makedirs(d)
        with open(os.path.join(d, "AGENTS.md"), "w", encoding="utf-8") as f:
            f.write("mine")
        Project.init(d)
        with open(os.path.join(d, "AGENTS.md"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "mine")

    def test_init_without_agent_docs(self):
        d = os.path.join(self.temp_dir, "no_docs")
        Project.init(d, agent_docs=False)
        self.assertFalse(os.path.exists(os.path.join(d, "AGENTS.md")))
        self.assertFalse(os.path.exists(os.path.join(d, "CLAUDE.md")))
        d2 = os.path.join(self.temp_dir, "no_docs_cli")
        self.assertEqual(cli_main(["init", d2, "--no-agent-docs"]), 0)
        self.assertFalse(os.path.exists(os.path.join(d2, "AGENTS.md")))

    def test_cli_init(self):
        cli_target = os.path.join(self.temp_dir, "cli_project")
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            ret = cli_main(["init", cli_target])
        finally:
            sys.stdout = old_stdout
        self.assertEqual(ret, 0)
        self.assertTrue(os.path.isdir(cli_target))
        self.assertTrue(os.path.isdir(os.path.join(cli_target, "samples")))
        self.assertTrue(os.path.isfile(os.path.join(cli_target, "song.py")))

    def test_cli_init_multiple_dirs_and_default_cwd(self):
        mov_dirs = [os.path.join(self.temp_dir, f"mov_{i}") for i in (1, 2, 3)]
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            ret = cli_main(["init", *mov_dirs])
        finally:
            sys.stdout = old_stdout
        self.assertEqual(ret, 0)
        out = buf.getvalue()
        for d in mov_dirs:
            self.assertIn(d, out)
            for sub in ("samples", "audio", "midi", "stems", "render"):
                self.assertTrue(os.path.isdir(os.path.join(d, sub)))
            self.assertTrue(os.path.isfile(os.path.join(d, "song.py")))
            self.assertTrue(os.path.isfile(os.path.join(d, "AGENTS.md")))
            self.assertTrue(os.path.isfile(os.path.join(d, "CLAUDE.md")))

        # Default "." with 0 positional arguments
        cwd_target = os.path.join(self.temp_dir, "cwd_init")
        os.makedirs(cwd_target, exist_ok=True)
        prev_cwd = os.getcwd()
        buf_cwd = io.StringIO()
        try:
            os.chdir(cwd_target)
            sys.stdout = buf_cwd
            ret_cwd = cli_main(["init"])
        finally:
            sys.stdout = old_stdout
            os.chdir(prev_cwd)
        self.assertEqual(ret_cwd, 0)
        self.assertTrue(os.path.isdir(os.path.join(cwd_target, "samples")))
        self.assertTrue(os.path.isfile(os.path.join(cwd_target, "song.py")))
        self.assertTrue(os.path.isfile(os.path.join(cwd_target, "AGENTS.md")))

    def test_inspect_skips_outputs_vcs_venv_and_nested_projects(self):
        suite_dir = os.path.join(self.temp_dir, "suite")
        os.makedirs(os.path.join(suite_dir, "samples", "kits"), exist_ok=True)
        os.makedirs(os.path.join(suite_dir, "midi"), exist_ok=True)
        os.makedirs(os.path.join(suite_dir, "render"), exist_ok=True)
        os.makedirs(os.path.join(suite_dir, "stems"), exist_ok=True)
        os.makedirs(os.path.join(suite_dir, ".git", "objects"), exist_ok=True)
        os.makedirs(os.path.join(suite_dir, ".venv", "lib"), exist_ok=True)

        _create_pcm_wav(os.path.join(suite_dir, "samples", "root_bell.wav"))
        _create_pcm_wav(os.path.join(suite_dir, "samples", "kits", "kit_snare.wav"))
        _create_pcm_wav(os.path.join(suite_dir, "render", "song.wav"))
        _create_pcm_wav(os.path.join(suite_dir, "stems", "lead.wav"))
        _create_pcm_wav(os.path.join(suite_dir, ".git", "objects", "git_audio.wav"))
        _create_pcm_wav(os.path.join(suite_dir, ".venv", "lib", "venv_audio.wav"))

        notes = [MidiNote(note=60, start_beat=0.0, duration_beats=1.0, start_time=0.0, duration=0.5)]
        write_midi(notes, os.path.join(suite_dir, "midi", "root_theme.mid"))
        write_midi(notes, os.path.join(suite_dir, "render", "song.mid"))

        with open(os.path.join(suite_dir, "song.py"), "w") as f:
            f.write("from monochord import *\n")

        # Nested movement 1 marked by song.py
        m1_dir = os.path.join(suite_dir, "movement_1")
        os.makedirs(os.path.join(m1_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(m1_dir, "midi"), exist_ok=True)
        os.makedirs(os.path.join(m1_dir, "render"), exist_ok=True)
        os.makedirs(os.path.join(m1_dir, "stems"), exist_ok=True)
        with open(os.path.join(m1_dir, "song.py"), "w") as f:
            f.write("from monochord import *\n")
        _create_pcm_wav(os.path.join(m1_dir, "samples", "m1_sample.wav"))
        _create_pcm_wav(os.path.join(m1_dir, "render", "song.wav"))
        _create_pcm_wav(os.path.join(m1_dir, "stems", "m1_stem.wav"))
        write_midi(notes, os.path.join(m1_dir, "midi", "m1_motif.mid"))

        # Nested movement 2 marked by AGENTS.md only
        m2_dir = os.path.join(suite_dir, "movement_2")
        os.makedirs(os.path.join(m2_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(m2_dir, "render"), exist_ok=True)
        os.makedirs(os.path.join(m2_dir, "stems"), exist_ok=True)
        with open(os.path.join(m2_dir, "AGENTS.md"), "w") as f:
            f.write("# Movement 2\n")
        _create_pcm_wav(os.path.join(m2_dir, "samples", "m2_sample.wav"))
        _create_pcm_wav(os.path.join(m2_dir, "render", "m2_out.wav"))
        _create_pcm_wav(os.path.join(m2_dir, "stems", "m2_stem.wav"))

        suite_proj = Project(suite_dir)
        manifest = suite_proj.inspect(analyze_audio=False)
        audio_rels = [a["rel_path"].replace("\\", "/") for a in manifest["audio"]]
        midi_rels = [m["rel_path"].replace("\\", "/") for m in manifest["midi"]]
        self.assertEqual(audio_rels, ["samples/kits/kit_snare.wav", "samples/root_bell.wav"])
        self.assertEqual(midi_rels, ["midi/root_theme.mid"])

        # Inspecting movement_1 directly finds its own samples/midi but skips its render/ and stems/
        m1_proj = Project(m1_dir)
        m1_manifest = m1_proj.inspect(analyze_audio=False)
        m1_audio_rels = [a["rel_path"].replace("\\", "/") for a in m1_manifest["audio"]]
        m1_midi_rels = [m["rel_path"].replace("\\", "/") for m in m1_manifest["midi"]]
        self.assertEqual(m1_audio_rels, ["samples/m1_sample.wav"])
        self.assertEqual(m1_midi_rels, ["midi/m1_motif.mid"])

        # resolve_sample on suite root finds root samples and kit subfolders, but not outputs or nested movements
        self.assertTrue(suite_proj.resolve_sample("root_bell").endswith("root_bell.wav"))
        self.assertTrue(suite_proj.resolve_sample("kit_snare").endswith("kit_snare.wav"))
        self.assertIsNone(suite_proj.resolve_sample("song"))
        self.assertIsNone(suite_proj.resolve_sample("song.wav"))
        self.assertIsNone(suite_proj.resolve_sample("lead"))
        self.assertIsNone(suite_proj.resolve_sample("git_audio"))
        self.assertIsNone(suite_proj.resolve_sample("venv_audio"))
        self.assertIsNone(suite_proj.resolve_sample("m1_sample"))
        self.assertIsNone(suite_proj.resolve_sample("m1_stem"))
        self.assertIsNone(suite_proj.resolve_sample("m2_sample"))
        self.assertIsNone(suite_proj.resolve_sample("m2_out"))
        self.assertIsNone(suite_proj.resolve_sample("m2_stem"))


class TestProjectDSL(unittest.TestCase):
    """Tests Project context managers and DSL integration."""

    def setUp(self):
        self.session = Session()
        self.prev = set_session(self.session)
        self.temp_dir = tempfile.mkdtemp()
        self.proj_dir = os.path.join(self.temp_dir, "cool_song")
        os.makedirs(os.path.join(self.proj_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(self.proj_dir, "midi"), exist_ok=True)

        _create_pcm_wav(os.path.join(self.proj_dir, "samples", "snare_hit.wav"))
        notes = [MidiNote(note=65, start_beat=0.0, duration_beats=1.0, start_time=0.0, duration=0.5)]
        write_midi(notes, os.path.join(self.proj_dir, "midi", "bass.mid"))

    def tearDown(self):
        set_session(self.prev)
        set_active_project_path(None)
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_use_project_and_context_manager(self):
        self.assertIsNone(get_active_project_path())

        with Project(self.proj_dir) as p:
            self.assertEqual(get_active_project_path(), self.proj_dir)
            resolved = resolve_sample_path("snare_hit")
            self.assertTrue(resolved.endswith("snare_hit.wav"))

            # Test DSL sample() within project context
            sample("snare_hit", amp=0.8)
            self.assertEqual(len(self.session.backend.sample_events), 1)

            # Test DSL play_midi() within project context
            notes = play_midi("bass", synth="saw", advance=False)
            self.assertEqual(len(notes), 1)
            self.assertEqual(notes[0].note, 65)
            self.assertEqual(len(self.session.backend.events), 1)

        # Context exited
        self.assertIsNone(get_active_project_path())

    def test_project_activate_explicit(self):
        p = Project(self.proj_dir)
        p.activate()
        self.assertEqual(get_active_project_path(), self.proj_dir)
        p.deactivate()
        self.assertIsNone(get_active_project_path())


class TestProjectCLI(unittest.TestCase):
    """Tests CLI subcommands: monochord inspect and monochord run --json."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.proj_dir = os.path.join(self.temp_dir, "cli_proj")
        os.makedirs(os.path.join(self.proj_dir, "samples"), exist_ok=True)
        _create_pcm_wav(os.path.join(self.proj_dir, "samples", "hat.wav"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cli_inspect_markdown(self):
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            ret = cli_main(["inspect", self.proj_dir])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        output = stdout_buf.getvalue()
        self.assertIn("# Project: cli_proj", output)
        self.assertIn("hat.wav", output)

    def test_cli_inspect_json(self):
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            ret = cli_main(["inspect", self.proj_dir, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data = json.loads(stdout_buf.getvalue())
        self.assertEqual(data["name"], "cli_proj")
        self.assertEqual(data["counts"]["audio"], 1)

    def test_cli_inspect_missing_dir(self):
        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            ret = cli_main(["inspect", os.path.join(self.temp_dir, "nonexistent")])
            self.assertEqual(ret, 2)
        finally:
            sys.stderr = old_stderr

    def test_cli_run_json_success(self):
        script_path = os.path.join(self.temp_dir, "ok.py")
        with open(script_path, "w") as f:
            f.write("x = 42\n")

        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            ret = cli_main(["run", script_path, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data = json.loads(stdout_buf.getvalue())
        self.assertTrue(data["ok"])
        self.assertEqual(data["script"], script_path)

    def test_cli_run_json_error(self):
        script_path = os.path.join(self.temp_dir, "err.py")
        with open(script_path, "w") as f:
            f.write("raise ValueError('something exploded')\n")

        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            ret = cli_main(["run", script_path, "--json"])
            self.assertEqual(ret, 1)
        finally:
            sys.stderr = old_stderr

        data = json.loads(stderr_buf.getvalue())
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"]["type"], "ValueError")
        self.assertIn("something exploded", data["error"]["message"])

    def test_cli_run_json_missing_file(self):
        missing_path = os.path.join(self.temp_dir, "does_not_exist.py")
        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            ret = cli_main(["run", missing_path, "--json"])
            self.assertEqual(ret, 2)
        finally:
            sys.stderr = old_stderr

        data = json.loads(stderr_buf.getvalue())
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"]["type"], "FileNotFoundError")


    def test_cli_run_json_captures_stdout(self):
        script_path = os.path.join(self.temp_dir, "print.py")
        with open(script_path, "w") as f:
            f.write("print('hello from script')\n")

        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            ret = cli_main(["run", script_path, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data = json.loads(stdout_buf.getvalue())
        self.assertTrue(data["ok"])
        self.assertIn("hello from script", data.get("stdout", ""))

    def test_cli_run_json_system_exit_zero(self):
        script_path = os.path.join(self.temp_dir, "exit0.py")
        with open(script_path, "w") as f:
            f.write("import sys; print('exiting cleanly'); sys.exit(0)\n")

        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            ret = cli_main(["run", script_path, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data = json.loads(stdout_buf.getvalue())
        self.assertTrue(data["ok"])
        self.assertIn("exiting cleanly", data.get("stdout", ""))

    def test_cli_run_json_system_exit_nonzero(self):
        script_path = os.path.join(self.temp_dir, "exit3.py")
        with open(script_path, "w") as f:
            f.write("import sys; print('failing'); sys.exit(3)\n")

        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            ret = cli_main(["run", script_path, "--json"])
            self.assertEqual(ret, 3)
        finally:
            sys.stderr = old_stderr

        data = json.loads(stderr_buf.getvalue())
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"]["type"], "SystemExit")
        self.assertIn("failing", data.get("stdout", ""))

    def test_cli_inspect_sample_dir_surfaces_loop_length_and_envelope_steadiness(self):
        import wave
        import numpy as np

        sr = 44100
        inst_dir = os.path.join(self.temp_dir, "samples", "flute")
        os.makedirs(inst_dir, exist_ok=True)

        # C4.wav: 1.0s steady sine wave -> loop_duration_s >= 0.5s, loop_drop_db <= 6.0 dB, loop_steady = True
        n_steady = int(1.0 * sr)
        t_steady = np.arange(n_steady, dtype=np.float64) / sr
        sig_steady = np.clip(np.round(0.5 * np.sin(2.0 * np.pi * 261.63 * t_steady) * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(os.path.join(inst_dir, "C4.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(sig_steady.tobytes())

        # G4.wav: 0.30s short tone -> loop_duration_s < 0.5s, loop_steady = False
        n_short = int(0.30 * sr)
        t_short = np.arange(n_short, dtype=np.float64) / sr
        sig_short = np.clip(np.round(0.5 * np.sin(2.0 * np.pi * 392.0 * t_short) * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(os.path.join(inst_dir, "G4.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(sig_short.tobytes())

        # C5.wav: 1.0s steeply decaying tone (-30 dB over 1.0s) -> loop_drop_db > 6.0 dB, loop_steady = False
        env_dec = 0.8 * (10.0 ** (-30.0 * t_steady / 20.0))
        sig_dec = np.clip(np.round(env_dec * np.sin(2.0 * np.pi * 523.25 * t_steady) * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(os.path.join(inst_dir, "C5.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(sig_dec.tobytes())

        # 1. Inspect <sample_dir> directly via CLI `--json`
        stdout_json = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_json
            ret = cli_main(["inspect", inst_dir, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data_direct = json.loads(stdout_json.getvalue())
        self.assertEqual(len(data_direct["instruments"]), 1)
        inst = data_direct["instruments"][0]
        self.assertFalse(inst["all_loops_steady"])
        self.assertLess(inst["shortest_loop_sec"], 0.5)
        self.assertGreaterEqual(inst["longest_loop_sec"], 0.5)
        self.assertGreater(inst["max_loop_drop_db"], 6.0)

        regs_by_note = {r["note"]: r for r in inst["regions"]}
        c4_reg = regs_by_note["C4"]
        self.assertGreaterEqual(c4_reg["loop_duration_s"], 0.5)
        self.assertGreater(c4_reg["loop_end_s"], c4_reg["loop_start_s"])
        self.assertLessEqual(c4_reg["loop_drop_db"], 1.0)
        self.assertLessEqual(c4_reg["loop_excursion_db"], 1.0)
        self.assertTrue(c4_reg["loop_steady"])

        g4_reg = regs_by_note["G4"]
        self.assertLess(g4_reg["loop_duration_s"], 0.5)
        self.assertFalse(g4_reg["loop_steady"])

        c5_reg = regs_by_note["C5"]
        self.assertGreater(c5_reg["loop_drop_db"], 6.0)
        self.assertFalse(c5_reg["loop_steady"])

        # 2. Inspect <sample_dir> directly and project root via CLI Markdown text output
        for target_dir in (inst_dir, self.temp_dir):
            stdout_md = io.StringIO()
            try:
                sys.stdout = stdout_md
                ret = cli_main(["inspect", target_dir])
                self.assertEqual(ret, 0)
            finally:
                sys.stdout = old_stdout
            md = stdout_md.getvalue()
            self.assertIn("region loop", md)
            self.assertIn("`C4.wav` (C4, default):", md)
            self.assertIn("steady)", md)
            self.assertIn("`G4.wav` (G4, default):", md)
            self.assertIn("`C5.wav` (C5, default):", md)
            self.assertIn("unsteady)", md)

    def test_cli_inspect_json_region_sample_rate_and_channels_folder_and_manifest(self):
        # 1. Folder-scanned instrument with mixed mono/stereo & 44100/48000 Hz + release sample
        inst_dir = os.path.join(self.temp_dir, "samples", "mixed_inst")
        os.makedirs(os.path.join(inst_dir, "release"), exist_ok=True)
        _create_pcm_wav(os.path.join(inst_dir, "C4_p.wav"), duration_sec=0.2, sample_rate=44100, channels=1)
        _create_pcm_wav(os.path.join(inst_dir, "C4_f.wav"), duration_sec=0.2, sample_rate=48000, channels=2)
        _create_pcm_wav(os.path.join(inst_dir, "release", "C4.wav"), duration_sec=0.1, sample_rate=48000, channels=2)

        # 2. Standalone .json region-list manifest referencing mixed mono/stereo & sample rates
        raw_dir = os.path.join(self.temp_dir, "audio", "raw_pool")
        os.makedirs(raw_dir, exist_ok=True)
        mono_raw = os.path.join(raw_dir, "tone_lo.wav")
        stereo_raw = os.path.join(raw_dir, "tone_hi.wav")
        _create_pcm_wav(mono_raw, duration_sec=0.2, sample_rate=44100, channels=1)
        _create_pcm_wav(stereo_raw, duration_sec=0.2, sample_rate=48000, channels=2)
        manifest_path = os.path.join(self.temp_dir, "samples", "manifest_inst.json")
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(
                [
                    {"file": "../audio/raw_pool/tone_lo.wav", "root": 60, "velocity": "p"},
                    {"file": "../audio/raw_pool/tone_hi.wav", "root": 67, "velocity": "f"},
                ],
                fh,
            )

        stdout_json = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_json
            ret = cli_main(["inspect", self.temp_dir, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data = json.loads(stdout_json.getvalue())
        by_name = {inst["name"]: inst for inst in data["instruments"]}
        self.assertIn("mixed_inst", by_name)
        self.assertIn("manifest_inst", by_name)

        folder_regs = {r["file"]: r for r in by_name["mixed_inst"]["regions"]}
        self.assertEqual(folder_regs["C4_p.wav"]["sample_rate"], 44100)
        self.assertEqual(folder_regs["C4_p.wav"]["channels"], 1)
        self.assertEqual(folder_regs["C4_f.wav"]["sample_rate"], 48000)
        self.assertEqual(folder_regs["C4_f.wav"]["channels"], 2)

        rel_regs = by_name["mixed_inst"]["release_regions"]
        self.assertEqual(len(rel_regs), 1)
        self.assertEqual(rel_regs[0]["sample_rate"], 48000)
        self.assertEqual(rel_regs[0]["channels"], 2)

        manifest_regs = {r["note"]: r for r in by_name["manifest_inst"]["regions"]}
        self.assertEqual(manifest_regs["C4"]["sample_rate"], 44100)
        self.assertEqual(manifest_regs["C4"]["channels"], 1)
        self.assertEqual(manifest_regs["G4"]["sample_rate"], 48000)
        self.assertEqual(manifest_regs["G4"]["channels"], 2)

        # Also inspect standalone manifest directly via CLI
        stdout_manifest = io.StringIO()
        try:
            sys.stdout = stdout_manifest
            ret = cli_main(["inspect", manifest_path, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout
        m_data = json.loads(stdout_manifest.getvalue())
        m_regs = {r["note"]: r for r in m_data["instruments"][0]["regions"]}
        self.assertEqual(m_regs["C4"]["sample_rate"], 44100)
        self.assertEqual(m_regs["C4"]["channels"], 1)
        self.assertEqual(m_regs["G4"]["sample_rate"], 48000)
        self.assertEqual(m_regs["G4"]["channels"], 2)

    def test_cli_inspect_json_midi_tempo_and_time_signature_changes(self):
        midi_dir = os.path.join(self.temp_dir, "midi")
        os.makedirs(midi_dir, exist_ok=True)

        simple_path = os.path.join(midi_dir, "simple.mid")
        write_midi(
            simple_path,
            [MidiNote(note=60, start_beat=0.0, duration_beats=2.0, velocity=80)],
            bpm=110.0,
            time_signature=(4, 4),
        )

        rubato_path = os.path.join(midi_dir, "rubato.mid")
        write_midi(
            rubato_path,
            [
                MidiNote(note=60, start_beat=0.0, duration_beats=4.0, velocity=80),
                MidiNote(note=64, start_beat=4.0, duration_beats=3.0, velocity=80),
                MidiNote(note=67, start_beat=7.0, duration_beats=2.5, velocity=80),
            ],
            bpm=120.0,
            tempo_changes=[(0.0, 120.0), (4.0, 90.0), (7.0, 140.0)],
            time_signature=(4, 4),
            time_signature_changes=[(0.0, (4, 4)), (4.0, (3, 4)), (7.0, (5, 8))],
        )

        stdout_json = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_json
            ret = cli_main(["inspect", self.temp_dir, "--json"])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout

        data = json.loads(stdout_json.getvalue())
        by_name = {m["name"]: m for m in data["midi"]}
        self.assertIn("simple.mid", by_name)
        self.assertIn("rubato.mid", by_name)

        self.assertEqual(by_name["simple.mid"]["tempo_changes"], [{"beat": 0.0, "bpm": 110.0}])
        self.assertEqual(
            by_name["simple.mid"]["time_signature_changes"],
            [{"beat": 0.0, "time_signature": "4/4"}],
        )

        self.assertEqual(
            by_name["rubato.mid"]["tempo_changes"],
            [
                {"beat": 0.0, "bpm": 120.0},
                {"beat": 4.0, "bpm": 90.0},
                {"beat": 7.0, "bpm": 140.0},
            ],
        )
        self.assertEqual(
            by_name["rubato.mid"]["time_signature_changes"],
            [
                {"beat": 0.0, "time_signature": "4/4"},
                {"beat": 4.0, "time_signature": "3/4"},
                {"beat": 7.0, "time_signature": "5/8"},
            ],
        )

        # Markdown output should surface multi-tempo and multi-meter changes cleanly
        stdout_md = io.StringIO()
        try:
            sys.stdout = stdout_md
            ret = cli_main(["inspect", self.temp_dir])
            self.assertEqual(ret, 0)
        finally:
            sys.stdout = old_stdout
        md = stdout_md.getvalue()
        self.assertIn("`midi/rubato.mid` tempo changes", md)
        self.assertIn("`midi/rubato.mid` time signature changes", md)
        self.assertNotIn("`midi/simple.mid` tempo changes", md)
        self.assertNotIn("`midi/simple.mid` time signature changes", md)


if __name__ == "__main__":
    unittest.main()

