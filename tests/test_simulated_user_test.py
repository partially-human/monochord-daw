"""Unit tests for Priority 7: Automated simulated-user test workflow and harness."""

import copy
import importlib.util
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import monochord
import monochord.core
import monochord.core.midi
import monochord.project
import monochord.theory
from monochord.project import Project, _SKIP_DIRS, _should_skip_dir

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AGENTS_SKILL_DIR = os.path.join(REPO_ROOT, ".agents", "skills", "simulated-user-test")
CLAUDE_SKILL_DIR = os.path.join(REPO_ROOT, ".claude", "skills", "simulated-user-test")
HARNESS_SCRIPT = os.path.join(AGENTS_SKILL_DIR, "scripts", "test_harness.py")


def _load_harness_module():
    spec = importlib.util.spec_from_file_location("monochord_test_harness", HARNESS_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tiny_wav(path: str, duration_sec: float = 0.05, sample_rate: int = 44100) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    num_samples = max(1, int(duration_sec * sample_rate))
    pcm = struct.pack(f"<{num_samples}h", *([4000] * num_samples))
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        len(pcm),
    )
    with open(path, "wb") as f:
        f.write(header + pcm)


def _make_valid_spec() -> dict:
    return {
        "projects": [
            {
                "slug": "p01_haiku_bells",
                "title": "Haiku Bells",
                "type": "single",
                "style": "Japanese temple bell miniature",
                "complexity": "simple",
                "target_duration_minutes": 0.5,
                "prompt": "Make a calm 30-second temple bell miniature with gentle space. Write FEEDBACK.md.",
            },
            {
                "slug": "p02_acid_breakbeat",
                "title": "Acid Breakbeat",
                "type": "single",
                "style": "90s hardware acid breakbeat",
                "complexity": "advanced",
                "target_duration_minutes": 2.5,
                "features": ["fx('eq')", "fx('compressor')", "sidechain", "bus(amp=...)"],
                "prompt": "Compose a 2.5-minute acid breakbeat track using eq, compressor, and sidechain.",
            },
            {
                "slug": "p03_celtic_waltz",
                "title": "Celtic Folk Waltz",
                "type": "single",
                "style": "Celtic acoustic waltz",
                "complexity": "simple",
                "target_duration_minutes": 1.2,
                "prompt": "Write a lively 72-second Celtic acoustic folk waltz in 3/4 time.",
            },
            {
                "slug": "p04_serial_chamber",
                "title": "Twelve-Tone Chamber Etude",
                "type": "single",
                "style": "Webernian 12-tone serialist chamber",
                "complexity": "advanced",
                "target_duration_minutes": 3.5,
                "features": ["ToneRow", "Voice", "fx('body')"],
                "prompt": "Compose a 3.5-minute serialist chamber work using ToneRow and Voice legato.",
            },
            {
                "slug": "p05_chiptune_boss",
                "title": "8-Bit Boss Theme",
                "type": "single",
                "style": "NES 8-bit chiptune action",
                "complexity": "simple",
                "target_duration_minutes": 1.0,
                "prompt": "Create a fast 1-minute retro 8-bit video game boss theme.",
            },
            {
                "slug": "p06_jazz_neosoul",
                "title": "Late Night Neo-Soul",
                "type": "single",
                "style": "Neo-soul Fender Rhodes & swung pocket",
                "complexity": "advanced",
                "target_duration_minutes": 4.0,
                "features": ["groove", "piano", "sample_instrument"],
                "prompt": "Compose a 4-minute neo-soul groove using custom groove humanization and piano synth.",
            },
            {
                "slug": "p07_glacial_drone",
                "title": "Sub-Glacial Drone",
                "type": "single",
                "style": "Deep arctic spectral drone ambient",
                "complexity": "advanced",
                "target_duration_minutes": 11.0,
                "features": ["additive", "breakpoint envelopes", "tempo_map"],
                "prompt": "Compose an 11-minute evolving glacial drone with additive partials and breakpoint envelopes.",
            },
            {
                "slug": "p08_maqam_suite",
                "title": "Maqam Diwan Suite",
                "type": "suite",
                "style": "Microtonal Arabic Maqam Hijaz & Bayati",
                "complexity": "advanced",
                "prompt": "Compose a 2-movement microtonal Maqam suite sharing a palette and stitched into suite.wav.",
                "movements": [
                    {
                        "slug": "mvt1_taqsim",
                        "title": "Taqsim Improvisation",
                        "target_duration_minutes": 2.0,
                        "prompt": "Free-flowing microtonal plucked and reed dialogue.",
                    },
                    {
                        "slug": "mvt2_samai",
                        "title": "Samai in 10/8",
                        "target_duration_minutes": 4.5,
                        "prompt": "Rhythmic 10/8 ensemble movement returning to the opening motif.",
                    },
                ],
            },
            {
                "slug": "p09_cathedral_choral",
                "title": "Vespers Choral Diptych",
                "type": "suite",
                "style": "Renaissance & spectral sacred choral",
                "complexity": "advanced",
                "prompt": "Compose a 2-movement formant choral suite with vowel morphing and hall bus routing.",
                "movements": [
                    {
                        "slug": "mvt1_antiphon",
                        "title": "Antiphon",
                        "target_duration_minutes": 3.0,
                        "prompt": "Slow polyphonic choral antiphon with vowel morphs.",
                    },
                    {
                        "slug": "mvt2_sanctus",
                        "title": "Sanctus",
                        "target_duration_minutes": 7.5,
                        "prompt": "Expansive 7.5-minute choral climax with modal bells.",
                    },
                ],
            },
            {
                "slug": "p10_balkan_brass_suite",
                "title": "Balkan Festival Suite",
                "type": "suite",
                "style": "Balkan odd-meter brass & percussion",
                "complexity": "simple",
                "prompt": "Write a two-part Balkan festival suite: a slow lament followed by a fast 7/8 dance.",
                "movements": [
                    {
                        "slug": "mvt1_doina",
                        "title": "Doina Lament",
                        "target_duration_minutes": 1.5,
                        "prompt": "Expressive rubato opening lament.",
                    },
                    {
                        "slug": "mvt2_rachenitsa",
                        "title": "Rachenitsa 7/8",
                        "target_duration_minutes": 3.0,
                        "prompt": "Energetic 7/8 dance finale.",
                    },
                ],
            },
        ]
    }


class TestSimulatedUserTestConfig(unittest.TestCase):
    """Tests repo configuration, ignore rules, and skill parity for Priority 7."""

    def test_test_automation_in_skip_dirs_and_gitignore(self):
        self.assertIn("test-automation", _SKIP_DIRS)
        with tempfile.TemporaryDirectory() as tmp:
            ta_dir = os.path.join(tmp, "test-automation")
            os.makedirs(os.path.join(ta_dir, "samples"), exist_ok=True)
            _write_tiny_wav(os.path.join(ta_dir, "samples", "ignored.wav"))
            self.assertTrue(_should_skip_dir(tmp, "test-automation"))
            proj = Project(tmp)
            self.assertEqual(proj.list_audio_files(), [])

        gitignore_path = os.path.join(REPO_ROOT, ".gitignore")
        with open(gitignore_path, encoding="utf-8") as f:
            gitignore_text = f.read()
        self.assertIn("test-automation/", gitignore_text)

    def test_root_claude_md_and_agents_md_triggers(self):
        claude_md = os.path.join(REPO_ROOT, "CLAUDE.md")
        self.assertTrue(os.path.isfile(claude_md))
        with open(claude_md, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "@AGENTS.md")

        agents_md = os.path.join(REPO_ROOT, "AGENTS.md")
        with open(agents_md, encoding="utf-8") as f:
            agents_text = f.read()
        self.assertIn("run automated test", agents_text)
        self.assertIn("simulated user test", agents_text)
        self.assertIn(".agents/skills/simulated-user-test/SKILL.md", agents_text)

    def test_skill_files_exist_and_stay_in_sync(self):
        agents_skill = os.path.join(AGENTS_SKILL_DIR, "SKILL.md")
        claude_skill = os.path.join(CLAUDE_SKILL_DIR, "SKILL.md")
        self.assertTrue(os.path.isfile(agents_skill))
        self.assertTrue(os.path.isfile(claude_skill))

        with open(agents_skill, encoding="utf-8") as f1, open(claude_skill, encoding="utf-8") as f2:
            s1, s2 = f1.read(), f2.read()
        self.assertEqual(s1, s2)
        self.assertTrue(s1.startswith("---\nname: simulated-user-test\n"))
        self.assertIn("run automated test", s1)
        self.assertIn("simulated user test", s1)
        self.assertIn("invoke_subagent", s1)
        self.assertIn("FEEDBACK_", s1)

        agents_script = os.path.join(AGENTS_SKILL_DIR, "scripts", "test_harness.py")
        claude_script = os.path.join(CLAUDE_SKILL_DIR, "scripts", "test_harness.py")
        self.assertTrue(os.path.isfile(agents_script))
        self.assertTrue(os.path.isfile(claude_script))
        with open(agents_script, encoding="utf-8") as f1, open(claude_script, encoding="utf-8") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_skill_step2_prompts_unbiased_and_feature_usage_documented(self):
        """Priority 5.2: SKILL.md Step 2 expresses musical/production goals from draws.json rather than a fixed checklist of niche submodule names, and Step 5 documents feature_usage."""
        agents_skill = os.path.join(AGENTS_SKILL_DIR, "SKILL.md")
        with open(agents_skill, encoding="utf-8") as f:
            skill_text = f.read()

        step2_section = skill_text.split("## Step 2", 1)[1].split("## Step 3", 1)[0]
        for biased_symbol in (
            "ToneRow",
            "sidechain",
            "Voice",
            "sample_instrument",
            'fx("body")',
            "register_scale",
        ):
            self.assertNotIn(
                biased_symbol,
                step2_section,
                f"SKILL.md Step 2 should not mandate hardcoded checklist symbol {biased_symbol!r}",
            )

        for goal_phrase in (
            "draws.json",
            "polyrhythms",
            "rubato",
            "multi-bus stem mixing",
            "MIDI",
            "microtonal",
            "organically",
        ):
            self.assertIn(goal_phrase, step2_section)

        step5_section = skill_text.split("## Step 5", 1)[1].split("## Step 6", 1)[0]
        for fu_term in ("feature_usage.json", "feature_usage", "organic", "prompted", "unused_exports"):
            self.assertIn(fu_term, step5_section)


class TestSimulatedUserTestHarness(unittest.TestCase):
    """Tests spec validation, workspace nuking, scaffolding, and verification."""

    @classmethod
    def setUpClass(cls):
        cls.harness = _load_harness_module()

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_root = os.path.join(self.temp_dir, "test-automation")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_validate_projects_spec_accepts_valid_spec(self):
        spec = _make_valid_spec()
        normalized = self.harness.validate_projects_spec(spec)
        self.assertEqual(len(normalized), 10)
        singles = [p for p in normalized if p["type"] == "single"]
        suites = [p for p in normalized if p["type"] == "suite"]
        self.assertEqual(len(singles), 7)
        self.assertEqual(len(suites), 3)
        for s in suites:
            self.assertEqual(len(s["movements"]), 2)

    def test_validate_projects_spec_rejects_invalid_specs(self):
        # 1. Wrong total count
        bad_count = _make_valid_spec()
        bad_count["projects"].pop()
        with self.assertRaisesRegex(ValueError, "Expected exactly 10 projects"):
            self.harness.validate_projects_spec(bad_count)

        # 2. Wrong single vs suite split (8 single, 2 suite)
        bad_split = _make_valid_spec()
        bad_split["projects"][9] = {
            "slug": "p10_extra_single",
            "type": "single",
            "style": "Balkan odd-meter brass",
            "complexity": "simple",
            "target_duration_minutes": 2.0,
            "prompt": "A standalone piece.",
        }
        with self.assertRaisesRegex(ValueError, "Expected 7 'single' projects and 3 'suite' projects"):
            self.harness.validate_projects_spec(bad_split)

        # 3. Suite with wrong movement count
        bad_mvts = _make_valid_spec()
        bad_mvts["projects"][7]["movements"].pop()
        with self.assertRaisesRegex(ValueError, "exactly 2 movements"):
            self.harness.validate_projects_spec(bad_mvts)

        # 4. Out-of-range duration (< 0.5 min or > 11.0 min)
        too_short = _make_valid_spec()
        too_short["projects"][0]["target_duration_minutes"] = 0.25
        with self.assertRaisesRegex(ValueError, "outside allowed range"):
            self.harness.validate_projects_spec(too_short)

        too_long = _make_valid_spec()
        too_long["projects"][6]["target_duration_minutes"] = 12.0
        with self.assertRaisesRegex(ValueError, "outside allowed range"):
            self.harness.validate_projects_spec(too_long)

        # 5. Duplicate style
        dup_style = _make_valid_spec()
        dup_style["projects"][1]["style"] = dup_style["projects"][0]["style"]
        with self.assertRaisesRegex(ValueError, "duplicate musical style"):
            self.harness.validate_projects_spec(dup_style)

        # 6. No long-form piece (>= 7.0 min)
        no_long = _make_valid_spec()
        no_long["projects"][6]["target_duration_minutes"] = 5.0
        no_long["projects"][8]["movements"][1]["target_duration_minutes"] = 5.0
        with self.assertRaisesRegex(ValueError, "long-form piece"):
            self.harness.validate_projects_spec(no_long)

        # 7. Only simple prompts
        only_simple = _make_valid_spec()
        for p in only_simple["projects"]:
            p["complexity"] = "simple"
        with self.assertRaisesRegex(ValueError, "mix of 'simple'"):
            self.harness.validate_projects_spec(only_simple)

    def test_draws_are_random_per_run_and_reproducible_by_seed(self):
        a = self.harness.draw_run_parameters(seed=123)
        b = self.harness.draw_run_parameters(seed=123)
        self.assertEqual(a, b)
        self.assertEqual(len(a["style_seeds"]), 10)
        self.assertEqual(len(a["personas"]), 10)
        traditions = [s["tradition"] for s in a["style_seeds"]]
        self.assertEqual(len(set(traditions)), 10)
        for seed in a["style_seeds"]:
            self.assertEqual(set(seed), {"tradition", "ensemble", "context", "pulse", "mood", "twist"})
        fresh = [self.harness.draw_run_parameters()["seed"] for _ in range(3)]
        self.assertGreater(len(set(fresh)), 1)

    def test_prepare_writes_draws_and_init_keeps_them_and_renders_persona(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.harness.main(["prepare", "--root", self.test_root, "--seed", "5", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["seed"], 5)
        draws_path = os.path.join(self.test_root, "draws.json")
        self.assertTrue(os.path.isfile(draws_path))

        spec_path = os.path.join(self.temp_dir, "projects.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(_make_valid_spec(), f)
        with redirect_stdout(io.StringIO()):
            rc = self.harness.main(["init", "--spec", spec_path, "--root", self.test_root, "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(draws_path))

        first = _make_valid_spec()["projects"][0]["slug"]
        with open(os.path.join(self.test_root, first, "PROMPT.md"), encoding="utf-8") as f:
            prompt = f.read()
        self.assertIn("## Your Persona", prompt)
        self.assertIn(payload["personas"][0], prompt)
        self.assertIn("Feature requests (high bar", prompt)
        self.assertIn("you actually ran", prompt)

    def test_nuke_and_scaffold_and_verify_end_to_end(self):
        # Create stale files in test_root and verify init nukes them cleanly
        stale_dir = os.path.join(self.test_root, "old_stale_project")
        os.makedirs(stale_dir, exist_ok=True)
        with open(os.path.join(stale_dir, "stale.txt"), "w", encoding="utf-8") as f:
            f.write("old")

        spec = _make_valid_spec()
        # Writeprojects.json inside test_root first to verify init can read --spec from inside --root
        spec_in_root = os.path.join(self.test_root, "projects.json")
        with open(spec_in_root, "w", encoding="utf-8") as f:
            json.dump(spec, f)

        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.harness.main(["init", "--spec", spec_in_root, "--root", self.test_root, "--json"])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(stale_dir))
        self.assertTrue(os.path.isfile(spec_in_root))

        init_data = json.loads(out.getvalue())
        self.assertTrue(init_data["ok"])
        self.assertEqual(init_data["projects_count"], 10)

        # Verify before rendering: should report ok=False and exit code 1
        ver_out = io.StringIO()
        with redirect_stdout(ver_out):
            rc_before = self.harness.main(["verify", "--root", self.test_root, "--json"])
        self.assertEqual(rc_before, 1)
        before_data = json.loads(ver_out.getvalue())
        self.assertFalse(before_data["ok"])
        self.assertEqual(before_data["projects_passed"], 0)

        # Populate WAVs and feedback files (half via FEEDBACK_<ver>.md only, half via FEEDBACK.md only)
        ver = monochord.__version__
        for idx, p in enumerate(spec["projects"]):
            p_dir = os.path.join(self.test_root, p["slug"])
            self.assertTrue(os.path.isfile(os.path.join(p_dir, "PROMPT.md")))
            self.assertTrue(os.path.isfile(os.path.join(p_dir, "AGENTS.md")))
            self.assertTrue(os.path.isfile(os.path.join(p_dir, "CLAUDE.md")))

            if idx % 2 == 0:
                fb_path = os.path.join(p_dir, f"FEEDBACK_{ver}.md")
            else:
                fb_path = os.path.join(p_dir, "FEEDBACK.md")
            with open(fb_path, "w", encoding="utf-8") as f:
                f.write(f"# Feedback for {p['slug']}\nAll checks passed.\n")

            if p["type"] == "single":
                _write_tiny_wav(os.path.join(p_dir, "render", "song.wav"))
            else:
                with open(os.path.join(p_dir, "palette.py"), "w", encoding="utf-8") as f:
                    f.write("from monochord import *\n")
                for mvt in p["movements"]:
                    m_dir = os.path.join(p_dir, mvt["slug"])
                    self.assertTrue(os.path.isfile(os.path.join(m_dir, "song.py")))
                    _write_tiny_wav(os.path.join(m_dir, "render", "song.wav"))
                # Test both direct suite.wav and render/suite.wav fallback
                if p["slug"] == "p10_balkan_brass_suite":
                    _write_tiny_wav(os.path.join(p_dir, "render", "suite.wav"))
                else:
                    _write_tiny_wav(os.path.join(p_dir, "suite.wav"))

        # Now verify should succeed with exit code 0 and sync both feedback filenames in all 10 projects
        ver_out_after = io.StringIO()
        with redirect_stdout(ver_out_after):
            rc_after = self.harness.main(["verify", "--root", self.test_root, "--json"])
        self.assertEqual(rc_after, 0)
        after_data = json.loads(ver_out_after.getvalue())
        self.assertTrue(after_data["ok"])
        self.assertEqual(after_data["projects_passed"], 10)
        self.assertEqual(after_data["wavs_expected"], 16)
        self.assertEqual(after_data["wavs_rendered"], 16)
        self.assertEqual(after_data["feedback_files_ready"], 10)

        for p in spec["projects"]:
            p_dir = os.path.join(self.test_root, p["slug"])
            self.assertTrue(os.path.isfile(os.path.join(p_dir, f"FEEDBACK_{ver}.md")))
            self.assertTrue(os.path.isfile(os.path.join(p_dir, "FEEDBACK.md")))

        # Verify feature_usage report and feature_usage.json file creation
        self.assertIn("feature_usage", after_data)
        fu_path = os.path.join(self.test_root, "feature_usage.json")
        self.assertTrue(os.path.isfile(fu_path))
        with open(fu_path, encoding="utf-8") as f:
            fu_disk = json.load(f)
        self.assertEqual(after_data["feature_usage"], fu_disk)
        self.assertEqual(fu_disk["total_projects"], 10)
        self.assertIn("## Feature Usage (AST Scan)", after_data["markdown_table"])
        self.assertIn("Unused exports", after_data["markdown_table"])

    def test_verify_ast_feature_usage_organic_vs_prompted_and_exclusions(self):
        spec = _make_valid_spec()
        spec_path = os.path.join(self.temp_dir, "projects.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(spec, f)

        with redirect_stdout(io.StringIO()):
            self.harness.main(["init", "--spec", spec_path, "--root", self.test_root, "--json"])

        # Clear default template song.py files so we control exact AST contents across the 10 projects
        for p in spec["projects"]:
            p_dir = os.path.join(self.test_root, p["slug"])
            if p["type"] == "single":
                with open(os.path.join(p_dir, "song.py"), "w", encoding="utf-8") as f:
                    f.write("from monochord import *\nwith run_track('render/song.wav'):\n    play('C4', synth='sine')\n")
            else:
                with open(os.path.join(p_dir, "palette.py"), "w", encoding="utf-8") as f:
                    f.write("from monochord import *\n")
                for mvt in p["movements"]:
                    with open(os.path.join(p_dir, mvt["slug"], "song.py"), "w", encoding="utf-8") as f:
                        f.write("from monochord import *\nwith run_track('render/song.wav'):\n    play('C4', synth='sine')\n")

        # 1. p01_haiku_bells (simple): organic usage of modal, reverb, crescendo, bus;
        #    also test that local loop variable `beat` and user-defined `def steps():` do NOT count,
        #    and that `_backups/` and `repros/` are excluded.
        p01_dir = os.path.join(self.test_root, "p01_haiku_bells")
        with open(os.path.join(p01_dir, "song.py"), "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "def steps():\n"
                "    return [0, 1]\n"
                "with run_track('render/song.wav'):\n"
                "    with bus('hall', fx=fx('reverb', room=0.8), send=0.3):\n"
                "        with crescendo(0.2, 0.9, beats=4):\n"
                "            for beat in steps():\n"
                "                play_hz(440.0, synth='modal', send=0.3)\n"
                "                sleep(1.0)\n"
            )
        os.makedirs(os.path.join(p01_dir, "_backups"), exist_ok=True)
        with open(os.path.join(p01_dir, "_backups", "song.py"), "w", encoding="utf-8") as f:
            f.write("from monochord import *\ndice(6)\none_in(4)\n")
        os.makedirs(os.path.join(p01_dir, "repros"), exist_ok=True)
        with open(os.path.join(p01_dir, "repros", "song.py"), "w", encoding="utf-8") as f:
            f.write("from monochord.theory import degree_shift\ndegree_shift('C4', 2)\n")

        # 2. p02_acid_breakbeat (advanced; features: ["fx('eq')", "fx('compressor')", "sidechain", "bus(amp=...)"]):
        #    Prompted: fx, bus, eq, compressor, sidechain.
        #    Organic: sample, sleep, reverb, saw (and `bus(amp=...)` must NOT mark fx `level` as prompted).
        p02_dir = os.path.join(self.test_root, "p02_acid_breakbeat")
        with open(os.path.join(p02_dir, "song.py"), "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "use_synth('saw')\n"
                "with run_track('render/song.wav'):\n"
                "    with bus('acid', amp=[(0, 1.0), (8, 0.5)], fx=[fx('eq', low_shelf=2.0), fx('compressor')]):\n"
                "        with fx('sidechain', phase=1.0):\n"
                "            with fx('reverb', mix=0.2):\n"
                "                with fx('level', amp=0.9):\n"
                "                    play('C2')\n"
                "                    sample('kick')\n"
                "                    sleep(1.0)\n"
            )

        # 3. p04_serial_chamber (advanced; features: ["ToneRow", "Voice", "fx('body')"]):
        #    Prompted: ToneRow, Voice, fx, body.
        #    Organic: formant synth (Voice in features must NOT mark synth='formant' as prompted),
        #    and unused import `degree_shift` must NOT count as used.
        p04_dir = os.path.join(self.test_root, "p04_serial_chamber")
        with open(os.path.join(p04_dir, "song.py"), "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.theory import ToneRow, degree_shift\n"
                "row = ToneRow(list(range(12)))\n"
                "with run_track('render/song.wav'):\n"
                "    with fx('body', profile='cello'):\n"
                "        v = Voice('cello', synth='formant')\n"
                "        v.play(60 + row.original()[0], dur=1.0)\n"
            )

        # 4. p08_maqam_suite (advanced suite, features=[]):
        #    palette.py defines a recipe dict `{"synth": "pluck"}` and `register_scale`;
        #    both movements use `play` and `pluck`, plus mvt2 has a backup in `mvt2/_backups/song.py`.
        #    Suite must count as 1 project (not 2) for `play`, `register_scale`, and `pluck`.
        p08_dir = os.path.join(self.test_root, "p08_maqam_suite")
        with open(os.path.join(p08_dir, "palette.py"), "w", encoding="utf-8") as f:
            f.write(
                "from monochord import *\n"
                "from monochord.theory import register_scale\n"
                "register_scale('custom_hijaz', [0, 1.0, 4.0, 5.0, 7.0, 8.0, 10.0])\n"
                "OUD = {'synth': 'pluck', 'damp': 0.99}\n"
            )
        for mvt in ("mvt1_taqsim", "mvt2_samai"):
            m_dir = os.path.join(p08_dir, mvt)
            with open(os.path.join(m_dir, "song.py"), "w", encoding="utf-8") as f:
                f.write(
                    "from monochord import *\n"
                    "from palette import OUD\n"
                    "with run_track('render/song.wav'):\n"
                    "    for n in scale('D4', 'custom_hijaz'):\n"
                    "        play(n, **OUD)\n"
                    "        sleep(0.5)\n"
                )
        os.makedirs(os.path.join(p08_dir, "mvt2_samai", "_backups"), exist_ok=True)
        with open(os.path.join(p08_dir, "mvt2_samai", "_backups", "song.py"), "w", encoding="utf-8") as f:
            f.write("from monochord import *\nsteps('x . x .')\n")

        res = self.harness.verify_workspace(self.test_root)
        fu = res["feature_usage"]
        syms = fu["symbols"]
        synths = fu["synths"]
        fx_map = fu["fx"]
        unused = set(fu["unused_exports"])

        # Catalog coverage across monochord.__all__, monochord.theory.__all__, and monochord.core.midi
        for s in monochord.__all__:
            self.assertIn(s, syms)
            self.assertEqual(syms[s]["module"], "monochord")
        for s in monochord.theory.__all__:
            self.assertIn(s, syms)
            self.assertEqual(syms[s]["module"], "monochord.theory")
        for s in ("read_midi", "write_midi", "MidiNote", "MidiTrack", "MidiFile"):
            self.assertIn(s, syms)
            self.assertEqual(syms[s]["module"], "monochord.core.midi")

        # run_track used in all 10 projects, never in features -> 10 organic, 0 prompted
        self.assertEqual(syms["run_track"]["total"], 10)
        self.assertEqual(syms["run_track"]["organic"], 10)
        self.assertEqual(syms["run_track"]["prompted"], 0)

        # ToneRow & Voice in p04 (prompted in p04 features)
        self.assertEqual(syms["ToneRow"]["total"], 1)
        self.assertEqual(syms["ToneRow"]["prompted"], 1)
        self.assertEqual(syms["ToneRow"]["organic"], 0)
        self.assertEqual(syms["Voice"]["total"], 1)
        self.assertEqual(syms["Voice"]["prompted"], 1)
        self.assertEqual(syms["Voice"]["organic"], 0)

        # bus used in p01 (simple -> organic) and p02 (advanced with bus(amp=...) -> prompted)
        self.assertEqual(syms["bus"]["total"], 2)
        self.assertEqual(syms["bus"]["organic"], 1)
        self.assertEqual(syms["bus"]["prompted"], 1)

        # fx used in p01 (simple -> organic), p02 (prompted), p04 (prompted)
        self.assertEqual(syms["fx"]["total"], 3)
        self.assertEqual(syms["fx"]["organic"], 1)
        self.assertEqual(syms["fx"]["prompted"], 2)

        # register_scale used in p08 suite palette.py -> counted once as organic
        self.assertEqual(syms["register_scale"]["total"], 1)
        self.assertEqual(syms["register_scale"]["organic"], 1)
        self.assertEqual(syms["register_scale"]["prompted"], 0)

        # Synths:
        # pluck in p08 suite palette.py (both movements) -> 1 project (organic)
        self.assertEqual(synths["pluck"]["total"], 1)
        self.assertEqual(synths["pluck"]["organic"], 1)
        self.assertEqual(synths["pluck"]["prompted"], 0)
        # modal in p01 -> 1 organic
        self.assertEqual(synths["modal"]["total"], 1)
        self.assertEqual(synths["modal"]["organic"], 1)
        # formant in p04 -> 1 organic (Voice in features must NOT mark synth='formant' as prompted)
        self.assertEqual(synths["formant"]["total"], 1)
        self.assertEqual(synths["formant"]["organic"], 1)
        self.assertEqual(synths["formant"]["prompted"], 0)

        # FX:
        # eq, compressor, sidechain in p02 -> prompted; reverb in p01 & p02 -> 2 organic
        self.assertEqual(fx_map["eq"], {"total": 1, "organic": 0, "prompted": 1, "projects": ["p02_acid_breakbeat"], "organic_projects": [], "prompted_projects": ["p02_acid_breakbeat"]})
        self.assertEqual(fx_map["compressor"]["prompted"], 1)
        self.assertEqual(fx_map["sidechain"]["prompted"], 1)
        self.assertEqual(fx_map["body"]["prompted"], 1)
        self.assertEqual(fx_map["reverb"]["total"], 2)
        self.assertEqual(fx_map["reverb"]["organic"], 2)
        self.assertEqual(fx_map["reverb"]["prompted"], 0)
        # level in p02 -> organic (`bus(amp=...)` in features must NOT mark fx `level` as prompted)
        self.assertEqual(fx_map["level"]["total"], 1)
        self.assertEqual(fx_map["level"]["organic"], 1)
        self.assertEqual(fx_map["level"]["prompted"], 0)

        # Exclusions: _backups/, repros/, unused imports, local loop variable `beat`, user `def steps():`
        for un_sym in ("dice", "one_in", "steps", "degree_shift", "beat"):
            self.assertEqual(syms[un_sym]["total"], 0, f"Expected {un_sym} to have 0 usage")
            self.assertIn(un_sym, unused)

    def test_draws_stratified_without_replacement_and_slot_plan_budget(self):
        draws = self.harness.draw_run_parameters(seed=202612)
        for axis in ("tradition", "ensemble", "context", "pulse", "mood", "twist"):
            vals = [s[axis] for s in draws["style_seeds"]]
            self.assertEqual(len(set(vals)), 10, f"Axis {axis!r} should sample without replacement")

        self.assertEqual(len(set(draws["workflow_ids"])), 10)
        self.assertEqual(len(set(draws["project_modes"])), 10)
        self.assertEqual(draws["model_tiers"].count("flash"), 4)
        self.assertEqual(draws["model_tiers"].count("pro"), 6)

        slot_plan = draws["slot_plan"]
        self.assertEqual(len(slot_plan), 10)
        self.assertEqual(sum(1 for s in slot_plan if s["type"] == "single"), 7)
        self.assertEqual(sum(1 for s in slot_plan if s["type"] == "suite"), 3)
        self.assertEqual(sum(1 for s in slot_plan if s["complexity"] == "simple"), 4)
        self.assertEqual(sum(1 for s in slot_plan if s["complexity"] == "advanced"), 6)
        total_min = sum(s["target_duration_minutes"] for s in slot_plan)
        self.assertGreaterEqual(total_min, 25.0)
        self.assertLessEqual(total_min, 35.0)

    def test_split_spec_merge_and_total_duration_budget_cap(self):
        spec = _make_valid_spec()
        part_a = os.path.join(self.temp_dir, "projects_a.json")
        part_b = os.path.join(self.temp_dir, "projects_b.json")
        with open(part_a, "w", encoding="utf-8") as f:
            json.dump({"projects": spec["projects"][:5]}, f)
        with open(part_b, "w", encoding="utf-8") as f:
            json.dump({"projects": spec["projects"][5:]}, f)

        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.harness.main(["validate", "--spec", part_a, "--spec", part_b, "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["projects_count"], 10)

        # Exceeding MAX_TOTAL_DURATION_MINUTES is rejected
        over_budget = _make_valid_spec()
        for p in over_budget["projects"]:
            if p["type"] == "single":
                p["target_duration_minutes"] = 8.0
        over_budget["projects"][0]["target_duration_minutes"] = 1.0
        over_budget["projects"][1]["target_duration_minutes"] = 4.0
        with self.assertRaisesRegex(ValueError, "exceeds run budget ceiling"):
            self.harness.validate_projects_spec(over_budget)

    def test_seeded_project_modes_produce_valid_midi_samples_ir_and_brownfield(self):
        from monochord.core.midi import read_midi
        from monochord.core.samples import get_sample_instrument, is_region_list_json_file

        spec = _make_valid_spec()
        single_modes = [
            "sampled_velocity_instrument",
            "midi_pedal_sketch",
            "ir_and_stem_loop",
            "reference_tone_match",
            "brownfield_revision",
            "mono_or_24bit_deliverable",
            "pure_synth_greenfield",
        ]
        suite_modes = ["sampled_manifest_loop", "midi_multitrack", "pure_synth_suite"]
        s_idx = 0
        u_idx = 0
        for p in spec["projects"]:
            if p["type"] == "single":
                p["mode"] = single_modes[s_idx]
                p["workflow_id"] = "api_only_impatient" if s_idx == 6 else "asset_arranger"
                s_idx += 1
            else:
                p["mode"] = suite_modes[u_idx]
                u_idx += 1

        res = self.harness.scaffold_projects(spec, self.test_root)
        self.assertTrue(res["ok"])

        # 1. Velocity + release sampled instrument
        klav_dir = os.path.join(self.test_root, "p01_haiku_bells", "samples", "klavier")
        inst_map = get_sample_instrument(klav_dir)
        self.assertEqual(sorted({r.layer_label for r in inst_map.regions}), ["f", "p"])
        self.assertGreaterEqual(len(inst_map.release_regions), 2)

        # 2. CC64 sustain-pedal MIDI sketch
        sketch_mid = os.path.join(self.test_root, "p02_acid_breakbeat", "midi", "sketch.mid")
        mf_ped = read_midi(sketch_mid, pedal=True)
        mf_raw = read_midi(sketch_mid, pedal=False)
        self.assertTrue(mf_ped.pedal_applied)
        self.assertGreater(mf_ped.cc64_events, 0)
        self.assertGreater(mf_ped.pedal_extended_notes, 0)
        self.assertGreater(mf_ped.notes[0].duration_beats, mf_raw.notes[0].duration_beats)

        # 3. Room IR + 48 kHz loop stem
        ir_wav = os.path.join(self.test_root, "p03_celtic_waltz", "audio", "chamber_ir.wav")
        loop_wav = os.path.join(self.test_root, "p03_celtic_waltz", "audio", "perc_loop.wav")
        self.assertTrue(self.harness._inspect_wav(ir_wav)[0])
        self.assertTrue(self.harness._inspect_wav(loop_wav)[0])

        # 4. Reference tone WAV
        ref_wav = os.path.join(self.test_root, "p04_serial_chamber", "audio", "bell_ref.wav")
        self.assertTrue(self.harness._inspect_wav(ref_wav)[0])

        # 5. Brownfield revision draft + REVISION_NOTES.md
        bf_dir = os.path.join(self.test_root, "p05_chiptune_boss")
        self.assertTrue(os.path.isfile(os.path.join(bf_dir, "REVISION_NOTES.md")))
        with open(os.path.join(bf_dir, "song.py"), encoding="utf-8") as f:
            self.assertIn("grit_bus", f.read())

        # 6. API-only persona suppresses guide line in PROMPT.md
        with open(os.path.join(self.test_root, "p07_glacial_drone", "PROMPT.md"), encoding="utf-8") as f:
            p07_prompt = f.read()
        self.assertIn("skip `guide` unless blocked twice", p07_prompt)

        # 7. Suite JSON region manifest + multi-track MIDI
        manifest_json = os.path.join(
            self.test_root, "p08_maqam_suite", "mvt1_taqsim", "samples", "reed_consort", "regions.json"
        )
        self.assertTrue(is_region_list_json_file(manifest_json))
        consort_map = get_sample_instrument(manifest_json)
        self.assertEqual(len(consort_map.regions), 3)

        duet_mid = os.path.join(self.test_root, "p09_cathedral_choral", "mvt1_antiphon", "midi", "duet_sketch.mid")
        mf_duet = read_midi(duet_mid)
        self.assertEqual(len([t for t in mf_duet.tracks if t.notes]), 2)
        self.assertTrue(any(abs(n.pitch_bend_cents) > 1.0 for n in mf_duet.notes))

    def test_version_mismatch_blocks_stale_feedback_relabeling_and_convergence_report(self):
        spec = _make_valid_spec()
        spec["projects"][0]["model_tier"] = "flash"
        spec["projects"][0]["workflow_id"] = "api_only_impatient"
        spec["projects"][1]["model_tier"] = "pro"
        spec["projects"][1]["workflow_id"] = "perfectionist_mixer"
        self.harness.scaffold_projects(spec, self.test_root)

        ver = monochord.__version__
        for idx, p in enumerate(spec["projects"]):
            p_dir = os.path.join(self.test_root, p["slug"])
            if p["type"] == "single":
                _write_tiny_wav(os.path.join(p_dir, "render", "song.wav"))
            else:
                with open(os.path.join(p_dir, "palette.py"), "w", encoding="utf-8") as f:
                    f.write("from monochord import *\n")
                for mvt in p["movements"]:
                    _write_tiny_wav(os.path.join(p_dir, mvt["slug"], "render", "song.wav"))
                _write_tiny_wav(os.path.join(p_dir, "suite.wav"))

            if idx == 0:
                repro_path = os.path.join(p_dir, "repros", "bug_1.py")
                os.makedirs(os.path.dirname(repro_path), exist_ok=True)
                with open(repro_path, "w", encoding="utf-8") as f:
                    f.write("from monochord import *\n")
                fb_text = (
                    "# Feedback\n\n```json\n"
                    '{"bugs": [{"title": "loop click", "area": "sampler", "repro": "repros/bug_1.py"}], '
                    '"friction": [], "feature_requests": [{"title": "pitch curve on sample", "area": "sampler", "workaround_lines": 9}]}\n'
                    "```\n"
                )
            elif idx == 1:
                fb_text = (
                    "# Feedback\n\n```json\n"
                    '{"bugs": [], "friction": [{"area": "sampler", "summary": "loop crossfade unit"}], '
                    '"feature_requests": [{"title": "sample pitch envelope", "area": "sampler", "workaround_lines": 8}]}\n'
                    "```\n"
                )
            else:
                fb_text = "# Feedback\nAll good.\n"

            with open(os.path.join(p_dir, "FEEDBACK.md"), "w", encoding="utf-8") as f:
                f.write(fb_text)

        # 1. Stale spec version (0.0.1 != current) must NOT copy FEEDBACK.md to FEEDBACK_<ver>.md
        spec_json_path = os.path.join(self.test_root, "projects.json")
        with open(spec_json_path, encoding="utf-8") as f:
            saved_spec = json.load(f)
        saved_spec["version"] = "0.0.1"
        with open(spec_json_path, "w", encoding="utf-8") as f:
            json.dump(saved_spec, f)

        stale_res = self.harness.verify_workspace(self.test_root)
        self.assertFalse(stale_res["ok"])
        self.assertTrue(any("version mismatch" in e for e in stale_res["errors"]))
        self.assertFalse(
            os.path.exists(os.path.join(self.test_root, spec["projects"][0]["slug"], f"FEEDBACK_{ver}.md"))
        )

        # 2. Matching spec version succeeds and computes cross-model & multi-persona convergence
        saved_spec["version"] = ver
        with open(spec_json_path, "w", encoding="utf-8") as f:
            json.dump(saved_spec, f)

        ok_res = self.harness.verify_workspace(self.test_root)
        self.assertTrue(ok_res["ok"])
        conv = ok_res["convergence"]
        self.assertEqual(conv["repro_scripts"], ["p01_haiku_bells/repros/bug_1.py"])
        sampler_conv = conv["by_area"]["sampler"]
        self.assertEqual(sampler_conv["project_count"], 2)
        self.assertTrue(sampler_conv["cross_model_convergence"])
        self.assertTrue(sampler_conv["orthogonal_convergence"])
        self.assertIn("## Triage & Cross-Agent Convergence", ok_res["markdown_table"])


if __name__ == "__main__":
    unittest.main()
