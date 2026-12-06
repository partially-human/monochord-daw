"""Documentation verification tests:
1. Every python code block in `monochord/agent_guide.md` passes `check_script`.
2. Every parameter in the guide's parameter table is in `monochord api`.
3. Every synth and FX mentioned in the guide exists in `monochord api`.
4. Docstrings, guide, and API spec agree on parameter units (e.g. vibrato_depth, cutoff).
"""

import os
import shutil
import re
import sys
import tempfile
import unittest

import monochord
import monochord.core
import monochord.core.midi
import monochord.project
import monochord.theory
from monochord.api_spec import build_api_spec
from monochord.check import check_script
from monochord.dsl import api


class TestDocs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "monochord", "agent_guide.md")
        )
        with open(cls.guide_path, "r", encoding="utf-8") as f:
            cls.guide_text = f.read()
        cls.spec = build_api_spec(compact=False)
        cls._audio_check_cache = {}

    @classmethod
    def _check_code_audio(cls, raw_code: str) -> dict:
        """Run check_script(..., analyze_audio=True) on a guide snippet, cached per class."""
        if raw_code in cls._audio_check_cache:
            return cls._audio_check_cache[raw_code]
        script = raw_code
        if "from monochord import" not in script:
            script = "from monochord import *\n" + script
        if "run_track" not in script:
            lines = script.splitlines()
            header = [l for l in lines if l.startswith("from ") or l.startswith("import ")]
            body = [l for l in lines if not (l.startswith("from ") or l.startswith("import "))]
            script = "\n".join(header) + "\nwith run_track(None, play_after=False):\n"
            for line in body:
                script += "    " + line + "\n"
        cwd = os.getcwd()
        scratch = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(scratch, "render"), exist_ok=True)
            tf_path = os.path.join(scratch, "block.py")
            with open(tf_path, "w", encoding="utf-8") as tf:
                tf.write(script)
            os.chdir(scratch)
            rep = check_script(tf_path, analyze_audio=True)
        finally:
            os.chdir(cwd)
            shutil.rmtree(scratch, ignore_errors=True)
        cls._audio_check_cache[raw_code] = rep
        return rep

    def test_guide_size_under_limit(self):
        guide_size = len(self.guide_text.encode("utf-8"))
        self.assertLessEqual(guide_size, 8192, f"agent_guide.md is {guide_size} bytes, exceeds 8KB limit")

    def test_all_code_blocks_in_agent_guide_pass_check(self):
        # Collect blocks from core guide and all topic guides
        guides_dir = os.path.join(os.path.dirname(self.guide_path), "guides")
        guide_files = [self.guide_path]
        if os.path.isdir(guides_dir):
            for f in sorted(os.listdir(guides_dir)):
                if f.endswith(".md"):
                    guide_files.append(os.path.join(guides_dir, f))

        all_blocks = []
        for gpath in guide_files:
            with open(gpath, "r", encoding="utf-8") as gf:
                content = gf.read()
            blocks = re.findall(r"```python\n(.*?)```", content, re.DOTALL)
            for b in blocks:
                all_blocks.append((gpath, b))

        self.assertGreaterEqual(len(all_blocks), 15, "Expected at least 15 code blocks across guides")

        palette_by_guide = {}
        for i, (gpath, code) in enumerate(all_blocks, start=1):
            with self.subTest(guide=os.path.basename(gpath), block_index=i):
                if code.lstrip().startswith("# palette.py"):
                    palette_by_guide[gpath] = code
                script = code
                if "from monochord import" not in script:
                    script = "from monochord import *\n" + script
                if "run_track" not in script:
                    lines = script.splitlines()
                    header = [l for l in lines if l.startswith("from ") or l.startswith("import ")]
                    body = [l for l in lines if not (l.startswith("from ") or l.startswith("import "))]
                    script = "\n".join(header) + "\nwith run_track(None, play_after=False):\n"
                    for line in body:
                        script += "    " + line + "\n"

                cwd = os.getcwd()
                scratch = tempfile.mkdtemp()
                try:
                    if gpath in palette_by_guide and not code.lstrip().startswith("# palette.py"):
                        with open(os.path.join(scratch, "palette.py"), "w", encoding="utf-8") as pf:
                            pf.write(palette_by_guide[gpath])
                        mvt_dir = os.path.join(scratch, "mvt1_prelude")
                        os.makedirs(mvt_dir, exist_ok=True)
                        tf_path = os.path.join(mvt_dir, "song.py")
                    else:
                        tf_path = os.path.join(scratch, "block.py")
                    if "midi/performance.mid" in code:
                        from monochord.core.midi import write_midi

                        midi_dir = os.path.join(scratch, "midi")
                        os.makedirs(midi_dir, exist_ok=True)
                        write_midi(
                            [(0.0, 0.5, 60, 90), (0.5, 0.5, 62, 100)],
                            os.path.join(midi_dir, "performance.mid"),
                            bpm=96,
                        )
                    if "samples/piano" in code:
                        import struct
                        import wave

                        piano_dir = os.path.join(scratch, "samples", "piano")
                        os.makedirs(piano_dir, exist_ok=True)
                        with wave.open(os.path.join(piano_dir, "C4.wav"), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(44100)
                            wf.writeframes(struct.pack("<" + "h" * 4410, *([4000, -4000] * 2205)))
                    with open(tf_path, "w", encoding="utf-8") as tf:
                        tf.write(script)
                    os.chdir(scratch)  # blocks may write files (e.g. write_midi)
                    report = check_script(tf_path)
                    self.assertTrue(report.get("ok"), f"Block {i} in {gpath} failed check: {report.get('errors')}")
                    self.assertEqual(report.get("errors"), [], f"Block {i} had errors: {report.get('errors')}")
                    cutoff_warnings = [w for w in report.get("warnings", []) if "20–135" in w]
                    self.assertEqual(cutoff_warnings, [], f"Block {i} in {gpath} had cutoff warnings: {cutoff_warnings}")
                finally:
                    os.chdir(cwd)
                    shutil.rmtree(scratch, ignore_errors=True)

    def test_play_parameters_in_api_spec(self):
        # Extract parameter table from guide
        table_match = re.search(
            r"## Synthesis and `play\(\)` parameters.*?\n\| Parameter \| Default \| Description \|\n\|---\|---\|---\|\n(.*?)\n\n",
            self.guide_text,
            re.DOTALL,
        )
        self.assertIsNotNone(table_match, "Could not find play parameter table in guide")
        table_text = table_match.group(1)
        params_in_guide = set(re.findall(r"^\|\s*`([^`]+)`", table_text, re.MULTILINE))
        self.assertIn("note", params_in_guide)
        self.assertIn("vibrato_depth", params_in_guide)

        # Collect play parameters from api spec
        play_meta = None
        for category, funcs in self.spec["functions"].items():
            for fn in funcs:
                if fn.get("name") == "play":
                    play_meta = fn
                    break
            if play_meta:
                break
        self.assertIsNotNone(play_meta, "play function not found in api spec")

        spec_play_params = {p["name"] for p in play_meta.get("params", []) if not p["name"].startswith("**")}
        native_extra = set(self.spec.get("synths", {}).get("native", {}).get("extra_play_params", []))
        all_spec_params = spec_play_params | native_extra

        for param in params_in_guide:
            self.assertIn(
                param,
                all_spec_params,
                f"Parameter `{param}` mentioned in agent_guide.md table is missing from monochord api",
            )

        # Verify parameter defaults in agent_guide.md table match play() and monochord api
        sine_spec = build_api_spec(name="sine")
        synth_defaults = {p["name"]: p["default"] for p in sine_spec.get("params", []) if "default" in p}
        play_defaults = {p["name"]: p["default"] for p in play_meta.get("params", []) if "default" in p}
        for pname, pval in play_defaults.items():
            if pval is not None and pname in synth_defaults:
                self.assertEqual(
                    pval,
                    synth_defaults[pname],
                    f"play() default for `{pname}` ({pval!r}) disagrees with api_spec synth default ({synth_defaults[pname]!r})",
                )
        effective_defaults = {**play_defaults, **synth_defaults}

        rows = re.findall(
            r"^\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|",
            table_text,
            re.MULTILINE,
        )
        self.assertEqual(len(rows), len(params_in_guide))
        for param, default_cell in rows:
            if param == "note":
                self.assertEqual(default_cell, "*(required)*")
                self.assertNotIn("default", next(p for p in play_meta["params"] if p["name"] == "note"))
            else:
                self.assertIn(param, effective_defaults, f"No default found in api_spec for `{param}`")
                expected_cell = f"`{effective_defaults[param]!r}`"
                self.assertEqual(
                    default_cell,
                    expected_cell,
                    f"agent_guide.md default for `{param}` is {default_cell}, expected {expected_cell}",
                )

    def test_native_synths_in_api_spec(self):
        # Extract synths mentioned under ### Native Synths
        synths_section = re.search(r"### Native Synths\n(.*?)\n\*", self.guide_text, re.DOTALL)
        self.assertIsNotNone(synths_section, "Could not find Native Synths section")
        bullet_lines = [
            line for line in synths_section.group(1).splitlines() if line.strip().startswith("- ")
        ]
        all_mentioned = set()
        for line in bullet_lines:
            # Extract bolded synth names before the colon
            head = line.split(":", 1)[0]
            for s in re.findall(r"\*\*`([^`]+)`\*\*", head):
                for part in s.split("` / `"):
                    all_mentioned.add(part.strip("`"))

        native_spec = self.spec.get("synths", {}).get("native", {})
        canonical = set(native_spec.get("canonical", []))
        aliases = set(native_spec.get("aliases", {}).keys())
        valid_synths = canonical | aliases

        for synth in all_mentioned:
            self.assertIn(
                synth,
                valid_synths,
                f"Synth `{synth}` mentioned in agent_guide.md does not exist in native backend",
            )
        for synth in canonical:
            self.assertIn(
                synth,
                all_mentioned,
                f"Canonical synth `{synth}` is missing from ### Native Synths in agent_guide.md",
            )
        self.assertIn(
            "Pick timbres and scales from the brief; `pluck` and `formant` are not defaults.",
            self.guide_text,
        )
        self.assertIn("monochord guide sounds", self.guide_text)

    def test_fx_in_api_spec(self):
        # Extract fx("name", ...) calls from guide
        fx_calls = set(re.findall(r'fx\(\s*["\']([a-zA-Z0-9_]+)["\']', self.guide_text))
        self.assertIn("reverb", fx_calls)
        self.assertIn("echo", fx_calls)

        known_fx = {f["name"] if isinstance(f, dict) else f for f in self.spec.get("fx", [])}
        for name in fx_calls:
            self.assertIn(name, known_fx, f"FX `{name}` mentioned in agent_guide.md does not exist in monochord api")

    def test_units_consistency(self):
        # vibrato_depth must be semitones across guide, api spec, and play docstring
        play_meta = None
        for category, funcs in self.spec["functions"].items():
            for fn in funcs:
                if fn.get("name") == "play":
                    play_meta = fn
                    break
            if play_meta:
                break
        self.assertIsNotNone(play_meta)
        vd = [p for p in play_meta["params"] if p["name"] == "vibrato_depth"][0]
        self.assertEqual(vd.get("unit"), "semitones")
        self.assertIn("semitones", api.play.__doc__)
        self.assertIn("semitones", self.guide_text)

        # cutoff rule: <135 MIDI note, >=135 Hz
        self.assertIn("< 135", self.spec.get("units", {}).get("cutoff", ""))
        self.assertIn("135", self.guide_text)
        self.assertIn("135", api.play.__doc__)

    def test_pyproject_extras_and_authors(self):
        """QUICKFIXES #34: pyproject extras, authors placeholder, and README consistency."""
        pyproject_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "pyproject.toml")
        )
        with open(pyproject_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertNotIn("[project.optional-dependencies]", content)
        self.assertNotIn("fast =", content)
        self.assertNotIn("sound =", content)
        self.assertIn('name = "monochord"', content)
        self.assertIn('name = "partially-human"', content)
        self.assertIn('email = "364372013+partially-human@users.noreply.github.com"', content)

        readme_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "README.md")
        )
        with open(readme_path, "r", encoding="utf-8") as f:
            readme = f.read()
        self.assertNotIn("[sound]", readme)
        self.assertIn("pip install -e .", readme)

    def test_license_and_ci_workflow(self):
        """Priority 8.2: MIT LICENSE and GitHub Actions CI workflow exist and match pyproject.toml."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        license_path = os.path.join(repo_root, "LICENSE")
        self.assertTrue(os.path.isfile(license_path), "LICENSE file must exist in repo root")
        with open(license_path, "r", encoding="utf-8") as f:
            license_text = f.read()
        self.assertIn("MIT License", license_text)
        self.assertIn("partially-human", license_text)

        ci_path = os.path.join(repo_root, ".github", "workflows", "ci.yml")
        self.assertTrue(os.path.isfile(ci_path), ".github/workflows/ci.yml must exist")
        with open(ci_path, "r", encoding="utf-8") as f:
            ci_text = f.read()
        for py_ver in ("3.9", "3.12", "3.14"):
            self.assertIn(f'"{py_ver}"', ci_text)
        self.assertIn("python -m unittest discover tests", ci_text)

    def test_dsl_api_docstring_and_events_comment_freshness(self):
        """QUICKFIXES: dsl/api.py docstring is fresh and dead core/events.py is removed."""
        import importlib
        import monochord.dsl.api as dsl_api
        doc = dsl_api.__doc__ or ""
        self.assertNotIn("play_pattern,", doc)
        self.assertNotIn("with_synth", doc)
        self.assertNotIn("run_track(filename", doc)

        with self.assertRaises(ImportError):
            importlib.import_module("monochord.core.events")

    def test_theory_guide_distinguishes_core_and_submodule_exports(self):
        """QUICKFIXES #10: theory.md states transpose/invert/retrograde are core exports (not in monochord.theory)."""
        import monochord
        import monochord.theory

        for sym in ("transpose", "invert", "retrograde", "tuplet_sleep", "CHORD_INTERVALS", "SCALE_INTERVALS"):
            self.assertNotIn(sym, monochord.theory.__all__)
            self.assertFalse(hasattr(monochord.theory, sym))
        for sym in ("transpose", "invert", "retrograde"):
            self.assertIn(sym, monochord.__all__)

        import monochord.dsl.api as dsl_api
        import monochord.dsl.time as dsl_time
        from monochord.api_spec import build_api_spec
        self.assertFalse(hasattr(monochord, "tuplet_sleep"))
        self.assertFalse(hasattr(dsl_api, "tuplet_sleep"))
        self.assertFalse(hasattr(dsl_time, "tuplet_sleep"))
        api_fn_names = {f["name"] for f in build_api_spec()["functions"]}
        for removed in ("tuplet_sleep", "CHORD_INTERVALS", "SCALE_INTERVALS"):
            self.assertNotIn(removed, api_fn_names)

        theory_guide_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "monochord", "guides", "theory.md")
        )
        with open(theory_guide_path, "r", encoding="utf-8") as f:
            theory_md = f.read()

        self.assertIn("from monochord import *", theory_md)
        self.assertIn("from monochord.theory import scale_degree, degree_shift, register_scale", theory_md)

    def test_doc_one_liners_quickfix_12(self):
        """QUICKFIXES #12: Voice stem note, play/sample clock note, and cutoff='110hz' docs."""
        guides_dir = os.path.join(os.path.dirname(self.guide_path), "guides")
        with open(os.path.join(guides_dir, "expressive.md"), "r", encoding="utf-8") as f:
            expressive_md = f.read()
        with open(os.path.join(guides_dir, "sounddesign.md"), "r", encoding="utf-8") as f:
            sounddesign_md = f.read()

        # 1. Voice("lead") does not set the stem (wrap in @in_thread(name="lead"))
        self.assertIn("in_thread", api.Voice.__doc__ or "")
        self.assertIn("stem", api.Voice.__doc__ or "")
        self.assertIn('@in_thread(name="lead")', self.guide_text)
        self.assertIn('@in_thread(name="lead")', expressive_md)

        # 2. play() / sample() don't advance time
        self.assertIn("advance time", self.guide_text)
        self.assertIn("advance time", sounddesign_md)

        # 3. cutoff=110 means MIDI 110 (4.7 kHz), not 110 Hz; accept cutoff="110hz"
        self.assertIn("110hz", api.play.__doc__ or "")
        self.assertIn("4.7 kHz", api.play.__doc__ or "")
        self.assertIn("110hz", api.play_hz.__doc__ or "")
        self.assertIn("110hz", api.sample.__doc__ or "")
        self.assertIn("110hz", self.spec.get("units", {}).get("cutoff", ""))
        self.assertIn("110hz", self.guide_text)
        self.assertIn("4.7 kHz", self.guide_text)
        self.assertIn("110hz", sounddesign_md)

    def test_guide_topics_and_sounds_palette(self):
        """Priority 1 Item 6: `monochord guide sounds` palette and de-biased topic guides."""
        from monochord.guide import TOPICS, get_topic_content, list_topics

        self.assertIn("sounds", TOPICS)
        topics_out = list_topics()
        for topic in TOPICS:
            self.assertIn(topic, topics_out)
            content = get_topic_content(topic)
            self.assertGreater(len(content), 100)

        sounds_md = get_topic_content("sounds")
        for n in range(1, 17):
            self.assertIn(f"# {n}. ", sounds_md, f"Recipe #{n} missing from sounds.md")
        self.assertIn("Rolled Chords", sounds_md)
        self.assertIn("Sustain Pedal", sounds_md)

        # Verify first block (15 recipes) and articulation blocks match the shared table in monochord.audition
        from monochord.audition import (
            format_recipe_guide_entry,
            format_sounds_guide_recipes_block,
            resolve_audition_item,
        )

        blocks = re.findall(r"```python\n(.*?)```", sounds_md, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 3)
        self.assertEqual(blocks[0].strip(), format_sounds_guide_recipes_block().strip())
        self.assertEqual(blocks[1].strip(), format_recipe_guide_entry(resolve_audition_item("piano_rolled_chord")).strip())
        self.assertEqual(blocks[2].strip(), format_recipe_guide_entry(resolve_audition_item("piano_sustain_pedal")).strip())

        report = self._check_code_audio(blocks[0])
        self.assertTrue(report.get("ok"), f"sounds.md palette failed audio check: {report.get('errors')}")
        self.assertGreater(report["tracks"][0].get("peak", 0.0), 0.1)

        expressive_md = get_topic_content("expressive")
        self.assertNotIn("Andolan & Meend", expressive_md)
        self.assertIn("hz_to_midi", expressive_md)

        theory_md = get_topic_content("theory")
        self.assertIn("[f0 * n for n in range(1, 17)]", theory_md)
        self.assertIn("Western Modes, Modernist & World Scales", theory_md)
        self.assertLess(theory_md.index("Western Diatonic"), theory_md.index("Indian Ragas"))

        sounddesign_md = get_topic_content("sounddesign")
        self.assertIn('fx("level", amp=', sounddesign_md)

    def test_report_fields_documented_in_guide(self):
        """QUICKFIXES #11 & Priority 4: max_amp_arg and per-section density/stacking fields are documented."""
        from monochord.guide import get_topic_content

        self.assertIn("max_amp_arg", self.guide_text)
        self.assertIn("max_polyphony", self.guide_text)
        self.assertIn("mean_polyphony", self.guide_text)
        self.assertIn("max_onsets_10ms", self.guide_text)

        expressive_md = get_topic_content("expressive")
        self.assertIn("max_onsets_10ms", expressive_md)
        self.assertNotIn("play_human_chord", expressive_md)
        self.assertIn("with groove(jitter=0.02, humanize_amp=0.08, humanize_cents=4):", expressive_md)
        self.assertIn("groove(jitter=", expressive_md)

        suite_md = get_topic_content("suite")
        self.assertIn("theme", suite_md)

    def test_sounds_guide_per_synth_kwargs_idiom(self):
        """QUICKFIXES #22: guides/sounds.md documents the per-synth kwargs dict idiom for helpers."""
        from monochord.guide import get_topic_content

        sounds_md = get_topic_content("sounds")
        self.assertIn("PATCHES", sounds_md)
        self.assertIn("**PATCHES.get(synth, {})", sounds_md)

    def test_callable_params_documented_as_onset_beat(self):
        """QUICKFIXES #5: play, play_hz, sample, sample_instrument and monochord api state callables are evaluated at the note's onset beat."""
        import monochord
        from monochord.api_spec import format_api

        phrase = "evaluated at the note's onset beat"
        for fn_name in ("play", "play_hz", "sample", "sample_instrument"):
            fn = getattr(monochord, fn_name)
            doc = fn.__doc__ or ""
            self.assertIn(phrase, doc, f"{fn_name} docstring missing {phrase!r}")
            self.assertNotIn("callable automation", doc.lower(), f"{fn_name} docstring still says 'callable automation'")

            sym_spec = build_api_spec(name=fn_name)
            self.assertIn(phrase, sym_spec.get("summary", ""), f"monochord api --name {fn_name} summary missing {phrase!r}")
            self.assertIn(phrase, sym_spec.get("docstring", ""), f"monochord api --name {fn_name} docstring missing {phrase!r}")
            self.assertIn(phrase, format_api(sym_spec), f"monochord api --name {fn_name} --text missing {phrase!r}")

        units_values = " ".join(self.spec.get("units", {}).values())
        self.assertIn(phrase, units_values, f"monochord api units missing {phrase!r}")

    def test_sounddesign_module_retired_and_guide_recipes_pass_audio_check(self):
        """Priority 4.2: monochord.sounddesign is retired from agent_guide.md and replaced by play()/play_hz() recipes in guides/sounddesign.md."""
        from monochord.guide import get_topic_content

        self.assertIn("`play()` and `sample()` don't advance time", self.guide_text)
        self.assertNotIn("monochord.sounddesign", self.guide_text)
        self.assertNotIn("sub_drop", self.guide_text)
        self.assertNotIn("riser()", self.guide_text)

        sounddesign_md = get_topic_content("sounddesign")
        self.assertNotIn("monochord.sounddesign", sounddesign_md)
        self.assertIn("play_hz([(0, 110), (2, 32)]", sounddesign_md)
        self.assertIn('synth="pink_noise"', sounddesign_md)

        sd_blocks = re.findall(r"```python\n(.*?)```", sounddesign_md, re.DOTALL)
        for idx, block in enumerate(sd_blocks, start=1):
            with self.subTest(block_index=idx):
                rep = self._check_code_audio(block)
                self.assertTrue(rep.get("ok"), f"sounddesign.md block {idx} failed check --audio: {rep.get('errors')}")
                self.assertEqual(rep.get("warnings"), [], f"sounddesign.md block {idx} emitted warnings: {rep.get('warnings')}")

    def test_suite_guide_palette_recipes_accept_overrides(self):
        """QUICKFIXES #6: guides/suite.md palette recipes allow overriding default synth kwargs."""
        from monochord.guide import get_topic_content

        suite_md = get_topic_content("suite")
        blocks = re.findall(r"```python\n(.*?)```", suite_md, re.DOTALL)
        palette_blocks = [b for b in blocks if b.lstrip().startswith("# palette.py")]
        self.assertEqual(len(palette_blocks), 1, "Expected one # palette.py block in guides/suite.md")

        ns = {}
        exec(palette_blocks[0], ns)
        self.assertIn("play_solo_reed", ns)
        self.assertIn("play_warm_pad", ns)

        prev_session = api.set_session(api.Session())
        prev_dry = api.set_dry_run(True)
        try:
            with api.run_track(None, play_after=False):
                ns["play_solo_reed"](
                    "D4",
                    dur=0.5,
                    vibrato_rate=0,
                    vibrato_depth=0.0,
                    cutoff=1200,
                    release=0.4,
                    body="horn",
                )
                ns["play_warm_pad"](
                    ["D3", "F3", "A3"],
                    dur=2.0,
                    cutoff=800,
                    detune=14.0,
                    attack=0.4,
                    release=0.8,
                )
        finally:
            api.set_dry_run(*prev_dry)
            api.set_session(prev_session)

    def test_guides_cutoff_rules_and_wrapped_recipes_do_not_warn(self):
        """QUICKFIXES #7: guides/sounds.md and guides/expressive.md agree with the cutoff warning rule and never warn when wrapped."""
        from monochord.audition import RECIPE_ITEMS, format_recipe_guide_entry
        from monochord.guide import get_topic_content

        sounds_md = get_topic_content("sounds")
        expressive_md = get_topic_content("expressive")
        sounddesign_md = get_topic_content("sounddesign")

        # 1. Both sounds.md and expressive.md must state the cutoff unit rule (< 135 MIDI, >= 135 Hz, "110hz")
        # and the warning rule (play()/sample() MIDI cutoffs < 135 do not warn; fx cutoff in 20-135 warns).
        for name, md in (
            ("sounds.md", sounds_md),
            ("expressive.md", expressive_md),
            ("sounddesign.md", sounddesign_md),
            ("agent_guide.md", self.guide_text),
        ):
            self.assertIn("135", md, f"{name} must state the < 135 MIDI / >= 135 Hz cutoff rule")
            self.assertIn("110hz", md, f"{name} must mention explicit Hz string cutoffs like '110hz'")
            self.assertIn("20–135", md, f"{name} must state when the 20–135 ambiguous fx cutoff warning triggers")

        # 2. Wrapping every recipe from sounds.md and expressive.md in palette.py helper functions
        # (> 8 lines before play(), matching how suite orchestrators build palette.py) must produce zero warnings.
        helper_defs = [
            "from monochord import *",
            "# palette.py helper wrappers with > 8 lines before play()",
            "# line 3",
            "# line 4",
            "# line 5",
            "# line 6",
            "# line 7",
            "# line 8",
            "# line 9",
        ]
        call_lines = []
        for idx, item in enumerate(RECIPE_ITEMS):
            fn_name = f"recipe_{idx}_{item.id}"
            helper_defs.append(f"def {fn_name}():")
            for line in format_recipe_guide_entry(item).splitlines():
                helper_defs.append(f"    {line}")
            call_lines.append(f"    {fn_name}()")

        # Also include the expressive.md cutoff examples (play_glide, delayed vibrato, Voice with cutoff=90)
        helper_defs.extend([
            "def expressive_glide():",
            "    play('D4', target_note='A4', slide_dur=0.6, release=0.5, synth='saw', cutoff=78, amp=0.4)",
            "    sleep(0.5)",
            "def expressive_vibrato():",
            "    play('E4', synth='tri', attack=0.06, sustain=0.2, release=0.3, detune_cents=-12,",
            "         vibrato_rate=5.0, vibrato_depth=0.3, vibrato_delay=0.1, vibrato_onset=0.1, cutoff=88, amp=0.4)",
            "    sleep(0.5)",
            "def expressive_voice_hz():",
            "    solo = Voice('solo', synth='tri', amp=0.4, attack=0.03, cutoff=90)",
            "    f0 = 220.0",
            "    for ratio in [1.0, 9/8]:",
            "        solo.play(hz_to_midi(f0 * ratio), dur=0.25, legato=0.95)",
        ])
        call_lines.extend([
            "    expressive_glide()",
            "    expressive_vibrato()",
            "    expressive_voice_hz()",
        ])

        scratch = tempfile.mkdtemp()
        try:
            palette_path = os.path.join(scratch, "palette.py")
            with open(palette_path, "w", encoding="utf-8") as pf:
                pf.write("\n".join(helper_defs) + "\n")

            mvt_dir = os.path.join(scratch, "mvt1")
            os.makedirs(mvt_dir, exist_ok=True)
            song_path = os.path.join(mvt_dir, "song.py")
            song_code = (
                "from monochord import *\n"
                "from palette import *\n"
                "with run_track(None, play_after=False):\n"
                + "\n".join(call_lines)
                + "\n"
            )
            with open(song_path, "w", encoding="utf-8") as sf:
                sf.write(song_code)

            report = check_script(song_path)
            self.assertTrue(report.get("ok"), f"Wrapped recipes failed check: {report.get('errors')}")
            cutoff_warnings = [w for w in report.get("warnings", []) if "20–135" in w or "cutoff" in w]
            self.assertEqual(cutoff_warnings, [], f"Wrapped guide recipes emitted cutoff warnings: {cutoff_warnings}")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def test_suite_guide_gaps_quickfix_8(self):
        """QUICKFIXES #8: guides/suite.md documents path resolution, tail='fade' duration, per-note send= override, and microtonal MIDI channel rotation."""
        from monochord.guide import get_topic_content

        suite_md = get_topic_content("suite")

        # 1. run_track() paths resolve relative to the script's folder while CLI -o/--stems resolve relative to the cwd
        self.assertIn("relative to the script's folder", suite_md)
        self.assertIn("-o", suite_md)
        self.assertIn("--stems", suite_md)
        self.assertIn("cwd", suite_md)

        # 2. tail="fade" fades over min(1.5 s, 25 % of the track)
        self.assertIn("min(1.5 s, 25 % of the track)", suite_md)

        # 3. a per-note send= overrides the enclosing bus(send=)
        self.assertIn("send=", suite_md)
        self.assertIn("overrides the enclosing `bus(", suite_md)

        # 4. microtonal MIDI already rotates channels per pitch bend (no mpe=True needed)
        self.assertIn("rotates channels per pitch bend", suite_md)
        self.assertIn("mpe=True", suite_md)

    def test_suite_guide_sample_dir_pattern_quickfix_3(self):
        """QUICKFIXES #3: guides/suite.md documents passing an absolute path via __file__ or calling use_sample_dir() inside run_track."""
        from monochord.guide import get_topic_content

        suite_md = get_topic_content("suite")
        self.assertIn("os.path.join(os.path.dirname(__file__), 'samples')", suite_md)
        self.assertIn("use_sample_dir()", suite_md)
        self.assertNotIn("add_sample_dir()", suite_md)
        self.assertIn("run_track", suite_md)

    def test_additive_ratios_and_inharmonicity_double_stretch_documented(self):
        """QUICKFIXES #4: ratios and inharmonicity docstrings and monochord api explain double-stretching."""
        from monochord.api_spec import format_api
        from monochord.backend.native import oscillators
        from monochord.guide import get_topic_content

        # 1. monochord api --name additive (JSON params, docstring, and --text output)
        additive_spec = build_api_spec(name="additive")
        params_by_name = {p["name"]: p for p in additive_spec.get("params", [])}
        self.assertIn("ratios", params_by_name)
        self.assertIn("inharmonicity", params_by_name)

        for param_name in ("ratios", "inharmonicity"):
            note = params_by_name[param_name].get("note", "")
            self.assertIn("sqrt(1 +", note, f"monochord api additive param {param_name!r} note missing formula")
            self.assertIn("twice", note, f"monochord api additive param {param_name!r} note missing double-stretch warning")

        self.assertIn("sqrt(1 +", additive_spec.get("docstring", ""))
        self.assertIn("twice", additive_spec.get("docstring", ""))

        additive_text = format_api(additive_spec)
        self.assertIn("sqrt(1 +", additive_text)
        self.assertIn("twice", additive_text)

        # 2. monochord api units table
        units_values = " ".join(self.spec.get("units", {}).values())
        self.assertIn("sqrt(1 +", units_values)
        self.assertIn("twice", units_values)

        # 3. Docstrings in oscillators.py and dsl/notes.py, plus guides/sounds.md
        for doc_name, doc in (
            ("Oscillator", oscillators.Oscillator.__doc__ or ""),
            ("_parse_additive_ratios", oscillators._parse_additive_ratios.__doc__ or ""),
            ("play", api.play.__doc__ or ""),
            ("play_hz", api.play_hz.__doc__ or ""),
            ("sounds.md", get_topic_content("sounds")),
        ):
            self.assertIn("sqrt(1 +", doc, f"{doc_name} missing inharmonicity stretch formula")
            self.assertIn("twice", doc, f"{doc_name} missing double-stretch warning for measured ratios + inharmonicity")

    def test_high_passed_send_bus_recipe_quickfix_13(self):
        """QUICKFIXES #13: guides/sounddesign.md documents high-passed send bus for reverb/echo."""
        from monochord.guide import get_topic_content

        sounddesign_md = get_topic_content("sounddesign")
        self.assertIn(
            'bus("hall", fx=[fx("hpf", cutoff="180hz"), fx("reverb", room=0.85, mix=1.0)], send=0.22)',
            sounddesign_md,
        )
        self.assertIn("sub-200 Hz", sounddesign_md)
        self.assertIn('with fx("hpf"):', sounddesign_md)

    def test_groove_jitter_tempo_scaling_quickfix_14(self):
        """QUICKFIXES #14: guides/groove.md documents tempo-scaled jitter guidance (±10–20 ms, bpm / 6000 … bpm / 3000)."""
        from monochord.guide import get_topic_content

        groove_md = get_topic_content("groove")
        self.assertIn("±10–20 ms", groove_md)
        self.assertIn("bpm / 6000", groove_md)
        self.assertIn("bpm / 3000", groove_md)

    def test_quickfix_12_doc_errors_in_agent_guide_and_guides(self):
        """QUICKFIXES #12: 7 doc fixes across agent_guide.md, guides/sounddesign.md, and compressor/sidechain docstrings."""
        from monochord.api_spec import format_api
        from monochord.backend.native.fx import CompressorFX, SidechainFX
        from monochord.guide import get_topic_content

        sounddesign_md = get_topic_content("sounddesign")

        # 1. agent_guide.md: bars(N) / use_time_signature(6) is 6/4 (6.0), 6/8 needs (6, 8) (3.0)
        self.assertNotIn("`bars(N)` uses `use_time_signature(6)`.", self.guide_text)
        self.assertIn("6/4", self.guide_text)
        self.assertIn("use_time_signature(6, 8)", self.guide_text)

        # 2. agent_guide.md & api_spec.py: default amp is 0.8 (matching Session().default_amp)
        self.assertEqual(api.Session().default_amp, 0.8)
        self.assertIn("| `amp` | `0.8` |", self.guide_text)
        sine_spec = build_api_spec(name="sine")
        amp_param = next(p for p in sine_spec["params"] if p["name"] == "amp")
        self.assertEqual(amp_param["default"], 0.8)

        # 3. guides/sounddesign.md: soft limiter knee at 0.8 (-1.9 dBFS) with tanh ceiling approaching 1.0 (0 dBFS)
        self.assertNotIn("-0.9 dBFS", sounddesign_md)
        self.assertIn("-1.9 dBFS", sounddesign_md)
        self.assertIn("0.8", sounddesign_md)
        self.assertIn("tanh", sounddesign_md)

        # 4. guides/sounddesign.md & sidechain docstring: no false claim that unmatched trigger falls back to LFO
        self.assertNotIn("falls back to a periodic pumping LFO", sounddesign_md)
        sc_doc = (SidechainFX.__doc__ or "") + "\n" + (api.fx.__doc__ or "")
        self.assertNotIn("if no trigger events occur", sc_doc)
        self.assertIn("trigger=None", sc_doc)

        # 5. guides/sounddesign.md: only send buses get a dedicated stem_{bus}.wav file (not insert sub-buses)
        self.assertNotIn("Sub-bus audio is rendered into dedicated stem files", sounddesign_md)
        self.assertIn("send > 0", sounddesign_md)
        self.assertIn("stem_<bus>.wav", sounddesign_md)

        # 6. agent_guide.md, guides/sounddesign.md & api_spec: gain_reduction_db covers compressors only, not master limiter
        self.assertIn("compressor", self.guide_text.split("## Reading the report", 1)[1].lower())
        self.assertIn("not the master limiter", self.guide_text.split("## Reading the report", 1)[1].lower())
        self.assertIn("not the master", sounddesign_md.lower())
        self.assertIn("not the master", self.spec["units"]["gain_reduction_db"].lower())

        # 7. fx("compressor", limit=True) ignores ratio & run_track(gain_db=) applies after top-level FX
        comp_spec = build_api_spec(name="compressor")
        for doc_name, text in (
            ("CompressorFX", CompressorFX.__doc__ or ""),
            ("fx", api.fx.__doc__ or ""),
            ("monochord api compressor", comp_spec.get("docstring", "")),
            ("monochord api --text compressor", format_api(comp_spec)),
            ("sounddesign.md", sounddesign_md),
        ):
            self.assertIn("ignores `ratio`" if "`" in text else "ignores ratio", text, f"{doc_name} missing limit=True ignores ratio note")
            self.assertIn("gain_db", text, f"{doc_name} missing run_track(gain_db=...) ordering note")

    def test_quickfix_13_dynamics_thread_scoping_docs(self):
        """QUICKFIXES #13: crescendo, decrescendo/diminuendo, dynamics docstrings and expressive.md state per-thread scoping and recipe to reach every thread."""
        import monochord
        from monochord.api_spec import format_api
        from monochord.guide import get_topic_content

        expressive_md = get_topic_content("expressive")
        self.assertIn("threads defined **before**", expressive_md)
        self.assertIn("unaffected", expressive_md)
        self.assertIn("Reaching every thread", expressive_md)
        self.assertIn('with bus("mix", amp=', expressive_md)
        self.assertIn("use_dynamics(", expressive_md)

        for sym_name in ("crescendo", "decrescendo", "dynamics"):
            spec = build_api_spec(name=sym_name)
            for field in ("summary", "docstring"):
                text = spec.get(field, "")
                self.assertIn("threads defined before the block", text, f"{sym_name} {field} missing before-block scoping note")
                self.assertIn("unaffected", text, f"{sym_name} {field} missing 'unaffected'")
                self.assertIn("use_dynamics", text, f"{sym_name} {field} missing use_dynamics recipe")
                self.assertIn('bus("mix", amp=', text, f"{sym_name} {field} missing bus amp recipe")
            text_out = format_api(spec)
            self.assertIn("threads defined before the block", text_out)
            self.assertIn("unaffected", text_out)

        use_dyn_spec = build_api_spec(name="use_dynamics")
        self.assertIn("before `@in_thread` definitions", use_dyn_spec.get("summary", ""))
        self.assertIn("unaffected", use_dyn_spec.get("summary", ""))
        self.assertIn("threads defined before the block are unaffected", self.spec["units"]["dynamics"])

    def test_quickfix_14_sample_instrument_defaults_docs(self):
        """QUICKFIXES #14: sample_instrument docstring, monochord api, and guide sounds document velocity=None, normalize=True/False, and loop=None/False defaults."""
        import monochord
        from monochord.api_spec import format_api
        from monochord.guide import get_topic_content

        doc = monochord.sample_instrument.__doc__ or ""
        spec = build_api_spec(name="sample_instrument")
        api_text = format_api(spec)
        sounds_md = get_topic_content("sounds")

        for source_name, text in (
            ("sample_instrument.__doc__", doc),
            ("monochord api docstring", spec.get("docstring", "")),
            ("monochord api --text", api_text),
            ("monochord guide sounds", sounds_md),
        ):
            # 1. velocity=None derives layer from amp, amp < 0.35 never reaches mf/f, pass velocity= explicitly
            self.assertIn("velocity=None", text, f"{source_name} missing velocity=None")
            self.assertIn("0.35", text, f"{source_name} missing amp < 0.35 threshold")
            self.assertIn("mf", text, f"{source_name} missing mf/f note")
            self.assertIn("velocity=", text, f"{source_name} missing explicit velocity= advice")

            # 2. normalize=True normalizes each folder on its own; use normalize=False across folders
            self.assertIn("normalize=True", text, f"{source_name} missing normalize=True")
            self.assertIn("each folder on its own", text, f"{source_name} missing per-folder normalization warning")
            self.assertIn("normalize=False", text, f"{source_name} missing normalize=False recommendation")

            # 3. loop=None means loop=True (loops decaying tail of unlooped one-shot); use loop=False for piano, plucks, percussion
            self.assertIn("loop=None", text, f"{source_name} missing loop=None")
            self.assertIn("loop=True", text, f"{source_name} missing loop=True")
            self.assertIn("loop=False", text, f"{source_name} missing loop=False")
            self.assertIn("piano", text.lower(), f"{source_name} missing piano")
            self.assertIn("plucks", text.lower(), f"{source_name} missing plucks")
            self.assertIn("percussion", text.lower(), f"{source_name} missing percussion")

        # Each default caveat is stated once in the docstring and once in `monochord api --name sample_instrument`,
        # and the top summary stays concise.
        summary = spec.get("summary", "")
        self.assertLess(len(summary), 400, f"sample_instrument summary is too long ({len(summary)} chars)")
        self.assertEqual(doc.count("each folder on its own"), 1)
        self.assertEqual(doc.count("una-corda"), 1)
        self.assertEqual(doc.count("amp < 0.35"), 1)
        self.assertEqual(doc.count("decaying tail of an unlooped one-shot"), 1)
        self.assertEqual(api_text.count("each folder on its own"), 1)
        self.assertEqual(api_text.count("amp < 0.35"), 1)
        self.assertEqual(api_text.count("decaying tail of an unlooped one-shot"), 1)

        params_by_name = {p["name"]: p for p in spec.get("params", [])}
        self.assertIn("0.35", params_by_name["velocity"].get("note", ""))
        self.assertIn("each folder on its own", params_by_name["normalize"].get("note", ""))
        self.assertIn("normalize=False", params_by_name["normalize"].get("note", ""))
        self.assertIn("loop=False", params_by_name["loop"].get("note", ""))
        self.assertIn("loop=False", spec.get("example", ""))

    def test_quickfix_15_bus_and_tempo_map_beat_coordinates_docs(self):
        """QUICKFIXES #15: bus(amp=[(beat, v)]) and tempo_map/use_tempo_map docstrings, monochord api, and expressive.md state what beats are relative to."""
        import monochord
        from monochord.api_spec import format_api
        from monochord.guide import get_topic_content
        from monochord import bus

        expressive_md = get_topic_content("expressive")

        # 1. bus(amp=[(beat, v)]) documented as relative to the bus block's entry beat
        bus_doc = bus.__doc__ or ""
        bus_spec = build_api_spec(name="bus")
        bus_api_text = format_api(bus_spec)
        for source_name, text in (
            ("bus.__doc__", bus_doc),
            ("monochord api --name bus summary", bus_spec.get("summary", "")),
            ("monochord api --name bus --text", bus_api_text),
            ("monochord guide expressive", expressive_md),
        ):
            self.assertIn("entry beat", text, f"{source_name} missing 'entry beat' rule for bus(amp=...)")
            self.assertIn("16.01", text, f"{source_name} missing concrete beat-8 -> timeline-beat-16.01 example")

        bus_params = {p["name"]: p for p in bus_spec.get("params", [])}
        self.assertIn("entry beat", bus_params["amp"].get("note", ""))
        self.assertIn("entry beat", self.spec["units"].get("bus(amp=[(beat, v), ...])", ""))

        # 2. tempo_map and use_tempo_map documented as relative to block entry / call beat when starting at 0 (and absolute when first beat > 0)
        for sym_name, fn_obj in (("tempo_map", monochord.tempo_map), ("use_tempo_map", monochord.use_tempo_map)):
            fn_doc = fn_obj.__doc__ or ""
            fn_spec = build_api_spec(name=sym_name)
            fn_api_text = format_api(fn_spec)
            for source_name, text in (
                (f"{sym_name}.__doc__", fn_doc),
                (f"monochord api --name {sym_name} summary", fn_spec.get("summary", "")),
                (f"monochord api --name {sym_name} --text", fn_api_text),
            ):
                self.assertIn("relative to", text, f"{source_name} missing 'relative to'")
                self.assertIn("absolute timeline beats", text, f"{source_name} missing 'absolute timeline beats'")
            fn_params = {p["name"]: p for p in fn_spec.get("params", [])}
            self.assertIn("relative to", fn_params["points_or_map"].get("note", ""))

        self.assertIn("relative to the `with tempo_map(...):` block's entry beat", expressive_md)
        self.assertIn("absolute timeline beats", expressive_md)
        self.assertIn(
            "relative to the with tempo_map(...): block's entry beat",
            self.spec["units"].get("tempo_map / use_tempo_map points", ""),
        )

    def test_quickfix_20_report_top_level_keys_and_warnings_aggregation_docs(self):
        """QUICKFIXES #20: agent_guide.md 'Reading the report' documents top-level keys (`tracks`, not `results`) and that top-level `warnings` already contains `tracks[*].warnings`."""
        report_section = self.guide_text.split("## Reading the report", 1)[1]
        for key in ("ok", "tracks", "warnings", "info", "errors", "stdout", "script", "estimated_render_seconds"):
            self.assertIn(f"`{key}`", report_section)
        self.assertIn("not `results`", report_section)
        self.assertIn("`tracks[*].warnings`", report_section)
        self.assertIn("already contains every `tracks[*].warnings`", report_section)
        self.assertIn("don't concatenate", report_section)

    def test_groove_guide_blocks_verbatim_under_limiter(self):
        """Lead 1 (clockwork): groove.md blocks pasted verbatim have pre_limiter_peak <= 1.0 and zero warnings."""
        from monochord.guide import get_topic_content

        groove_md = get_topic_content("groove")
        blocks = re.findall(r"```python\n(.*?)```", groove_md, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 2)

        combined_lines = [
            "from monochord import *",
            'with run_track("render/r2.wav", play_after=False, midi="render/r2.mid"):',
        ]
        for b in blocks:
            for line in b.splitlines():
                combined_lines.append("    " + line)

        cwd = os.getcwd()
        scratch = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(scratch, "render"), exist_ok=True)
            script_path = os.path.join(scratch, "r2_groove_guide_verbatim.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write("\n".join(combined_lines) + "\n")
            os.chdir(scratch)
            report = check_script(script_path, analyze_audio=True)
            self.assertTrue(report.get("ok"), f"groove.md verbatim failed: {report.get('errors')}")
            self.assertEqual(report.get("warnings"), [], f"groove.md verbatim emitted warnings: {report.get('warnings')}")
            track = report["tracks"][0]
            self.assertLessEqual(
                track.get("pre_limiter_peak", 0.0),
                1.0,
                f"groove.md verbatim exceeded limiter ceiling: pre_limiter_peak={track.get('pre_limiter_peak')}",
            )
        finally:
            os.chdir(cwd)
            shutil.rmtree(scratch, ignore_errors=True)

    def test_midi_guide_sample_instrument_recipe(self):
        """Priority 1.3: `monochord guide midi` documents the `read_midi` + `sample_instrument` loop recipe, and `play_midi` points to it."""
        import struct
        import wave
        from monochord.api_spec import format_api
        from monochord.core.midi import _encode_track_events, _encode_vlq, write_midi
        from monochord.guide import get_topic_content

        midi_md = get_topic_content("midi")
        self.assertIn("sample_instrument", midi_md)
        self.assertIn("read_midi", midi_md)
        self.assertIn("use_bpm(60)", midi_md)
        self.assertIn("velocity=n.velocity", midi_md)
        self.assertIn("loop=False", midi_md)

        play_midi_doc = api.play_midi.__doc__ or ""
        self.assertIn("sample_instrument", play_midi_doc)
        self.assertIn("monochord guide midi", play_midi_doc)
        pm_spec = build_api_spec(name="play_midi")
        self.assertIn("sample_instrument", pm_spec.get("summary", ""))
        self.assertIn("monochord guide midi", format_api(pm_spec))

        blocks = re.findall(r"```python\n(.*?)```", midi_md, re.DOTALL)
        sampler_blocks = [b for b in blocks if "sample_instrument" in b]
        self.assertEqual(len(sampler_blocks), 1)
        recipe_code = sampler_blocks[0]

        cwd = os.getcwd()
        scratch = tempfile.mkdtemp()
        try:
            piano_dir = os.path.join(scratch, "samples", "piano")
            os.makedirs(piano_dir, exist_ok=True)
            for layer, val in (("p", 2000), ("f", 6000)):
                with wave.open(os.path.join(piano_dir, f"C4_{layer}.wav"), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(44100)
                    wf.writeframes(struct.pack("<" + "h" * 8820, *([val, -val] * 4410)))

            # Build a MIDI file with a tempo change (120 BPM -> 60 BPM at beat 1) and CC64 sustain pedal
            midi_dir = os.path.join(scratch, "midi")
            os.makedirs(midi_dir, exist_ok=True)
            mid_path = os.path.join(midi_dir, "performance.mid")
            # Beat 0..1 at 120 BPM (0.5s): note 60 vel 45 key-up at beat 0.5, held by CC64 until beat 1.0 (0.5s duration)
            # Beat 1..2 at 60 BPM (1.0s): note 62 vel 115 from beat 1.0 to 2.0 (1.0s duration, ending at t=1.5s)
            div = 480
            us_120 = 500000
            us_60 = 1000000
            raw_events = [
                (0, 0, bytes([0xFF, 0x51, 0x03, (us_120 >> 16) & 0xFF, (us_120 >> 8) & 0xFF, us_120 & 0xFF])),
                (0, 1, bytes([0xB0, 64, 127])),          # CC64 pedal down at beat 0
                (0, 2, bytes([0x90, 60, 45])),           # C4 vel 45 on at beat 0 (t=0.0s)
                (div // 2, 1, bytes([0x80, 60, 0])),     # C4 key-up at beat 0.5 (held by pedal)
                (div, 1, bytes([0xB0, 64, 0])),          # CC64 pedal up at beat 1.0 (t=0.5s)
                (div, 2, bytes([0xFF, 0x51, 0x03, (us_60 >> 16) & 0xFF, (us_60 >> 8) & 0xFF, us_60 & 0xFF])),
                (div, 3, bytes([0x90, 62, 115])),        # D4 vel 115 on at beat 1.0 (t=0.5s)
                (2 * div, 1, bytes([0x80, 62, 0])),      # D4 off at beat 2.0 (t=1.5s)
            ]
            trk_chunk = _encode_track_events(raw_events)
            header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, div)
            with open(mid_path, "wb") as mf:
                mf.write(header + trk_chunk)

            os.chdir(scratch)
            prev_session = api.set_session(api.Session())
            prev_dry = api.set_dry_run(True)
            try:
                ns = {}
                exec("from monochord import *\n" + recipe_code, ns)
                sess = api.get_session()
                evs = sess.backend.sample_events
                self.assertEqual(len(evs), 2)
                # Note 1: starts at 0.0s, pedal-extended sustain = 0.5s, velocity 45 -> C4_p.wav, loop=False
                self.assertAlmostEqual(evs[0].start_time, 0.0, places=3)
                self.assertAlmostEqual(evs[0].sustain, 0.5, places=3)
                self.assertAlmostEqual(evs[0].release, 0.35, places=3)
                self.assertFalse(evs[0].loop)
                self.assertTrue(evs[0].sample_path.endswith("C4_p.wav"))
                # Note 2: starts at 0.5s, ritardando 60 BPM sustain = 1.0s, velocity 115 -> C4_f.wav, loop=False
                self.assertAlmostEqual(evs[1].start_time, 0.5, places=3)
                self.assertAlmostEqual(evs[1].sustain, 1.0, places=3)
                self.assertAlmostEqual(evs[1].release, 0.35, places=3)
                self.assertFalse(evs[1].loop)
                self.assertTrue(evs[1].sample_path.endswith("C4_f.wav"))
                # Clock advanced to m.duration_seconds (1.5s)
                self.assertAlmostEqual(sess.clock.logical_seconds, 1.5, places=3)
            finally:
                api.set_dry_run(*prev_dry)
                api.set_session(prev_session)
        finally:
            os.chdir(cwd)
            shutil.rmtree(scratch, ignore_errors=True)

    def test_expressive_rubato_seconds_and_pedal_span_recipes(self):
        """Priority 2.3: expressive.md documents clock.seconds_to_beat envelope recipe and <= 5-line damper pedal-span recipe; sampling/sounds guide documents crossfade and release samples."""
        from monochord.guide import get_topic_content

        expressive_md = get_topic_content("expressive")
        sounds_md = get_topic_content("sounds")
        sampling_md = get_topic_content("sampling")
        self.assertEqual(sounds_md, sampling_md)

        # Sampling / sounds guide documents equal-power crossfade, velocity=None default, and release samples
        self.assertIn("equal-power crossfade", sounds_md)
        self.assertIn("velocity=None", sounds_md)
        self.assertIn("release_folder", sounds_md)
        self.assertIn("release_amp", sounds_md)

        # 1. Fixed-second envelope stage under extreme rubato recipe in expressive.md
        self.assertIn("clock.seconds_to_beat", expressive_md)
        self.assertIn("clock.beat_to_seconds", expressive_md)
        blocks = re.findall(r"```python\n(.*?)```", expressive_md, re.DOTALL)
        rubato_blocks = [b for b in blocks if "seconds_to_beat" in b]
        self.assertEqual(len(rubato_blocks), 1)

        prev_session = api.set_session(api.Session())
        prev_dry = api.set_dry_run(True)
        try:
            ns = {}
            exec("from monochord import *\n" + rubato_blocks[0], ns)
            evs = api.get_session().backend.events
            self.assertEqual(len(evs), 4)
            # Every note has an exact 15 ms (0.015s) physical attack despite BPM dropping from 120 to 30
            for ev in evs:
                self.assertAlmostEqual(ev.attack, 0.015, places=5)
            # And sustain in seconds stretches as tempo slows down
            self.assertGreater(evs[-1].sustain, evs[0].sustain * 1.5)
        finally:
            api.set_dry_run(*prev_dry)
            api.set_session(prev_session)

        # 2. Damper pedal-span recipe in expressive.md (<= 5 lines)
        self.assertIn("pedal_sustain", expressive_md)
        pedal_blocks = [b for b in blocks if "pedal_sustain" in b]
        self.assertEqual(len(pedal_blocks), 1)
        pedal_lines = [ln for ln in pedal_blocks[0].strip().splitlines() if ln.strip()]
        self.assertLessEqual(len(pedal_lines), 5, f"Pedal recipe exceeds 5 lines ({len(pedal_lines)}): {pedal_lines}")

        prev_session = api.set_session(api.Session())
        prev_dry = api.set_dry_run(True)
        try:
            ns = {}
            exec("from monochord import *\n" + pedal_blocks[0], ns)
            evs = api.get_session().backend.events
            self.assertEqual(len(evs), 8)
            # First 4 notes (onset 0.0, 0.5, 1.0, 1.5s at 120 BPM -> 0.0, 0.25, 0.5, 0.75s) all hold until beat 2.0 (t=1.0s)
            for ev in evs[:4]:
                self.assertAlmostEqual(ev.start_time + ev.sustain, 1.0, places=5)
            # Next 4 notes (beats 2.0..3.5) all hold until beat 4.0 (t=2.0s)
            for ev in evs[4:]:
                self.assertAlmostEqual(ev.start_time + ev.sustain, 2.0, places=5)
        finally:
            api.set_dry_run(*prev_dry)
            api.set_session(prev_session)

    def test_priority_3_2_filter_slope_and_res_q_docs(self):
        """Priority 3.2: FilterFX, fx, monochord api (--name lpf/hpf/bpf, units), and guide sounddesign document slope=12|24 and res=0 -> Q = 1.0 (+1.25 dB peak)."""
        from monochord.api_spec import format_api
        from monochord.backend.native.fx import FilterFX
        from monochord.guide import get_topic_content

        sounddesign_md = get_topic_content("sounddesign")
        fx_spec = build_api_spec(name="fx")
        lpf_spec = build_api_spec(name="lpf")
        hpf_spec = build_api_spec(name="hpf")
        bpf_spec = build_api_spec(name="bpf")

        for label, text in (
            ("FilterFX.__doc__", FilterFX.__doc__ or ""),
            ("fx.__doc__", api.fx.__doc__ or ""),
            ("monochord api --name fx docstring", fx_spec.get("docstring", "")),
            ("monochord api --name lpf --text", format_api(lpf_spec)),
            ("monochord api --name hpf --text", format_api(hpf_spec)),
            ("monochord api units", self.spec["units"].get("res / slope (lpf, hpf, bpf)", "")),
            ("monochord guide sounddesign", sounddesign_md),
        ):
            self.assertIn("Q = 1.0", text, f"{label} missing res=0 -> Q = 1.0 note")
            self.assertIn("+1.25 dB", text, f"{label} missing +1.25 dB peak note")
            self.assertIn("never flat", text, f"{label} missing 'never flat' note")
            self.assertIn("slope=24", text, f"{label} missing slope=24")
            self.assertIn("Butterworth", text, f"{label} missing Butterworth note")
            self.assertIn("0.54", text, f"{label} missing Q1 = 0.54")
            self.assertIn("1.31", text, f"{label} missing Q2 = 1.31")
            self.assertIn("-3 dB", text, f"{label} missing -3 dB at cutoff")
            self.assertIn("-24 dB/oct", text, f"{label} missing -24 dB/oct rolloff")

        bpf_text = format_api(bpf_spec)
        self.assertIn("only slope=12 is supported for bpf", bpf_text)

    def test_priority_7_2_edit_local_humanize_docs_and_release_notes(self):
        """Priority 7.2: groove.md, expressive.md, docstrings and monochord api document edit-local humanize seeding and within-version byte-identity."""
        from monochord.core.groove import Groove
        from monochord.guide import get_topic_content

        groove_md = get_topic_content("groove")
        expressive_md = get_topic_content("expressive")
        groove_spec = build_api_spec(name="groove")
        use_groove_spec = build_api_spec(name="use_groove")
        in_thread_spec = build_api_spec(name="in_thread")

        for label, text in (
            ("monochord guide groove", groove_md),
            ("monochord guide expressive", expressive_md),
            ("Groove.__doc__", Groove.__doc__ or ""),
            ("groove.__doc__", api.groove.__doc__ or ""),
            ("use_groove.__doc__", api.use_groove.__doc__ or ""),
            ("monochord api --name groove", groove_spec.get("docstring", "")),
            ("monochord api --name use_groove", use_groove_spec.get("docstring", "")),
        ):
            self.assertIn("edit-local", text, f"{label} missing 'edit-local'")
            self.assertIn("sequential", text, f"{label} missing 'sequential' RNG distinction")
            self.assertIn("within a version", text, f"{label} missing 'within a version' byte-identity note")

        self.assertIn("spawn beat", groove_md)
        self.assertIn("spawn beat", in_thread_spec.get("docstring", ""))
        for unit_key in ("jitter", "humanize_amp", "humanize_cents"):
            self.assertIn("edit-local", self.spec["units"].get(unit_key, ""))

    def test_quickfix_17_guide_snippets_and_docstrings(self):
        """QUICKFIXES #17: guide snippets pass check --audio with zero warnings, sustain pedal loop does not shadow beat(), play docstring states tempo-map conversion, and expressive.md covers multi-thread rubato, section-relative pedal spans, and Sweep curve aliases."""
        from monochord.api_spec import format_api
        from monochord.audition import format_recipe_guide_entry, resolve_audition_item
        from monochord.guide import get_topic_content

        sounds_md = get_topic_content("sounds")
        sounddesign_md = get_topic_content("sounddesign")
        expressive_md = get_topic_content("expressive")

        # 1. sounds.md and audition.py piano_sustain_pedal use onset_b, never shadowing beat()
        self.assertNotIn("for beat,", sounds_md)
        self.assertIn("for onset_b, n in", sounds_md)
        self.assertIn("release=pedal_end - onset_b", sounds_md)
        pedal_item = resolve_audition_item("piano_sustain_pedal")
        self.assertIn("onset_b", pedal_item.description)
        pedal_entry = format_recipe_guide_entry(pedal_item)
        self.assertIn("for onset_b, n in", pedal_entry)
        self.assertNotIn("for beat,", pedal_entry)

        # Calling beat() inside the Sustain Pedal Phrase loop must work without TypeError
        sounds_blocks = re.findall(r"```python\n(.*?)```", sounds_md, re.DOTALL)
        sustain_pedal_blocks = [b for b in sounds_blocks if "pedal_end" in b]
        self.assertEqual(len(sustain_pedal_blocks), 1)
        prev_session = api.set_session(api.Session())
        prev_dry = api.set_dry_run(True)
        try:
            ns = {}
            exec(
                "from monochord import *\n"
                + sustain_pedal_blocks[0]
                + "\nassert callable(beat) and beat() == 2.5\n",
                ns,
            )
        finally:
            api.set_dry_run(*prev_dry)
            api.set_session(prev_session)

        # 2. agent_guide.md template, sounddesign.md ("3-Band Equalizer", "Shared Aux FX Sends"),
        #    and sounds.md ("Sustain Pedal Phrase") pass check_script(..., analyze_audio=True) with zero warnings
        template_block = re.findall(r"```python\n(.*?)```", self.guide_text, re.DOTALL)[0]
        sd_blocks = re.findall(r"```python\n(.*?)```", sounddesign_md, re.DOTALL)
        shared_send_blocks = [b for b in sd_blocks if 'bus("hall"' in b and 'sample("snare"' in b]
        eq_blocks = [b for b in sd_blocks if 'fx("eq", low_shelf=-3.0' in b]
        self.assertEqual(len(shared_send_blocks), 1)
        self.assertEqual(len(eq_blocks), 1)

        for label, raw_code in (
            ("agent_guide.md Template", template_block),
            ("sounddesign.md Shared Aux FX Sends", shared_send_blocks[0]),
            ("sounddesign.md 3-Band Equalizer", eq_blocks[0]),
            ("sounds.md Sustain Pedal Phrase", sustain_pedal_blocks[0]),
        ):
            with self.subTest(snippet=label):
                rep = self._check_code_audio(raw_code)
                self.assertTrue(rep.get("ok"), f"{label} failed check --audio: {rep.get('errors')}")
                self.assertEqual(rep.get("warnings"), [], f"{label} emitted warnings: {rep.get('warnings')}")
                self.assertLessEqual(rep["tracks"][0].get("pre_limiter_peak", 0.0), 1.0)

        # 3. expressive.md documents use_tempo_map(rubato) before @in_thread and relative section offset in Damper Pedal Spans
        self.assertIn("use_tempo_map(rubato)", expressive_md)
        self.assertIn("before", expressive_md)
        self.assertIn("@in_thread", expressive_md)

        expressive_blocks = re.findall(r"```python\n(.*?)```", expressive_md, re.DOTALL)
        pedal_span_blocks = [b for b in expressive_blocks if "pedal_sustain" in b]
        self.assertEqual(len(pedal_span_blocks), 1)
        self.assertIn("b0", pedal_span_blocks[0])

        # Verify Damper Pedal Spans recipe works when placed in a later section (e.g. starting at beat 16)
        prev_session = api.set_session(api.Session())
        prev_dry = api.set_dry_run(True)
        try:
            ns = {}
            exec(
                "from monochord import *\n"
                "sleep(16)\n"
                + pedal_span_blocks[0],
                ns,
            )
            evs = api.get_session().backend.events
            self.assertEqual(len(evs), 8)
            # At 120 BPM, beat 16 is t=8.0s; first 4 notes hold until beat 18 (t=9.0s), next 4 until beat 20 (t=10.0s)
            for ev in evs[:4]:
                self.assertAlmostEqual(ev.start_time + ev.sustain, 9.0, places=5)
            for ev in evs[4:]:
                self.assertAlmostEqual(ev.start_time + ev.sustain, 10.0, places=5)
        finally:
            api.set_dry_run(*prev_dry)
            api.set_session(prev_session)

        # 4. play docstring states tempo-map conversion instead of "scaled by the BPM in effect when play is called"
        play_doc = api.play.__doc__ or ""
        self.assertIn("converted to seconds through the active tempo map (or current BPM)", play_doc)
        self.assertNotIn("scaled by the BPM in effect", play_doc)
        play_spec = build_api_spec(name="play")
        self.assertIn("converted to seconds through the active tempo map (or current BPM)", play_spec.get("docstring", ""))
        self.assertNotIn("scaled by the BPM in effect", format_api(play_spec))

    def test_quickfix_18_no_legacy_root_demo_py(self):
        """QUICKFIXES #18: monochord.demo is importable and no broken legacy root demo.py exists."""
        import monochord.demo as demo_mod

        self.assertTrue(callable(getattr(demo_mod, "main", None)))
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.assertFalse(
            os.path.exists(os.path.join(repo_root, "demo.py")),
            "Legacy root demo.py should not exist; use `monochord demo` / `monochord/demo.py`.",
        )
        demo_src_path = os.path.join(repo_root, "monochord", "demo.py")
        with open(demo_src_path, "r", encoding="utf-8") as f:
            demo_src = f.read()
        self.assertIn("from monochord import", demo_src)

    def test_priority_4_4_trimmed_guide_recipes_and_ornaments(self):
        """Priority 4.4 & 4.5: duplicate bass recipes removed from sounddesign.md, ornament wrappers tightened in expressive.md, and compact API / guide sizes verified."""
        from monochord.api_spec import format_api
        from monochord.guide import get_topic_content

        sounds_md = get_topic_content("sounds")
        sounddesign_md = get_topic_content("sounddesign")
        expressive_md = get_topic_content("expressive")

        # 1. Upright Bass (#4) and 808 Sub Bass (#5) live in sounds.md, not duplicated in sounddesign.md
        self.assertIn("# 4. Upright Acoustic Bass", sounds_md)
        self.assertIn("# 5. 808 Sub Bass", sounds_md)
        self.assertNotIn("Upright Bass & Sub Bass Recipes", sounddesign_md)
        self.assertNotIn("play_upright_note", sounddesign_md)
        self.assertNotIn("Clean & Saturated Sub Bass", sounddesign_md)
        self.assertIn("monochord guide sounds", sounddesign_md)

        # 2. Ornaments in expressive.md are compact (3-4 line idioms) and pass check --audio with zero warnings
        expr_blocks = re.findall(r"```python\n(.*?)```", expressive_md, re.DOTALL)
        ornament_blocks = [
            b for b in expr_blocks
            if any(fn in b for fn in ("play_grace_note", "play_mordent", "play_trill", "play_glide"))
        ]
        self.assertEqual(len(ornament_blocks), 4)
        for b in ornament_blocks:
            non_empty = [ln for ln in b.strip().splitlines() if ln.strip()]
            self.assertLessEqual(
                len(non_empty),
                4,
                f"Ornament/glide idiom exceeds 4 lines ({len(non_empty)}): {non_empty}",
            )

        # Verify ornament + glide blocks together pass check --audio with zero warnings
        combined_ornaments = "from monochord import *\nwith run_track(None, play_after=False):\n"
        for b in ornament_blocks:
            for line in b.splitlines():
                combined_ornaments += "    " + line + "\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(combined_ornaments)
            tf_path = tf.name
        try:
            rep = check_script(tf_path, analyze_audio=True)
            self.assertTrue(rep.get("ok"), f"Ornament idioms failed check --audio: {rep.get('errors')}")
            self.assertEqual(rep.get("warnings"), [], f"Ornament idioms emitted warnings: {rep.get('warnings')}")
        finally:
            if os.path.exists(tf_path):
                os.remove(tf_path)

        # 3. Compact API output shrinks and agent_guide.md stays well under 8 KB
        compact_spec = build_api_spec(compact=True)
        compact_text = format_api(compact_spec)
        self.assertEqual(sum(len(g) for g in compact_spec["functions"].values()), 63)
        self.assertLess(len(compact_text.encode("utf-8")), 3200)
        self.assertLessEqual(len(self.guide_text.encode("utf-8")), 8000)

    def test_expressive_fx_automation_docs_and_all_blocks_check_audio_zero_warnings(self):
        """Priority 2.3: expressive.md documents fx() breakpoint automation and every expressive.md code block passes check --audio with zero warnings."""
        from monochord.guide import get_topic_content

        expressive_md = get_topic_content("expressive")
        self.assertIn("Automating `fx()` Parameters", expressive_md)
        self.assertIn("relative to block entry", expressive_md)
        for token in ("damp", "mix", "room", "cutoff", "res", "distort", "pan", "low_shelf", "mid_gain", "high_shelf"):
            self.assertIn(token, expressive_md)
        self.assertIn("`fx(...)`", self.guide_text)
        self.assertLessEqual(len(self.guide_text.encode("utf-8")), 8000)

        blocks = re.findall(r"```python\n(.*?)```", expressive_md, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 18)
        fx_auto_blocks = [b for b in blocks if "damp=[(0," in b and "cutoff=[(0," in b]
        self.assertEqual(len(fx_auto_blocks), 1)

        for idx, code in enumerate(blocks, start=1):
            with self.subTest(expressive_block=idx):
                rep = self._check_code_audio(code)
                self.assertTrue(rep.get("ok"), f"expressive.md block {idx} failed check --audio: {rep.get('errors')}")
                self.assertEqual(rep.get("errors"), [], f"expressive.md block {idx} had errors: {rep.get('errors')}")
                self.assertEqual(
                    rep.get("warnings"),
                    [],
                    f"expressive.md block {idx} emitted warnings: {rep.get('warnings')}",
                )

    def test_sounds_guide_explicit_loop_docs_and_all_blocks_check_audio_zero_warnings(self):
        """Priority 3.3: sounds.md documents explicit loop_start/loop_end in source seconds and every sounds.md code block passes check --audio with zero warnings."""
        from monochord.guide import get_topic_content

        sounds_md = get_topic_content("sounds")
        for token in (
            "loop_start",
            "loop_end",
            "loop_crossfade",
            "seconds of the source sample",
            "pitch curves",
            "breakpoint envelopes continuous across loop wraps",
        ):
            self.assertIn(token, sounds_md, f"sounds.md missing {token!r}")

        blocks = re.findall(r"```python\n(.*?)```", sounds_md, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 6)
        loop_blocks = [b for b in blocks if "loop_start=" in b and "loop_end=" in b]
        self.assertEqual(len(loop_blocks), 1)

        for idx, code in enumerate(blocks, start=1):
            with self.subTest(sounds_block=idx):
                rep = self._check_code_audio(code)
                self.assertTrue(rep.get("ok"), f"sounds.md block {idx} failed check --audio: {rep.get('errors')}")
                self.assertEqual(rep.get("errors"), [], f"sounds.md block {idx} had errors: {rep.get('errors')}")
                self.assertEqual(
                    rep.get("warnings"),
                    [],
                    f"sounds.md block {idx} emitted warnings: {rep.get('warnings')}",
                )

    def test_play_slide_example_numeric_and_agent_guide_reusable_section_no_groove_shadow(self):
        """play() docstring uses numeric slide=-24 and agent_guide.md Reusable sections does not shadow groove() and passes check --audio cleanly."""
        play_doc = api.play.__doc__ or ""
        self.assertIn("slide=-24", play_doc)
        self.assertNotIn('slide="-24"', play_doc)

        self.assertNotIn("def groove(", self.guide_text)
        blocks = re.findall(r"```python\n(.*?)```", self.guide_text, re.DOTALL)
        self.assertGreaterEqual(len(blocks), 2)
        reusable_block = blocks[1]
        self.assertIn("def pattern(", reusable_block)

        # Pasting Reusable sections verbatim alongside groove("swing") works and passes check --audio with 0 warnings
        cwd = os.getcwd()
        scratch = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(scratch, "render"), exist_ok=True)
            script_path = os.path.join(scratch, "reusable.py")
            indented = "\n".join("        " + line if line else "" for line in reusable_block.splitlines())
            with open(script_path, "w", encoding="utf-8") as sf:
                sf.write(
                    "from monochord import *\n"
                    "with run_track('render/reusable.wav', play_after=False):\n"
                    "    with groove('swing'):\n"
                    + indented
                    + "\n"
                )
            os.chdir(scratch)
            rep = check_script(script_path, analyze_audio=True)
            self.assertTrue(rep.get("ok"), rep.get("errors"))
            self.assertEqual(rep.get("warnings"), [], rep.get("warnings"))
            self.assertLessEqual(rep["tracks"][0].get("pre_limiter_peak", 0.0), 1.0)
        finally:
            os.chdir(cwd)
            shutil.rmtree(scratch, ignore_errors=True)

    def test_section_overrun_midi_glide_window_and_sample_beat_stretch_docs(self):
        """agent_guide.md states section() raises ValueError, guides/midi.md documents the ±2-semitone (4-semitone span) glide window, and sample() documents beat_stretch before rate/pitch."""
        # 1. agent_guide.md: section() raises ValueError on overruns (not check warns)
        self.assertIn("raises `ValueError` on overruns", self.guide_text)
        self.assertNotIn("warns on overruns", self.guide_text)

        # 2. guides/midi.md: documents ±2-semitone (4-semitone total span) pitch-bend glide export window
        midi_guide_path = os.path.join(os.path.dirname(self.guide_path), "guides", "midi.md")
        with open(midi_guide_path, "r", encoding="utf-8") as f:
            midi_guide = f.read()
        self.assertIn("±2", midi_guide)
        self.assertIn("4", midi_guide)
        self.assertIn("glide", midi_guide.lower())

        # 3. sample() docstring and `monochord api --name sample` state beat_stretch sets base rate before rate/pitch
        sample_doc = api.sample.__doc__ or ""
        self.assertIn("beat_stretch", sample_doc)
        self.assertIn("base playback rate", sample_doc.lower())
        self.assertIn("varispeed", sample_doc.lower())

        sample_spec = build_api_spec(name="sample")
        bs_param = next(p for p in sample_spec["params"] if p["name"] == "beat_stretch")
        self.assertEqual(bs_param.get("unit"), "beats")
        self.assertIn("base playback rate", bs_param.get("note", "").lower())
        self.assertIn("rate", bs_param.get("note", "").lower())
        self.assertIn("pitch", bs_param.get("note", "").lower())

    def test_priority_1_4_agent_guide_suggest_trigger_and_guide_suggest(self):
        """Priority 1.4: minimal `agent_guide.md` trigger (< 8100 B, <= 8192 B) and `monochord guide suggest` playbook."""
        from contextlib import redirect_stderr, redirect_stdout
        import io
        import json

        from monochord.cli import main as cli_main
        from monochord.guide import TOPICS, get_topic_content
        from monochord.suggest import (
            AGENT_FIELDS,
            AGENT_OPTIONAL_STR_FIELDS,
            AGENT_REQUIRED_STR_FIELDS,
            validate_suggestion_metadata,
        )

        # 1. Core `agent_guide.md` stays lean and carries the unambiguous `monochord guide suggest` trigger
        guide_bytes = len(self.guide_text.encode("utf-8"))
        self.assertLess(guide_bytes, 8100, f"agent_guide.md is {guide_bytes} bytes, expected < 8100")
        self.assertLessEqual(guide_bytes, 8192)
        self.assertIn(
            "sounds, expressive, groove, theory, sounddesign, midi, suite, suggest",
            self.guide_text,
        )
        for token in (
            "make a suggestion",
            "monochord-suggest",
            "<= 20 s",
            "implement the approved suggestions",
            "monochord guide suggest",
        ):
            self.assertIn(token, self.guide_text, f"agent_guide.md missing {token!r}")

        # 2. `monochord guide suggest` resolves cleanly via `guide.py` and CLI, and `api --full` lists `monochord suggest`
        self.assertIn("suggest", TOPICS)
        self.assertTrue(any(k.startswith("monochord suggest") for k in self.spec["cli"]))
        suggest_md = get_topic_content("suggest")
        self.assertLess(
            len(suggest_md.encode("utf-8")),
            4096,
            "monochord/guides/suggest.md should stay concise (< 4 KB)",
        )

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = cli_main(["guide", "suggest"])
        self.assertEqual(rc, 0, err_buf.getvalue())
        self.assertEqual(out_buf.getvalue().strip(), suggest_md.strip())

        # 3. `guides/suggest.md` documents exact paths, bounds, timing_matches, and CLI workflow
        for required_doc_token in (
            "_suggestions/<id>/suggestion.json",
            "_suggestions/<id>/song.py",
            "_suggestions/decisions.json",
            "10–20 s",
            "10.0",
            "20.0",
            "timing_matches",
            "monochord suggest render",
            "monochord suggest status --json",
            "monochord suggest clear",
        ):
            self.assertIn(
                required_doc_token,
                suggest_md,
                f"guides/suggest.md missing {required_doc_token!r}",
            )

        # 4. Documented Required / Optional keys and JSON example match `monochord.suggest` schema
        expected_optional = set(AGENT_OPTIONAL_STR_FIELDS)
        expected_required = set(AGENT_FIELDS) - expected_optional
        self.assertTrue(set(AGENT_REQUIRED_STR_FIELDS).issubset(expected_required))
        self.assertEqual(
            expected_required,
            {"id", "title", "summary", "rationale", "start_s", "duration_s"},
        )

        req_line = re.search(r"-\s*\*\*Required\*\*:\s*(.+)", suggest_md)
        opt_line = re.search(r"-\s*\*\*Optional\*\*:\s*(.+)", suggest_md)
        self.assertIsNotNone(req_line, "Missing '- **Required**:' line in guides/suggest.md")
        self.assertIsNotNone(opt_line, "Missing '- **Optional**:' line in guides/suggest.md")

        # Strip parenthetical notes before extracting backticked field names
        strip_parens = lambda s: re.sub(r"\([^)]*\)", "", s)
        doc_required = set(re.findall(r"`([a-z_]+)`", strip_parens(req_line.group(1))))
        doc_optional = set(re.findall(r"`([a-z_]+)`", strip_parens(opt_line.group(1))))
        self.assertEqual(doc_required, expected_required)
        self.assertEqual(doc_optional, expected_optional)
        self.assertEqual(doc_required | doc_optional, AGENT_FIELDS)

        json_blocks = re.findall(r"```json\n(.*?)```", suggest_md, re.DOTALL)
        self.assertGreaterEqual(len(json_blocks), 1, "Expected suggestion.json example in guides/suggest.md")
        example_meta = json.loads(json_blocks[0])
        self.assertEqual(set(example_meta.keys()), AGENT_FIELDS)
        cleaned = validate_suggestion_metadata(example_meta, folder_id=example_meta["id"])
        self.assertEqual(cleaned["id"], example_meta["id"])
        self.assertGreaterEqual(cleaned["duration_s"], 10.0)
        self.assertLessEqual(cleaned["duration_s"], 20.0)

        # 5. Any python blocks in `guides/suggest.md` must pass `check --audio` with zero warnings
        py_blocks = re.findall(r"```python\n(.*?)```", suggest_md, re.DOTALL)
        for idx, block in enumerate(py_blocks, start=1):
            with self.subTest(suggest_block=idx):
                rep = self._check_code_audio(block)
                self.assertTrue(rep.get("ok"), rep.get("errors"))
                self.assertEqual(rep.get("warnings"), [], rep.get("warnings"))


if __name__ == "__main__":
    unittest.main()
