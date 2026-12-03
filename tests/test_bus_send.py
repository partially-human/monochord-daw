"""Tests for shared FX sends and single-instance bus processing."""

import os
import shutil
import tempfile
import unittest
import wave

from monochord.dsl.api import (
    bus,
    fx,
    in_thread,
    play,
    sample,
    sleep,
    use_bpm,
    use_synth,
    Voice,
    run_track,
)
from monochord.render import render_script, analyze_wav
from monochord.backend.native.engine import NativeSynthBackend
from monochord.backend.base import FXNode


class TestBusSend(unittest.TestCase):
    """Verifies shared bus FX sends, stem isolation, and single-instance processing."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_aux_send_stems_and_mix(self):
        """Two threads sending to a single reverb bus produce dry stems and a wet bus stem."""
        script_path = os.path.join(self.tmp_dir, "song.py")
        output_wav = os.path.join(self.tmp_dir, "master.wav")
        stems_dir = os.path.join(self.tmp_dir, "stems")

        code = """
from monochord import *
from monochord import bus

with run_track("track.wav", play_after=False):
    use_bpm(120)

    with bus("reverb", fx=fx("reverb", room=0.8, damp=0.5), send=0.3):
        @in_thread(name="lead")
        def _lead():
            use_synth("saw")
            play("C4", release=0.2, amp=0.5)
            sleep(1.0)

        @in_thread(name="bass")
        def _bass():
            use_synth("tri")
            sleep(0.5)
            play("C2", release=0.2, amp=0.6)
            sleep(0.5)
"""
        with open(script_path, "w") as f:
            f.write(code)

        report = render_script(
            script_path,
            output=output_wav,
            stems_dir=stems_dir,
            bus_stems=True,
            lufs=False,
        )

        self.assertTrue(os.path.exists(output_wav))
        self.assertTrue(os.path.isdir(stems_dir))

        lead_stem = os.path.join(stems_dir, "lead.wav")
        bass_stem = os.path.join(stems_dir, "bass.wav")
        reverb_stem = os.path.join(stems_dir, "stem_reverb.wav")

        self.assertTrue(os.path.exists(lead_stem), f"Expected {lead_stem}")
        self.assertTrue(os.path.exists(bass_stem), f"Expected {bass_stem}")
        self.assertTrue(os.path.exists(reverb_stem), f"Expected {reverb_stem}")

        lead_stat = analyze_wav(lead_stem, lufs=False)
        bass_stat = analyze_wav(bass_stem, lufs=False)
        reverb_stat = analyze_wav(reverb_stem, lufs=False)
        master_stat = analyze_wav(output_wav, lufs=False)

        # All stems should have audible audio
        self.assertGreater(lead_stat["peak"], 0.05)
        self.assertGreater(bass_stat["peak"], 0.05)
        self.assertGreater(reverb_stat["peak"], 0.01)
        self.assertGreater(master_stat["peak"], 0.1)

        # Stems list in report includes the bus stem
        stem_sources = [s["source"] for s in report["tracks"][0]["stems"]]
        self.assertIn("lead", stem_sources)
        self.assertIn("bass", stem_sources)
        self.assertIn("stem_reverb", stem_sources)

    def test_single_instance_reverb_processor(self):
        """Verifies that bus FX processor is processed once per block on the engine."""
        backend = NativeSynthBackend(sample_rate=44100)
        reverb_node = FXNode(
            fx_id="fx_rev_1",
            name="reverb",
            params={"room": 0.8, "mix": 1.0, "bus": "reverb"},
            bus="reverb",
        )
        backend.register_fx(reverb_node)
        self.assertIn("fx_rev_1", backend._fx_processors)

        # Schedule two notes from different threads with send=0.3
        from monochord.backend.base import NoteEvent
        e1 = NoteEvent(synth="saw", freq=261.63, start_time=0.0, release=0.2, amp=0.5, source="lead", bus="reverb", send=0.3)
        e2 = NoteEvent(synth="tri", freq=65.4, start_time=0.5, release=0.2, amp=0.5, source="bass", bus="reverb", send=0.3)
        backend.schedule_note(e1)
        backend.schedule_note(e2)

        stems_captured = {}
        def _on_stem(name, pcm):
            stems_captured.setdefault(name, bytearray()).extend(pcm)

        blocks = list(backend.render_blocks(
            stem_sources=["lead", "bass", "stem_reverb"],
            on_stem_block=_on_stem,
            bus_stems=True,
        ))

        self.assertGreater(len(blocks), 0)
        self.assertIn("lead", stems_captured)
        self.assertIn("bass", stems_captured)
        self.assertIn("stem_reverb", stems_captured)

        # Lead audio is non-silent in lead stem
        self.assertGreater(len(stems_captured["lead"]), 1000)
        # Wet reverb stem is non-silent
        self.assertGreater(len(stems_captured["stem_reverb"]), 1000)

    def test_subgroup_bus_routing(self):
        """Verifies subgroup bus routing without duplicate master summing."""
        script_path = os.path.join(self.tmp_dir, "drums.py")
        output_wav = os.path.join(self.tmp_dir, "drums_master.wav")
        stems_dir = os.path.join(self.tmp_dir, "drum_stems")

        code = """
from monochord import *
from monochord import bus

with run_track("drums.wav", play_after=False):
    use_bpm(120)

    with bus("drums", fx=fx("distortion", distort=0.2)):
        @in_thread(name="kick")
        def _kick():
            use_synth("sine")
            play("C2", release=0.2, amp=0.7)

        @in_thread(name="snare")
        def _snare():
            use_synth("noise")
            sleep(0.5)
            play(60, release=0.1, amp=0.5)
"""
        with open(script_path, "w") as f:
            f.write(code)

        report = render_script(
            script_path,
            output=output_wav,
            stems_dir=stems_dir,
            bus_stems=True,
            lufs=False,
        )

        self.assertTrue(os.path.exists(output_wav))
        self.assertTrue(os.path.exists(os.path.join(stems_dir, "kick.wav")))
        self.assertTrue(os.path.exists(os.path.join(stems_dir, "snare.wav")))
        self.assertTrue(os.path.exists(os.path.join(stems_dir, "stem_drums.wav")))

        master_stat = analyze_wav(output_wav, lufs=False)
        self.assertGreater(master_stat["peak"], 0.1)
        # Limiter should not be saturated since subgroup threads were not double-summed
        self.assertLessEqual(report["tracks"][0]["pre_limiter_peak"], 1.5)

    def test_bus_late_in_track_does_not_extend_render(self):
        """After a tempo change, a bus ends at its own exit time (it used to measure elapsed beats at the new tempo)."""
        from monochord.check import check_script
        script_path = os.path.join(self.tmp_dir, "late_bus.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('x.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    sleep(80)\n"
                "    use_bpm(60)\n"
                "    with bus('verb', fx=fx('reverb', room=0.3), send=0.3):\n"
                "        play(60, release=0.5)\n"
                "        sleep(1)\n"
            )
        report = check_script(script_path, analyze_audio=True)
        self.assertTrue(report["ok"], report)
        self.assertLess(report["tracks"][0]["duration_seconds"], 30.0, report["tracks"][0])

    def test_send_bus_stem_written_without_bus_stems_flag(self):
        """The wet return of a send bus is in no thread stem, so it is always written: stems sum to the mix."""
        script_path = os.path.join(self.tmp_dir, "send.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('x.wav', play_after=False):\n"
                "    with bus('verb', fx=fx('reverb', room=0.8), send=0.4):\n"
                "        play(60, release=0.3)\n"
                "        sleep(1)\n"
            )
        stems_dir = os.path.join(self.tmp_dir, "stems")
        report = render_script(script_path, output=os.path.join(self.tmp_dir, "m.wav"), stems_dir=stems_dir, lufs=False)
        sources = sorted(s["source"] for s in report["tracks"][0]["stems"])
        self.assertEqual(sources, ["main", "stem_verb"])

    def test_nested_send_buses_raise(self):
        from monochord.check import check_script
        script_path = os.path.join(self.tmp_dir, "nested.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('x.wav', play_after=False):\n"
                "    with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "        with bus('echo', fx=fx('echo'), send=0.3):\n"
                "            play(60)\n"
            )
        report = check_script(script_path)
        self.assertFalse(report["ok"])
        self.assertIn("'verb' would get nothing", report["errors"][0]["message"])

    def test_voice_send_parameter(self):
        """Voice class accepts send parameter and propagates it to played notes."""
        from monochord.dsl.threads import Session, set_session
        session = Session()
        set_session(session)

        lead = Voice("lead", synth="saw", bus="reverb", send=0.35)
        self.assertEqual(lead.bus, "reverb")
        self.assertEqual(lead.send, 0.35)

        with bus("reverb", fx=fx("reverb")):
            lead.play("C4", dur=0.5)

        events = session.backend.events
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].bus, "reverb")
        self.assertEqual(events[0].send, 0.35)

    def test_per_note_send_override(self):
        """Individual play() can override or supply send level."""
        from monochord.dsl.threads import Session, set_session
        session = Session()
        set_session(session)

        with bus("echo_bus", fx=fx("echo", phase=0.25)):
            play("C4", send=0.5)
            play("G4")

        events = session.backend.events
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].send, 0.5)
        self.assertIsNone(events[1].send)

    def test_automated_send_sweep(self):
        """Dynamic callable send parameter evaluated at each note's onset beat."""
        from monochord.dsl.threads import Session, set_session
        session = Session()
        set_session(session)

        send_fn = lambda b: 0.1 + 0.2 * b
        with bus("reverb", fx=fx("reverb")):
            play("C4", send=send_fn)
            sleep(2.0)
            play("G4", send=send_fn)

        events = session.backend.events
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].send, 0.1)
        self.assertEqual(events[1].send, 0.5)

    def test_bus_fx_beat_conversion_at_start_and_in_tempo_map(self):
        """bus(fx=...) converts beat-based FX params at track start and inside a mid-piece tempo_map."""
        from monochord.dsl.threads import Session, set_session
        from monochord.dsl.time import tempo_map

        session = Session()
        set_session(session)
        use_bpm(120)  # 1 beat = 0.5 s

        with bus("d1", fx=[
            fx("echo", phase=1, decay=2),
            fx("slicer", phase=1),
            fx("flanger", phase=2),
            fx("sidechain", phase=1, attack=0.1, release=0.5),
        ]):
            play("C4", release=0.1)

        nodes = session.backend._fx_nodes
        echo_node = next(n for n in nodes.values() if n.bus == "d1" and n.name == "echo")
        slicer_node = next(n for n in nodes.values() if n.bus == "d1" and n.name == "slicer")
        flanger_node = next(n for n in nodes.values() if n.bus == "d1" and n.name == "flanger")
        sc_node = next(n for n in nodes.values() if n.bus == "d1" and n.name == "sidechain")

        self.assertAlmostEqual(echo_node.params["phase"], 0.5, places=6)
        self.assertAlmostEqual(echo_node.params["decay"], 1.0, places=6)
        self.assertAlmostEqual(slicer_node.params["phase"], 0.5, places=6)
        self.assertAlmostEqual(flanger_node.params["phase"], 1.0, places=6)
        self.assertAlmostEqual(sc_node.params["phase"], 0.5, places=6)
        self.assertAlmostEqual(sc_node.params["attack"], 0.05, places=6)
        self.assertAlmostEqual(sc_node.params["release"], 0.25, places=6)

        # Advance mid-piece and enter a tempo_map starting at 60 BPM (1 beat = 1.0 s)
        sleep(8)
        with tempo_map([(0, 60), (8, 240)], curve="step"):
            with bus("d2", fx=fx("echo", phase=1, decay=2)):
                play("C4", release=0.1)
            sleep(8)  # now at beat 8 of tempo_map -> 240 BPM (1 beat = 0.25 s)
            with bus("d3", fx=fx("echo", phase=1, decay=2)):
                play("C4", release=0.1)

        with tempo_map([(0, 60), (8, 240)], curve="cosine"):
            with bus("d4", fx=fx("echo", phase=1, decay=2)):
                play("C4", release=0.1)
            with fx("echo", phase=1, decay=2) as direct_echo:
                play("C4", release=0.1)

        d2_echo = next(n for n in nodes.values() if n.bus == "d2" and n.name == "echo")
        d3_echo = next(n for n in nodes.values() if n.bus == "d3" and n.name == "echo")
        d4_echo = next(n for n in nodes.values() if n.bus == "d4" and n.name == "echo")
        self.assertAlmostEqual(d2_echo.params["phase"], 1.0, places=6)
        self.assertAlmostEqual(d2_echo.params["decay"], 2.0, places=6)
        self.assertAlmostEqual(d3_echo.params["phase"], 0.25, places=6)
        self.assertAlmostEqual(d3_echo.params["decay"], 0.5, places=6)
        self.assertAlmostEqual(d4_echo.params["phase"], direct_echo._node.params["phase"], places=6)
        self.assertAlmostEqual(d4_echo.params["decay"], direct_echo._node.params["decay"], places=6)

    def test_bus_fx_rejects_unknown_params(self):
        """Unknown FX parameters inside bus(fx=...) raise TypeError in execution and check."""
        from monochord.check import check_script
        from monochord.dsl.threads import Session, set_session

        session = Session()
        set_session(session)

        with self.assertRaises(TypeError) as ctx:
            with bus("d", fx=fx("echo", phse=1)):
                play("C4")
        self.assertIn("phse", str(ctx.exception))
        self.assertIn("phase", str(ctx.exception))

        script_path = os.path.join(self.tmp_dir, "bad_bus_fx.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('x.wav', play_after=False):\n"
                "    with bus('d', fx=fx('echo', phse=1)):\n"
                "        play(60)\n"
            )
        report = check_script(script_path)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["type"], "TypeError")
        self.assertIn("phse", report["errors"][0]["message"])

    def test_bus_fx_caller_frame_attribution(self):
        """bus(fx=...) records the caller file and line, skipping contextlib decorator frames."""
        import inspect
        from monochord.dsl.threads import Session, set_session

        session = Session()
        set_session(session)

        expected_with_line = inspect.currentframe().f_lineno + 1
        with bus("d_with", fx=fx("echo", phase=1)):
            play("C4")

        @bus("d_dec", fx=fx("echo", phase=1))
        def _decorated():
            play("C4")

        expected_call_line = inspect.currentframe().f_lineno + 1
        _decorated()

        nodes = session.backend._fx_nodes
        with_node = next(n for n in nodes.values() if n.bus == "d_with")
        dec_node = next(n for n in nodes.values() if n.bus == "d_dec")

        self.assertEqual(with_node.line, expected_with_line)
        self.assertTrue(with_node.source_file.endswith("test_bus_send.py"), with_node.source_file)
        self.assertFalse(getattr(with_node, "internal", False))
        self.assertTrue(getattr(with_node, "bus_fx", False))

        self.assertEqual(dec_node.line, expected_call_line)
        self.assertTrue(dec_node.source_file.endswith("test_bus_send.py"), dec_node.source_file)
        self.assertFalse(getattr(dec_node, "internal", False))
        self.assertTrue(getattr(dec_node, "bus_fx", False))

    def test_bus_return_routes_into_enclosing_fx(self):
        """A bus inside `with fx(...)` sums its return into the enclosing FX instead of bypassing to master."""
        from monochord.check import check_script

        # 1. Repro from project-plan.md: send=1.0 bus inside lpf(200Hz)
        repro_path = os.path.join(self.tmp_dir, "repro_p3_1.py")
        with open(repro_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False):\n"
                "    with fx('lpf', cutoff='200hz'):\n"
                "        with bus('verb', fx=fx('level'), send=1.0):\n"
                "            play(96, synth='saw', amp=0.4)\n"
            )
        ref_path = os.path.join(self.tmp_dir, "ref_p3_1.py")
        with open(ref_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False):\n"
                "    with fx('lpf', cutoff='200hz'):\n"
                "        play(96, synth='saw', amp=0.8)\n"
            )
        w_repro = os.path.join(self.tmp_dir, "repro.wav")
        w_ref = os.path.join(self.tmp_dir, "ref.wav")
        rep_repro = render_script(repro_path, output=w_repro, lufs=False)
        rep_ref = render_script(ref_path, output=w_ref, lufs=False)
        self.assertTrue(rep_repro["ok"], rep_repro)
        self.assertTrue(rep_ref["ok"], rep_ref)

        centroid = rep_repro["tracks"][0]["centroid_hz"]
        self.assertLess(centroid, 2500.0, f"Expected filtered centroid (<2500 Hz), got {centroid}")
        self.assertEqual(centroid, rep_ref["tracks"][0]["centroid_hz"])
        with open(w_repro, "rb") as f1, open(w_ref, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        # Also check `monochord check` agrees with `monochord render`
        chk_repro = check_script(repro_path, analyze_audio=True)
        self.assertTrue(chk_repro["ok"], chk_repro)
        self.assertLess(chk_repro["tracks"][0]["centroid_hz"], 2500.0)

        # 2. Group bus (send=None) with fx=None and amp envelope inside enclosing fx
        lvl_bus_path = os.path.join(self.tmp_dir, "lvl_bus.py")
        with open(lvl_bus_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False):\n"
                "    with fx('lpf', cutoff='200hz'):\n"
                "        with bus('grp', amp=[(0, 0.5), (1, 0.5)]):\n"
                "            play(96, synth='saw', amp=0.8)\n"
            )
        lvl_ref_path = os.path.join(self.tmp_dir, "lvl_ref.py")
        with open(lvl_ref_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False):\n"
                "    with fx('lpf', cutoff='200hz'):\n"
                "        play(96, synth='saw', amp=0.4)\n"
            )
        w_lvl = os.path.join(self.tmp_dir, "lvl.wav")
        w_lvl_ref = os.path.join(self.tmp_dir, "lvl_ref.wav")
        rep_lvl = render_script(lvl_bus_path, output=w_lvl, lufs=False)
        rep_lvl_ref = render_script(lvl_ref_path, output=w_lvl_ref, lufs=False)
        self.assertTrue(rep_lvl["ok"], rep_lvl)
        self.assertLess(rep_lvl["tracks"][0]["centroid_hz"], 2500.0)
        with open(w_lvl, "rb") as f1, open(w_lvl_ref, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_bus_return_enclosing_fx_at_start_tempo_map_and_outer_bus(self):
        """Bus return routing into an enclosing FX works at track start, in a mid-piece tempo_map, and inside an outer bus(fx=...)."""
        cases = [
            (
                "at_start",
                "with fx('lpf', cutoff='200hz'):\n"
                "    with bus('b1', fx=fx('level'), send=1.0):\n"
                "        play(96, synth='saw', sustain=0.2, release=0.05, amp=0.4)\n",
                "with fx('lpf', cutoff='200hz'):\n"
                "    play(96, synth='saw', sustain=0.2, release=0.05, amp=0.8)\n",
            ),
            (
                "in_tempo_map",
                "sleep(0.5)\n"
                "with tempo_map([(0, 120), (2, 240)], curve='linear'):\n"
                "    sleep(0.5)\n"
                "    with fx('lpf', cutoff='200hz'):\n"
                "        with bus('b2', fx=fx('level'), send=1.0):\n"
                "            play(96, synth='saw', sustain=0.2, release=0.05, amp=0.4)\n",
                "sleep(0.5)\n"
                "with tempo_map([(0, 120), (2, 240)], curve='linear'):\n"
                "    sleep(0.5)\n"
                "    with fx('lpf', cutoff='200hz'):\n"
                "        play(96, synth='saw', sustain=0.2, release=0.05, amp=0.8)\n",
            ),
            (
                "in_outer_bus_send",
                "with bus('outer', fx=fx('lpf', cutoff='200hz')):\n"
                "    with bus('inner_send', fx=fx('level'), send=1.0):\n"
                "        play(96, synth='saw', sustain=0.2, release=0.05, amp=0.4)\n",
                "with fx('lpf', cutoff='200hz'):\n"
                "    play(96, synth='saw', sustain=0.2, release=0.05, amp=0.8)\n",
            ),
            (
                "in_outer_bus_group",
                "with bus('outer_g', fx=fx('lpf', cutoff='200hz')):\n"
                "    with bus('inner_g', fx=fx('level')):\n"
                "        play(96, synth='saw', sustain=0.2, release=0.05, amp=0.8)\n",
                "with fx('lpf', cutoff='200hz'):\n"
                "    play(96, synth='saw', sustain=0.2, release=0.05, amp=0.8)\n",
            ),
        ]
        for label, bus_body, ref_body in cases:
            with self.subTest(case=label):
                p_bus = os.path.join(self.tmp_dir, f"{label}_bus.py")
                p_ref = os.path.join(self.tmp_dir, f"{label}_ref.py")
                indented_bus = "\n".join("    " + line for line in bus_body.splitlines())
                indented_ref = "\n".join("    " + line for line in ref_body.splitlines())
                with open(p_bus, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False):\n"
                        "    use_bpm(240)\n"
                        f"{indented_bus}\n"
                    )
                with open(p_ref, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False):\n"
                        "    use_bpm(240)\n"
                        f"{indented_ref}\n"
                    )
                w_bus = os.path.join(self.tmp_dir, f"{label}_bus.wav")
                w_ref = os.path.join(self.tmp_dir, f"{label}_ref.wav")
                r_bus = render_script(p_bus, output=w_bus, lufs=False)
                r_ref = render_script(p_ref, output=w_ref, lufs=False)
                self.assertTrue(r_bus["ok"], r_bus)
                self.assertTrue(r_ref["ok"], r_ref)
                self.assertLess(r_bus["tracks"][0]["centroid_hz"], 2500.0)
                with open(w_bus, "rb") as f1, open(w_ref, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

    def test_bus_shared_name_parent_validation(self):
        """Two buses sharing a name under the same parent succeed; under different parents raise ValueError naming both."""
        from monochord.check import check_script

        # 1. Same parent (inside the same `with fx('lpf')` block) -> succeeds
        ok_path = os.path.join(self.tmp_dir, "same_parent.py")
        with open(ok_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False):\n"
                "    with fx('lpf', cutoff='800hz'):\n"
                "        with bus('shared_v', fx=fx('reverb', room=0.4), send=0.3):\n"
                "            play(60, sustain=0.1, release=0.05)\n"
                "        with bus('shared_v', send=0.5):\n"
                "            play(67, sustain=0.1, release=0.05)\n"
            )
        chk_ok = check_script(ok_path, analyze_audio=False)
        self.assertTrue(chk_ok["ok"], chk_ok)
        rep_ok = render_script(ok_path, output=os.path.join(self.tmp_dir, "same_parent.wav"), lufs=False)
        self.assertTrue(rep_ok["ok"], rep_ok)

        # 2. Different parents -> fails in both check and render, naming the bus and both parents
        bad_cases = [
            (
                "master_vs_fx",
                "    with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "        play(60, sustain=0.1, release=0.05)\n"
                "    with fx('lpf', cutoff='400hz'):\n"
                "        with bus('verb', send=0.3):\n"
                "            play(64, sustain=0.1, release=0.05)\n",
                "<master>",
                "fx('lpf')",
            ),
            (
                "fx_vs_other_fx",
                "    with fx('lpf', cutoff='400hz'):\n"
                "        with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "            play(60, sustain=0.1, release=0.05)\n"
                "    with fx('hpf', cutoff='200hz'):\n"
                "        with bus('verb', send=0.3):\n"
                "            play(64, sustain=0.1, release=0.05)\n",
                "fx('lpf')",
                "fx('hpf')",
            ),
            (
                "outer_bus_vs_master",
                "    with bus('outer', fx=fx('lpf', cutoff='400hz')):\n"
                "        with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "            play(60, sustain=0.1, release=0.05)\n"
                "    with bus('verb', send=0.3):\n"
                "        play(64, sustain=0.1, release=0.05)\n",
                "bus('outer', fx=fx('lpf'))",
                "<master>",
            ),
            (
                "two_separate_lpf_blocks",
                "    with fx('lpf', cutoff='400hz'):\n"
                "        with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "            play(60, sustain=0.1, release=0.05)\n"
                "    with fx('lpf', cutoff='400hz'):\n"
                "        with bus('verb', send=0.3):\n"
                "            play(64, sustain=0.1, release=0.05)\n",
                "fx('lpf')",
                "fx('lpf')",
            ),
        ]
        for label, body, parent1, parent2 in bad_cases:
            with self.subTest(case=label):
                bad_path = os.path.join(self.tmp_dir, f"bad_{label}.py")
                with open(bad_path, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False):\n"
                        f"{body}"
                    )
                chk = check_script(bad_path, analyze_audio=False)
                self.assertFalse(chk["ok"], chk)
                self.assertEqual(chk["errors"][0]["type"], "ValueError")
                msg_chk = chk["errors"][0]["message"]
                self.assertIn("'verb'", msg_chk)
                self.assertIn(parent1, msg_chk)
                self.assertIn(parent2, msg_chk)

                rep = render_script(bad_path, output=os.path.join(self.tmp_dir, f"bad_{label}.wav"), lufs=False)
                self.assertFalse(rep["ok"], rep)
                self.assertEqual(rep["errors"][0]["type"], "ValueError")
                msg_rep = rep["errors"][0]["message"]
                self.assertIn("'verb'", msg_rep)
                self.assertIn(parent1, msg_rep)
                self.assertIn(parent2, msg_rep)

    def test_stems_do_not_alter_master_across_all_fx_classes(self):
        """Rendering with stems produces a byte-identical master WAV for every FX in FX_CLASSES."""
        from monochord.backend.native.fx import FX_CLASSES

        # 1. Full render_script repro from project-plan.md (3 threads under nonlinear distortion)
        repro_path = os.path.join(self.tmp_dir, "dist_stems.py")
        with open(repro_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    with fx('distortion', distort=0.0001):\n"
                "        @in_thread(name='t1')\n"
                "        def t1():\n"
                "            play(60, synth='saw', sustain=0.2, release=0.05, amp=0.5)\n"
                "        @in_thread(name='t2')\n"
                "        def t2():\n"
                "            play(64, synth='saw', sustain=0.2, release=0.05, amp=0.5)\n"
                "        @in_thread(name='t3')\n"
                "        def t3():\n"
                "            play(67, synth='saw', sustain=0.2, release=0.05, amp=0.5)\n"
                "        sleep(0.3)\n"
            )
        w_no = os.path.join(self.tmp_dir, "dist_no.wav")
        w_st = os.path.join(self.tmp_dir, "dist_st.wav")
        stems_dir = os.path.join(self.tmp_dir, "dist_stems_dir")
        r_no = render_script(repro_path, output=w_no, lufs=True)
        r_st = render_script(repro_path, output=w_st, stems_dir=stems_dir, lufs=True)
        self.assertTrue(r_no["ok"], r_no)
        self.assertTrue(r_st["ok"], r_st)

        t_no = r_no["tracks"][0]
        t_st = r_st["tracks"][0]
        self.assertEqual(t_no["peak"], t_st["peak"])
        self.assertEqual(t_no["pre_limiter_peak"], t_st["pre_limiter_peak"])
        self.assertEqual(t_no["lufs"], t_st["lufs"])
        self.assertEqual(
            t_no["spectrum_db"]["brilliance_4k_10k"],
            t_st["spectrum_db"]["brilliance_4k_10k"],
        )
        with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        for stem_name in ("t1.wav", "t2.wav", "t3.wav"):
            self.assertTrue(os.path.exists(os.path.join(stems_dir, stem_name)))

        # 2. Every FX in FX_CLASSES produces byte-identical master PCM with and without stems
        from monochord.backend.base import FXNode, NoteEvent
        from monochord.backend.native.engine import NativeSynthBackend

        for fx_name in sorted(FX_CLASSES.keys()):
            with self.subTest(fx=fx_name):
                if fx_name == "convolve":
                    params = {"ir": "kick"}
                elif fx_name == "reverb":
                    params = {"room": 0.05}
                elif fx_name == "echo":
                    params = {"phase": 0.02, "decay": 0.05}
                else:
                    params = {}

                def _build_engine():
                    eng = NativeSynthBackend(sample_rate=44100)
                    eng.register_fx(FXNode(fx_id="shared_fx", name=fx_name, params=dict(params), start_time=0.0))
                    eng.register_bus_parent("verb", "shared_fx")
                    bnode = FXNode(
                        fx_id="bus_fx",
                        name="level",
                        params={"amp": 0.8, "bus": "verb"},
                        parent_id="shared_fx",
                        bus="verb",
                        start_time=0.0,
                    )
                    bnode.bus_fx = True
                    eng.register_fx(bnode)
                    for idx, ( src, freq ) in enumerate((("t1", 261.63), ("t2", 329.63), ("t3", 392.00))):
                        eng.schedule_note(
                            NoteEvent(
                                synth="saw",
                                freq=freq,
                                start_time=0.0,
                                attack=0.005,
                                decay=0.01,
                                sustain=0.03,
                                release=0.01,
                                sustain_level=0.8,
                                amp=0.45,
                                pan=-0.2 + 0.2 * idx,
                                fx_id="shared_fx",
                                bus="verb",
                                send=0.25,
                                source=src,
                            )
                        )
                    eng.end_fx("bus_fx", 0.06)
                    eng.end_fx("shared_fx", 0.06)
                    eng.tail_mode = "cut"
                    eng.target_length_seconds = 0.08
                    return eng

                eng_no = _build_engine()
                pcm_no = b"".join(eng_no.render_blocks())

                eng_st = _build_engine()
                stem_chunks = {"t1": [], "t2": [], "t3": []}
                pcm_st = b"".join(
                    eng_st.render_blocks(
                        stem_sources=["t1", "t2", "t3"],
                        on_stem_block=lambda s, b: stem_chunks.setdefault(s, []).append(b),
                    )
                )
                self.assertEqual(pcm_no, pcm_st, f"Master PCM differed with stems for FX {fx_name!r}")
                self.assertAlmostEqual(eng_no.pre_limiter_peak, eng_st.pre_limiter_peak, places=12)
                for s_name in ("t1", "t2", "t3"):
                    self.assertTrue( b"".join(stem_chunks[s_name]), f"Empty stem {s_name} for FX {fx_name!r}")

    def test_not_stems_active_matches_stems_active_routing(self):
        """Single-thread `stems_active=False` branch in render_blocks matches `stems_active=True` byte-for-byte."""
        cases = [
            (
                "inner_fx_inside_subgroup_bus",
                "with bus('b', fx=fx('reverb', room=0.3)):\n"
                "    with fx('lpf', cutoff='300hz'):\n"
                "        play(96, synth='saw', sustain=0.15, release=0.05, amp=0.5)\n",
            ),
            (
                "send_bus_without_fx_top_level",
                "with bus('b', amp=0.5, send=0.5):\n"
                "    play(96, synth='saw', sustain=0.15, release=0.05, amp=0.4)\n",
            ),
            (
                "send_bus_without_fx_inside_enclosing_fx",
                "with fx('lpf', cutoff='300hz'):\n"
                "    with bus('b', amp=[(0, 0.5), (1, 0.5)], send=0.5):\n"
                "        play(96, synth='saw', sustain=0.15, release=0.05, amp=0.4)\n",
            ),
            (
                "subgroup_bus_without_fx_inside_enclosing_fx",
                "with fx('lpf', cutoff='300hz'):\n"
                "    with bus('b', amp=[(0, 0.5), (1, 0.5)]):\n"
                "        play(96, synth='saw', sustain=0.15, release=0.05, amp=0.4)\n",
            ),
        ]
        for label, body in cases:
            with self.subTest(case=label):
                script_path = os.path.join(self.tmp_dir, f"nsa_{label}.py")
                indented = "\n".join("    " + line for line in body.splitlines())
                with open(script_path, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False):\n"
                        "    use_bpm(240)\n"
                        f"{indented}\n"
                    )
                w_no = os.path.join(self.tmp_dir, f"nsa_{label}_no.wav")
                w_st = os.path.join(self.tmp_dir, f"nsa_{label}_st.wav")
                stems_dir = os.path.join(self.tmp_dir, f"nsa_{label}_stems")
                r_no = render_script(script_path, output=w_no, lufs=False)
                r_st = render_script(script_path, output=w_st, stems_dir=stems_dir, lufs=False)
                self.assertTrue(r_no["ok"], r_no)
                self.assertTrue(r_st["ok"], r_st)
                with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

    def test_reused_bus_fx_retiming_under_late_tempo_map(self):
        """Reused bus FX nodes retime their union span and parameters when a late tempo_map is entered."""
        from monochord.dsl.threads import Session, set_session
        from monochord.dsl.time import tempo_map

        for pass_fx_second_time in (True, False):
            with self.subTest(pass_fx_second_time=pass_fx_second_time):
                session = Session()
                set_session(session)
                use_bpm(120)  # initially 1 beat = 0.5s

                @in_thread(name="worker")
                def _w():
                    with bus("verb", fx=fx("echo", phase=1, decay=2), send=0.5):
                        play(60, sustain=0.5, release=0.1)
                        sleep(2)
                    sleep(2)
                    if pass_fx_second_time:
                        with bus("verb", fx=fx("echo", phase=1, decay=2), send=0.5):
                            play(67, sustain=0.5, release=0.1)
                            sleep(2)
                    else:
                        with bus("verb", send=0.5):
                            play(67, sustain=0.5, release=0.1)
                            sleep(2)

                # Late tempo_map on conductor clock: 60 BPM (1 beat = 1.0s) across beats 0..8
                with tempo_map([(0, 60), (8, 60)], curve="step"):
                    sleep(6)

                bus_nodes = [n for n in session.backend._fx_nodes.values() if n.bus == "verb"]
                self.assertEqual(len(bus_nodes), 1)
                en = bus_nodes[0]
                # At 60 BPM: phase=1 beat -> 1.0s, decay=2 beats -> 2.0s
                self.assertAlmostEqual(en.params["phase"], 1.0, places=6)
                self.assertAlmostEqual(en.params["decay"], 2.0, places=6)
                # Union span: block 1 starts at beat 0 (0.0s), block 2 exits at beat 6 (6.0s) + 2.0s decay tail = 8.0s
                self.assertAlmostEqual(en.start_time, 0.0, places=6)
                self.assertGreaterEqual(en.end_time, 8.0 - 1e-6)

                # Also verify when opened in two top-level blocks on the conductor thread around @in_thread workers
                session2 = Session()
                set_session(session2)
                use_bpm(120)

                with bus("verb", fx=fx("echo", phase=1, decay=2), send=0.5):
                    @in_thread(name="w1")
                    def _w1():
                        play(60, sustain=0.2, release=0.05)
                        sleep(1)

                if pass_fx_second_time:
                    with bus("verb", fx=fx("echo", phase=1, decay=2), send=0.5):
                        @in_thread(name="w2")
                        def _w2():
                            sleep(2)
                            play(67, sustain=0.2, release=0.05)
                            sleep(1)
                else:
                    with bus("verb", send=0.5):
                        @in_thread(name="w2")
                        def _w2():
                            sleep(2)
                            play(67, sustain=0.2, release=0.05)
                            sleep(1)

                with tempo_map([(0, 60), (4, 60)], curve="step"):
                    sleep(3)

                bus_nodes2 = [n for n in session2.backend._fx_nodes.values() if n.bus == "verb"]
                self.assertEqual(len(bus_nodes2), 1)
                en2 = bus_nodes2[0]
                self.assertAlmostEqual(en2.params["phase"], 1.0, places=6)
                self.assertAlmostEqual(en2.params["decay"], 2.0, places=6)
                self.assertAlmostEqual(en2.start_time, 0.0, places=6)
                # Second note at beat 2 (2.0s at 60 BPM) + dur 0.25s + 2.0s echo decay = 4.25s
                self.assertGreaterEqual(en2.end_time, 4.25 - 1e-6)

    def test_check_audio_and_render_stems_agree_on_insert_and_send_buses(self):
        """`check --audio` and `render --stems` agree on stem sources for insert and send buses, and master WAV is byte-identical."""
        from monochord.check import check_script, format_report

        script_path = os.path.join(self.tmp_dir, "repro_qf4.py")
        with open(script_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('render/out.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    with bus('o', fx=fx('lpf', cutoff='150hz')):\n"
                "        with bus('i', fx=fx('level')):\n"
                "            play(60, synth='saw', sustain=0.5, release=0.1)\n"
            )

        chk_dry = check_script(script_path, analyze_audio=False)
        self.assertTrue(chk_dry["ok"], chk_dry)
        self.assertEqual(chk_dry["tracks"][0]["stems"], [])

        chk_aud = check_script(script_path, analyze_audio=True)
        self.assertTrue(chk_aud["ok"], chk_aud)
        chk_sources = [s["source"] for s in chk_aud["tracks"][0]["stems"]]
        self.assertEqual(chk_sources, ["main"])
        formatted_chk = format_report(chk_aud)
        self.assertNotIn("stem stem_i:", formatted_chk)
        self.assertNotIn("stem stem_o:", formatted_chk)
        self.assertEqual(sorted(chk_aud["tracks"][0]["buses"].keys()), ["i", "o"])

        out_no_stems = os.path.join(self.tmp_dir, "render", "no_stems.wav")
        out_with_stems = os.path.join(self.tmp_dir, "render", "with_stems.wav")
        st_dir = os.path.join(self.tmp_dir, "render", "st")
        rep_no_stems = render_script(script_path, output=out_no_stems, lufs=False)
        rep_stems = render_script(script_path, output=out_with_stems, stems_dir=st_dir, lufs=False)
        self.assertTrue(rep_no_stems["ok"], rep_no_stems)
        self.assertTrue(rep_stems["ok"], rep_stems)

        ren_sources = [s["source"] for s in rep_stems["tracks"][0]["stems"]]
        self.assertEqual(chk_sources, ren_sources)
        self.assertEqual(sorted(os.listdir(st_dir)), ["main.wav"])
        for st in rep_stems["tracks"][0]["stems"]:
            if not st["silent"]:
                self.assertTrue(os.path.isfile(st["path"]), f"Missing stem file for {st['source']}")

        with open(out_no_stems, "rb") as f1, open(out_with_stems, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

        # With bus_stems=True, both insert-bus stems are listed and written, and master remains byte-identical
        out_bus_stems = os.path.join(self.tmp_dir, "render", "with_bus_stems.wav")
        st_bus_dir = os.path.join(self.tmp_dir, "render", "st_bus")
        rep_bus_stems = render_script(
            script_path, output=out_bus_stems, stems_dir=st_bus_dir, bus_stems=True, lufs=False
        )
        self.assertTrue(rep_bus_stems["ok"], rep_bus_stems)
        self.assertEqual(
            [s["source"] for s in rep_bus_stems["tracks"][0]["stems"]],
            ["main", "stem_i", "stem_o"],
        )
        self.assertEqual(sorted(os.listdir(st_bus_dir)), ["main.wav", "stem_i.wav", "stem_o.wav"])
        with open(out_no_stems, "rb") as f1, open(out_bus_stems, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_nested_insert_bus_meters_outer_bus(self):
        """Nested buses meter both inner (`i`) and outer (`o`) buses on the signal passing through each bus's chain."""
        # 1. Outer insert bus with LPF wrapping inner insert bus with FX
        p_lpf = os.path.join(self.tmp_dir, "nested_lpf.py")
        p_lpf_ref = os.path.join(self.tmp_dir, "nested_lpf_ref.py")
        with open(p_lpf, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('o', fx=fx('lpf', cutoff='400hz')):\n"
                "        with bus('i', fx=fx('level', amp=0.8)):\n"
                "            play(60, synth='saw', sustain=0.3, release=0.05)\n"
                "            sleep(0.35)\n"
            )
        with open(p_lpf_ref, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with fx('lpf', cutoff='400hz'):\n"
                "        with fx('level', amp=0.8):\n"
                "            play(60, synth='saw', sustain=0.3, release=0.05)\n"
                "            sleep(0.35)\n"
            )
        w_lpf_no = os.path.join(self.tmp_dir, "nested_lpf_no.wav")
        w_lpf_st = os.path.join(self.tmp_dir, "nested_lpf_st.wav")
        w_lpf_bst = os.path.join(self.tmp_dir, "nested_lpf_bst.wav")
        w_lpf_ref = os.path.join(self.tmp_dir, "nested_lpf_ref.wav")
        st_lpf = os.path.join(self.tmp_dir, "st_lpf")
        bst_lpf = os.path.join(self.tmp_dir, "bst_lpf")

        r_lpf_no = render_script(p_lpf, output=w_lpf_no, lufs=False)
        r_lpf_st = render_script(p_lpf, output=w_lpf_st, stems_dir=st_lpf, lufs=False)
        r_lpf_bst = render_script(p_lpf, output=w_lpf_bst, stems_dir=bst_lpf, bus_stems=True, lufs=False)
        r_lpf_ref = render_script(p_lpf_ref, output=w_lpf_ref, lufs=False)
        self.assertTrue(r_lpf_no["ok"], r_lpf_no)
        self.assertTrue(r_lpf_st["ok"], r_lpf_st)
        self.assertTrue(r_lpf_bst["ok"], r_lpf_bst)
        self.assertTrue(r_lpf_ref["ok"], r_lpf_ref)

        buses_lpf = r_lpf_no["tracks"][0]["buses"]
        self.assertEqual(sorted(buses_lpf.keys()), ["i", "o"])
        self.assertGreater(buses_lpf["o"]["peak_db"], -40.0)
        self.assertGreater(buses_lpf["o"]["rms_db"], -40.0)
        # Quickfix 6: inner bus 'i' is metered at its own output before outer bus 'o' 400 Hz LPF
        self.assertGreater(buses_lpf["i"]["peak_db"], buses_lpf["o"]["peak_db"] + 1.0)
        self.assertGreater(buses_lpf["i"]["rms_db"], buses_lpf["o"]["rms_db"] + 0.3)
        self.assertGreater(
            buses_lpf["i"]["spectrum_db"]["brilliance_4k_10k"]
            - buses_lpf["o"]["spectrum_db"]["brilliance_4k_10k"],
            20.0,
        )
        self.assertAlmostEqual(buses_lpf["o"]["rms_db"], r_lpf_no["tracks"][0]["rms_db"], delta=0.15)
        self.assertEqual(buses_lpf, r_lpf_bst["tracks"][0]["buses"])

        stems_by_src = {s["source"]: s for s in r_lpf_bst["tracks"][0]["stems"]}
        self.assertAlmostEqual(stems_by_src["stem_i"]["peak_db"], buses_lpf["i"]["peak_db"], places=1)
        self.assertAlmostEqual(stems_by_src["stem_o"]["peak_db"], buses_lpf["o"]["peak_db"], places=1)

        with open(w_lpf_no, "rb") as f_no, open(w_lpf_st, "rb") as f_st, open(w_lpf_bst, "rb") as f_bst, open(w_lpf_ref, "rb") as f_ref:
            b_no = f_no.read()
            self.assertEqual(b_no, f_st.read())
            self.assertEqual(b_no, f_bst.read())
            self.assertEqual(b_no, f_ref.read())

        # 2. Outer insert bus with amp=0.5 (and no FX) wrapping inner insert bus
        p_amp = os.path.join(self.tmp_dir, "nested_amp.py")
        p_amp_ref = os.path.join(self.tmp_dir, "nested_amp_ref.py")
        with open(p_amp, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    with bus('o', amp=0.5):\n"
                "        with bus('i'):\n"
                "            play(60, synth='saw', sustain=1.0)\n"
            )
        with open(p_amp_ref, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    play(60, synth='saw', sustain=1.0, amp=0.4)\n"
            )
        w_amp_no = os.path.join(self.tmp_dir, "nested_amp_no.wav")
        w_amp_bst = os.path.join(self.tmp_dir, "nested_amp_bst.wav")
        w_amp_ref = os.path.join(self.tmp_dir, "nested_amp_ref.wav")
        bst_amp = os.path.join(self.tmp_dir, "bst_amp")

        r_amp_no = render_script(p_amp, output=w_amp_no, lufs=False)
        r_amp_bst = render_script(p_amp, output=w_amp_bst, stems_dir=bst_amp, bus_stems=True, lufs=False)
        r_amp_ref = render_script(p_amp_ref, output=w_amp_ref, lufs=False)
        self.assertTrue(r_amp_no["ok"], r_amp_no)
        self.assertTrue(r_amp_bst["ok"], r_amp_bst)
        self.assertTrue(r_amp_ref["ok"], r_amp_ref)

        buses_amp = r_amp_no["tracks"][0]["buses"]
        self.assertEqual(sorted(buses_amp.keys()), ["i", "o"])
        self.assertGreater(buses_amp["o"]["peak_db"], -40.0)
        self.assertGreater(buses_amp["o"]["rms_db"], -40.0)
        # Quickfix 6: inner bus 'i' is metered before outer bus 'o' amp=0.5 (~6.02 dB hotter), while 'o' matches master
        self.assertAlmostEqual(buses_amp["i"]["peak_db"] - buses_amp["o"]["peak_db"], 6.02, delta=0.2)
        self.assertAlmostEqual(buses_amp["i"]["rms_db"] - buses_amp["o"]["rms_db"], 6.02, delta=0.2)
        self.assertAlmostEqual(buses_amp["o"]["rms_db"], r_amp_no["tracks"][0]["rms_db"], delta=0.15)
        self.assertEqual(buses_amp, r_amp_bst["tracks"][0]["buses"])

        stems_amp_by_src = {s["source"]: s for s in r_amp_bst["tracks"][0]["stems"]}
        self.assertIn("stem_i", stems_amp_by_src)
        self.assertIn("stem_o", stems_amp_by_src)
        self.assertAlmostEqual(stems_amp_by_src["stem_i"]["peak_db"], buses_amp["i"]["peak_db"], places=1)
        self.assertAlmostEqual(stems_amp_by_src["stem_o"]["peak_db"], buses_amp["o"]["peak_db"], places=1)

        with open(w_amp_no, "rb") as f_no, open(w_amp_bst, "rb") as f_bst, open(w_amp_ref, "rb") as f_ref:
            b_no = f_no.read()
            self.assertEqual(b_no, f_bst.read())
            self.assertEqual(b_no, f_ref.read())

        # 3. Outer insert bus with amp envelope wrapping inner insert bus with FX
        p_env = os.path.join(self.tmp_dir, "nested_env.py")
        with open(p_env, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('o', amp=[(0, 0.5), (1, 0.5)]):\n"
                "        with bus('i', fx=fx('level', amp=0.8)):\n"
                "            play(60, synth='saw', sustain=0.3, release=0.05)\n"
                "            sleep(0.35)\n"
            )
        w_env = os.path.join(self.tmp_dir, "nested_env.wav")
        r_env = render_script(p_env, output=w_env, lufs=False)
        self.assertTrue(r_env["ok"], r_env)
        buses_env = r_env["tracks"][0]["buses"]
        self.assertEqual(sorted(buses_env.keys()), ["i", "o"])
        self.assertGreater(buses_env["o"]["peak_db"], -40.0)
        self.assertAlmostEqual(buses_env["i"]["peak_db"] - buses_env["o"]["peak_db"], 6.02, delta=0.2)
        self.assertAlmostEqual(buses_env["i"]["rms_db"] - buses_env["o"]["rms_db"], 6.02, delta=0.2)
        self.assertAlmostEqual(buses_env["o"]["rms_db"], r_env["tracks"][0]["rms_db"], delta=0.15)

        # 4. Outer send bus wrapping inner insert bus with FX
        p_send = os.path.join(self.tmp_dir, "nested_send.py")
        with open(p_send, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with bus('o', fx=fx('reverb', room=0.4), send=0.3):\n"
                "        with bus('i', fx=fx('level', amp=0.8)):\n"
                "            play(60, synth='saw', sustain=0.3, release=0.05)\n"
                "            sleep(0.35)\n"
            )
        w_send = os.path.join(self.tmp_dir, "nested_send.wav")
        r_send = render_script(p_send, output=w_send, lufs=False)
        self.assertTrue(r_send["ok"], r_send)
        buses_send = r_send["tracks"][0]["buses"]
        self.assertEqual(sorted(buses_send.keys()), ["i", "o"])
        self.assertGreater(buses_send["o"]["peak_db"], -40.0)
        self.assertGreater(buses_send["o"]["rms_db"], -50.0)

    def test_insert_bus_inside_send_bus_at_start_tempo_map_and_outer_bus(self):
        """Insert bus inside a send bus feeds 100% to insert path and taps send bus at start, in tempo_map, and inside outer bus(fx=...)."""
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.5)\nwith tempo_map([(0, 180), (2, 240)], curve='linear'):\n    sleep(0.25)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('lpf', cutoff='3000hz')):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            with self.subTest(context=ctx_label):
                body_send = (
                    "with bus('reverb', fx=fx('level', amp=1.0), send=0.5):\n"
                    "    with bus('gamelan', fx=fx('lpf', cutoff='2000hz')):\n"
                    "        play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                )
                body_dry = (
                    "with bus('gamelan', fx=fx('lpf', cutoff='2000hz')):\n"
                    "    play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                )
                ind_send = "\n".join(indent + line for line in body_send.splitlines())
                ind_dry = "\n".join(indent + line for line in body_dry.splitlines())
                full_send = "\n".join("    " + line for line in (prefix + ind_send).splitlines())
                full_dry = "\n".join("    " + line for line in (prefix + ind_dry).splitlines())

                p_send = os.path.join(self.tmp_dir, f"ins_in_send_{ctx_label}.py")
                p_dry = os.path.join(self.tmp_dir, f"ins_in_send_dry_{ctx_label}.py")
                with open(p_send, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        f"{full_send}\n"
                        "    sleep(0.35)\n"
                    )
                with open(p_dry, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        f"{full_dry}\n"
                        "    sleep(0.35)\n"
                    )

                w_no = os.path.join(self.tmp_dir, f"ins_in_send_{ctx_label}_no.wav")
                w_st = os.path.join(self.tmp_dir, f"ins_in_send_{ctx_label}_st.wav")
                w_bst = os.path.join(self.tmp_dir, f"ins_in_send_{ctx_label}_bst.wav")
                w_dry = os.path.join(self.tmp_dir, f"ins_in_send_{ctx_label}_dry.wav")
                st_dir = os.path.join(self.tmp_dir, f"st_{ctx_label}")
                bst_dir = os.path.join(self.tmp_dir, f"bst_{ctx_label}")

                r_no = render_script(p_send, output=w_no, lufs=False)
                r_st = render_script(p_send, output=w_st, stems_dir=st_dir, lufs=False)
                r_bst = render_script(p_send, output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False)
                r_dry = render_script(p_dry, output=w_dry, lufs=False)

                self.assertTrue(r_no["ok"], r_no)
                self.assertTrue(r_st["ok"], r_st)
                self.assertTrue(r_bst["ok"], r_bst)
                self.assertTrue(r_dry["ok"], r_dry)

                buses = r_no["tracks"][0]["buses"]
                self.assertGreater(buses["gamelan"]["rms_db"], -35.0)
                self.assertGreater(buses["reverb"]["rms_db"], -40.0)
                # Send is 0.5 (-6.02 dB) of gamelan's post-FX output
                self.assertAlmostEqual(
                    buses["gamelan"]["rms_db"] - buses["reverb"]["rms_db"],
                    6.02,
                    delta=0.25,
                )
                # Master is louder than dry-only because 1.0 dry + 0.5 send = 1.5x (+3.52 dB)
                self.assertAlmostEqual(
                    r_no["tracks"][0]["rms_db"] - r_dry["tracks"][0]["rms_db"],
                    3.52,
                    delta=0.25,
                )
                if ctx_label == "in_outer_bus":
                    self.assertGreater(buses["outer"]["rms_db"], -35.0)
                    self.assertAlmostEqual(
                        buses["outer"]["rms_db"],
                        r_no["tracks"][0]["rms_db"],
                        delta=0.2,
                    )

                with open(w_no, "rb") as f1, open(w_st, "rb") as f2, open(w_bst, "rb") as f3:
                    pcm_no = f1.read()
                    self.assertEqual(pcm_no, f2.read())
                    self.assertEqual(pcm_no, f3.read())

    def test_in_thread_group_bus_under_send_bus_with_event_send_override(self):
        """@in_thread(bus='drums') under a send bus with sample(..., send=0.05) keeps drums at 100% insert and sends 5% to reverb."""
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.1)\nwith tempo_map([(0, 180), (1, 240)], curve='linear'):\n    sleep(0.1)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('lpf', cutoff='4000hz')):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            for drums_has_fx in (False, True):
                sub_label = f"{ctx_label}_fx_{drums_has_fx}"
                with self.subTest(case=sub_label):
                    drums_setup = (
                        "with bus('drums', fx=fx('level', amp=1.0)):\n    pass\n"
                        if drums_has_fx
                        else ""
                    )
                    body_005 = (
                        f"{drums_setup}"
                        "with bus('reverb', fx=fx('reverb', room=0.7, mix=1.0), send=0.2):\n"
                        "    @in_thread(bus='drums')\n"
                        "    def drums():\n"
                        "        sample('kick', amp=0.8, send=0.05)\n"
                        "        sleep(0.25)\n"
                    )
                    body_default = (
                        f"{drums_setup}"
                        "with bus('reverb', fx=fx('reverb', room=0.7, mix=1.0), send=0.2):\n"
                        "    @in_thread(bus='drums')\n"
                        "    def drums():\n"
                        "        sample('kick', amp=0.8)\n"
                        "        sleep(0.25)\n"
                    )
                    ind_005 = "\n".join(indent + line for line in body_005.splitlines())
                    ind_def = "\n".join(indent + line for line in body_default.splitlines())
                    full_005 = "\n".join("    " + line for line in (prefix + ind_005).splitlines())
                    full_def = "\n".join("    " + line for line in (prefix + ind_def).splitlines())

                    p_005 = os.path.join(self.tmp_dir, f"drums_005_{sub_label}.py")
                    p_def = os.path.join(self.tmp_dir, f"drums_def_{sub_label}.py")
                    with open(p_005, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, length=0.5, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_005}\n"
                        )
                    with open(p_def, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, length=0.5, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_def}\n"
                        )

                    w_005 = os.path.join(self.tmp_dir, f"drums_005_{sub_label}.wav")
                    w_005_st = os.path.join(self.tmp_dir, f"drums_005_{sub_label}_st.wav")
                    w_def = os.path.join(self.tmp_dir, f"drums_def_{sub_label}.wav")
                    st_dir = os.path.join(self.tmp_dir, f"drums_st_{sub_label}")

                    r_005 = render_script(p_005, output=w_005, lufs=False)
                    r_005_st = render_script(p_005, output=w_005_st, stems_dir=st_dir, bus_stems=True, lufs=False)
                    r_def = render_script(p_def, output=w_def, lufs=False)

                    self.assertTrue(r_005["ok"], r_005)
                    self.assertTrue(r_005_st["ok"], r_005_st)
                    self.assertTrue(r_def["ok"], r_def)

                    buses_005 = r_005["tracks"][0]["buses"]
                    buses_def = r_def["tracks"][0]["buses"]

                    # Drums bus is on the 100% insert path in both cases (never turned into a -53 dB 5% send!)
                    self.assertGreater(buses_005["drums"]["rms_db"], -30.0)
                    self.assertAlmostEqual(
                        buses_005["drums"]["rms_db"],
                        buses_def["drums"]["rms_db"],
                        places=2,
                    )
                    # Reverb bus gets audio in both cases (never -120 dB)
                    self.assertGreater(buses_005["reverb"]["rms_db"], -65.0)
                    self.assertGreater(buses_def["reverb"]["rms_db"], -55.0)
                    # send=0.2 is 4x (+12.04 dB) louder on the reverb bus than send=0.05
                    self.assertAlmostEqual(
                        buses_def["reverb"]["rms_db"] - buses_005["reverb"]["rms_db"],
                        12.04,
                        delta=0.5,
                    )
                    # Master level is audible and louder with 20% send than 5% send
                    self.assertGreater(r_005["tracks"][0]["rms_db"], -30.0)
                    self.assertGreater(r_def["tracks"][0]["rms_db"], -30.0)
                    self.assertGreater(r_def["tracks"][0]["rms_db"], r_005["tracks"][0]["rms_db"])
                    if ctx_label == "in_outer_bus":
                        self.assertGreater(buses_005["outer"]["rms_db"], -30.0)
                        self.assertAlmostEqual(
                            buses_005["outer"]["rms_db"],
                            r_005["tracks"][0]["rms_db"],
                            delta=0.2,
                        )

                    with open(w_005, "rb") as f1, open(w_005_st, "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())

    def test_fx_lpf_around_insert_or_send_bus_at_start_tempo_map_and_outer_bus(self):
        """Row 1: `with fx('lpf')` around an insert or send bus at start, in tempo_map, and inside outer bus(fx=...)."""
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.5)\nwith tempo_map([(0, 180), (2, 240)], curve='linear'):\n    sleep(0.25)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('level', amp=0.9)):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            for bus_kind, bus_header in [
                ("insert", "with bus('b', fx=fx('level', amp=0.8)):"),
                ("send", "with bus('b', fx=fx('level', amp=1.0), send=0.5):"),
            ]:
                sub_label = f"{ctx_label}_{bus_kind}"
                with self.subTest(case=sub_label):
                    body_lpf = (
                        "with fx('lpf', cutoff='150hz'):\n"
                        f"    {bus_header}\n"
                        "        play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                    )
                    body_nolpf = (
                        f"{bus_header}\n"
                        "    play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                    )
                    ind_lpf = "\n".join(indent + line for line in body_lpf.splitlines())
                    ind_nolpf = "\n".join(indent + line for line in body_nolpf.splitlines())
                    full_lpf = "\n".join("    " + line for line in (prefix + ind_lpf).splitlines())
                    full_nolpf = "\n".join("    " + line for line in (prefix + ind_nolpf).splitlines())

                    p_lpf = os.path.join(self.tmp_dir, f"row1_lpf_{sub_label}.py")
                    p_nolpf = os.path.join(self.tmp_dir, f"row1_nolpf_{sub_label}.py")
                    with open(p_lpf, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_lpf}\n"
                            "    sleep(0.35)\n"
                        )
                    with open(p_nolpf, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_nolpf}\n"
                            "    sleep(0.35)\n"
                        )

                    w_no = os.path.join(self.tmp_dir, f"row1_{sub_label}_no.wav")
                    w_st = os.path.join(self.tmp_dir, f"row1_{sub_label}_st.wav")
                    w_nolpf = os.path.join(self.tmp_dir, f"row1_{sub_label}_nolpf.wav")
                    st_dir = os.path.join(self.tmp_dir, f"row1_st_{sub_label}")

                    r_no = render_script(p_lpf, output=w_no, lufs=False)
                    r_st = render_script(p_lpf, output=w_st, stems_dir=st_dir, bus_stems=True, lufs=False)
                    r_nolpf = render_script(p_nolpf, output=w_nolpf, lufs=False)

                    self.assertTrue(r_no["ok"], r_no)
                    self.assertTrue(r_st["ok"], r_st)
                    self.assertTrue(r_nolpf["ok"], r_nolpf)

                    buses = r_no["tracks"][0]["buses"]
                    buses_nolpf = r_nolpf["tracks"][0]["buses"]
                    if bus_kind == "send":
                        self.assertGreater(buses["b"]["rms_db"], -45.0)
                        self.assertLess(buses["b"]["rms_db"] + 3.0, buses_nolpf["b"]["rms_db"])
                    else:
                        self.assertGreater(buses["b"]["rms_db"], -35.0)
                    self.assertGreater(r_no["tracks"][0]["rms_db"], -45.0)
                    # Enclosing LPF attenuates the master relative to no-LPF
                    self.assertLess(r_no["tracks"][0]["rms_db"] + 3.0, r_nolpf["tracks"][0]["rms_db"])
                    if ctx_label == "in_outer_bus":
                        self.assertGreater(buses["outer"]["rms_db"], -45.0)
                        self.assertAlmostEqual(
                            buses["outer"]["rms_db"],
                            r_no["tracks"][0]["rms_db"],
                            delta=0.2,
                        )

                    with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())

    def test_insert_bus_inside_insert_bus_at_start_tempo_map_and_outer_bus(self):
        """Row 2: insert bus inside an insert bus at start, in tempo_map, and inside outer bus(fx=...)."""
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.5)\nwith tempo_map([(0, 180), (2, 240)], curve='linear'):\n    sleep(0.25)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('level', amp=0.9)):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            with self.subTest(context=ctx_label):
                body = (
                    "with bus('o', fx=fx('lpf', cutoff='150hz'), amp=0.5):\n"
                    "    with bus('i', fx=fx('level', amp=0.8)):\n"
                    "        play(60, synth='saw', sustain=0.3, release=0.05, amp=0.5)\n"
                )
                ind = "\n".join(indent + line for line in body.splitlines())
                full = "\n".join("    " + line for line in (prefix + ind).splitlines())

                p = os.path.join(self.tmp_dir, f"row2_{ctx_label}.py")
                with open(p, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        f"{full}\n"
                        "    sleep(0.35)\n"
                    )

                w_no = os.path.join(self.tmp_dir, f"row2_{ctx_label}_no.wav")
                w_st = os.path.join(self.tmp_dir, f"row2_{ctx_label}_st.wav")
                w_bst = os.path.join(self.tmp_dir, f"row2_{ctx_label}_bst.wav")
                st_dir = os.path.join(self.tmp_dir, f"row2_st_{ctx_label}")
                bst_dir = os.path.join(self.tmp_dir, f"row2_bst_{ctx_label}")

                r_no = render_script(p, output=w_no, lufs=False)
                r_st = render_script(p, output=w_st, stems_dir=st_dir, lufs=False)
                r_bst = render_script(p, output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False)

                self.assertTrue(r_no["ok"], r_no)
                self.assertTrue(r_st["ok"], r_st)
                self.assertTrue(r_bst["ok"], r_bst)

                buses = r_no["tracks"][0]["buses"]
                self.assertGreater(buses["i"]["rms_db"], -45.0)
                self.assertGreater(buses["o"]["rms_db"], -45.0)
                self.assertGreater(r_no["tracks"][0]["rms_db"], -45.0)
                # Quickfix 6: each insert bus is metered at its own output before parent bus processing
                self.assertGreater(buses["i"]["rms_db"] - buses["o"]["rms_db"], 10.0)
                if ctx_label == "in_outer_bus":
                    self.assertGreater(buses["outer"]["rms_db"], -45.0)
                    self.assertAlmostEqual(
                        buses["o"]["rms_db"] - buses["outer"]["rms_db"],
                        0.92,
                        delta=0.2,
                    )
                    self.assertAlmostEqual(
                        buses["outer"]["rms_db"],
                        r_no["tracks"][0]["rms_db"],
                        delta=0.2,
                    )
                else:
                    self.assertAlmostEqual(
                        buses["o"]["rms_db"],
                        r_no["tracks"][0]["rms_db"],
                        delta=0.2,
                    )

                with open(w_no, "rb") as f1, open(w_st, "rb") as f2, open(w_bst, "rb") as f3:
                    pcm_no = f1.read()
                    self.assertEqual(pcm_no, f2.read())
                    self.assertEqual(pcm_no, f3.read())

    def test_send_bus_inside_insert_bus_at_start_tempo_map_and_outer_bus(self):
        """Send bus nested inside an insert bus applies the insert bus's gain/envelope once (never squared) at start, in tempo_map, and inside outer bus(fx=...)."""
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.5)\nwith tempo_map([(0, 180), (2, 240)], curve='linear'):\n    sleep(0.25)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('lpf', cutoff='3000hz')):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            for grp_fx, verb_fx in [
                ("fx=fx('level', amp=1.0), ", "fx=fx('level', amp=1.0), "),
                ("", ""),
            ]:
                sub_label = f"{ctx_label}_fx_{bool(grp_fx)}"
                with self.subTest(case=sub_label):
                    body_scalar = (
                        f"with bus('grp', {grp_fx}amp=0.5):\n"
                        f"    with bus('verb', {verb_fx}send=1.0):\n"
                        "        play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                    )
                    body_env = (
                        f"with bus('grp', {grp_fx}amp=[(0, 0.5), (4, 0.5)]):\n"
                        f"    with bus('verb', {verb_fx}send=1.0):\n"
                        "        play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                    )
                    body_dry = (
                        f"with bus('grp', {grp_fx}amp=0.5):\n"
                        "    play(60, synth='saw', sustain=0.3, release=0.05, amp=0.4)\n"
                    )
                    ind_sc = "\n".join(indent + line for line in body_scalar.splitlines())
                    ind_env = "\n".join(indent + line for line in body_env.splitlines())
                    ind_dry = "\n".join(indent + line for line in body_dry.splitlines())
                    full_sc = "\n".join("    " + line for line in (prefix + ind_sc).splitlines())
                    full_env = "\n".join("    " + line for line in (prefix + ind_env).splitlines())
                    full_dry = "\n".join("    " + line for line in (prefix + ind_dry).splitlines())

                    p_sc = os.path.join(self.tmp_dir, f"send_in_ins_sc_{sub_label}.py")
                    p_env = os.path.join(self.tmp_dir, f"send_in_ins_env_{sub_label}.py")
                    p_dry = os.path.join(self.tmp_dir, f"send_in_ins_dry_{sub_label}.py")
                    for p, full in [(p_sc, full_sc), (p_env, full_env), (p_dry, full_dry)]:
                        with open(p, "w") as f:
                            f.write(
                                "from monochord import *\n"
                                "from monochord import bus\n"
                                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                                "    use_bpm(240)\n"
                                f"{full}\n"
                                "    sleep(0.35)\n"
                            )

                    w_sc = os.path.join(self.tmp_dir, f"send_in_ins_sc_{sub_label}.wav")
                    w_sc_st = os.path.join(self.tmp_dir, f"send_in_ins_sc_st_{sub_label}.wav")
                    w_env = os.path.join(self.tmp_dir, f"send_in_ins_env_{sub_label}.wav")
                    w_dry = os.path.join(self.tmp_dir, f"send_in_ins_dry_{sub_label}.wav")
                    st_dir = os.path.join(self.tmp_dir, f"send_in_ins_st_{sub_label}")

                    r_sc = render_script(p_sc, output=w_sc, lufs=False)
                    r_sc_st = render_script(p_sc, output=w_sc_st, stems_dir=st_dir, bus_stems=True, lufs=False)
                    r_env = render_script(p_env, output=w_env, lufs=False)
                    r_dry = render_script(p_dry, output=w_dry, lufs=False)

                    self.assertTrue(r_sc["ok"], r_sc)
                    self.assertTrue(r_sc_st["ok"], r_sc_st)
                    self.assertTrue(r_env["ok"], r_env)
                    self.assertTrue(r_dry["ok"], r_dry)

                    buses_sc = r_sc["tracks"][0]["buses"]
                    buses_env = r_env["tracks"][0]["buses"]
                    buses_dry = r_dry["tracks"][0]["buses"]

                    # Scalar amp=0.5 and breakpoint amp=[(0, 0.5), (4, 0.5)] agree on grp, verb, and master
                    self.assertAlmostEqual(buses_sc["grp"]["rms_db"], buses_env["grp"]["rms_db"], delta=0.1)
                    self.assertAlmostEqual(buses_sc["verb"]["rms_db"], buses_env["verb"]["rms_db"], delta=0.1)
                    self.assertAlmostEqual(r_sc["tracks"][0]["rms_db"], r_env["tracks"][0]["rms_db"], delta=0.1)

                    # 1.0 dry + 1.0 send doubles the signal in grp (+6.02 dB), never attenuating send by 0.5^2
                    self.assertAlmostEqual(
                        buses_sc["grp"]["rms_db"] - buses_dry["grp"]["rms_db"],
                        6.02,
                        delta=0.25,
                    )
                    self.assertAlmostEqual(
                        r_sc["tracks"][0]["rms_db"] - r_dry["tracks"][0]["rms_db"],
                        6.02,
                        delta=0.25,
                    )
                    if ctx_label == "in_outer_bus":
                        self.assertGreater(buses_sc["outer"]["rms_db"], -35.0)
                        self.assertAlmostEqual(
                            buses_sc["outer"]["rms_db"],
                            r_sc["tracks"][0]["rms_db"],
                            delta=0.2,
                        )

                    with open(w_sc, "rb") as f1, open(w_sc_st, "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())

    def test_send_param_on_event_in_insert_bus_without_send_bus_keeps_insert_level(self):
        """Passing send= on an event inside an insert bus when no send bus exists never attenuates the insert bus."""
        p_with_send = os.path.join(self.tmp_dir, "ins_only_send.py")
        p_no_send = os.path.join(self.tmp_dir, "ins_only_nosend.py")
        with open(p_with_send, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    with bus('drums', fx=fx('compressor', threshold_db=-12)):\n"
                "        sample('kick', amp=0.8, send=0.05)\n"
                "        sleep(0.5)\n"
            )
        with open(p_no_send, "w") as f:
            f.write(
                "from monochord import *\n"
                "from monochord import bus\n"
                "with run_track('out.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    with bus('drums', fx=fx('compressor', threshold_db=-12)):\n"
                "        sample('kick', amp=0.8)\n"
                "        sleep(0.5)\n"
            )
        w1 = os.path.join(self.tmp_dir, "ins_only_1.wav")
        w2 = os.path.join(self.tmp_dir, "ins_only_2.wav")
        r1 = render_script(p_with_send, output=w1, lufs=False)
        r2 = render_script(p_no_send, output=w2, lufs=False)
        self.assertTrue(r1["ok"], r1)
        self.assertTrue(r2["ok"], r2)
        self.assertGreater(r1["tracks"][0]["buses"]["drums"]["rms_db"], -30.0)
        self.assertAlmostEqual(
            r1["tracks"][0]["buses"]["drums"]["rms_db"],
            r2["tracks"][0]["buses"]["drums"]["rms_db"],
            places=2,
        )
        with open(w1, "rb") as f1, open(w2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_send_inside_send_via_insert_bus_or_tempo_map_or_outer_bus_raises_in_check(self):
        """Send bus nested inside a send bus (directly, through an insert bus, in tempo_map, or in outer bus) fails in check naming both."""
        from monochord.check import check_script

        cases = [
            (
                "at_start_via_insert",
                "with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "    with bus('drums', fx=fx('compressor')):\n"
                "        with bus('echo', fx=fx('echo'), send=0.2):\n"
                "            play(60)\n",
            ),
            (
                "in_tempo_map",
                "sleep(1)\n"
                "with tempo_map([(0, 120), (4, 180)]):\n"
                "    with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "        with bus('echo', fx=fx('echo'), send=0.2):\n"
                "            play(60)\n",
            ),
            (
                "in_outer_bus",
                "with bus('master_sub', fx=fx('lpf', cutoff='2000hz')):\n"
                "    with bus('verb', fx=fx('reverb'), send=0.3):\n"
                "        with bus('echo', fx=fx('echo'), send=0.2):\n"
                "            play(60)\n",
            ),
        ]
        for label, body in cases:
            with self.subTest(case=label):
                script_path = os.path.join(self.tmp_dir, f"bad_send_{label}.py")
                indented = "\n".join("    " + line for line in body.splitlines())
                with open(script_path, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('x.wav', play_after=False):\n"
                        f"{indented}\n"
                    )
                report = check_script(script_path)
                self.assertFalse(report["ok"], report)
                msg = report["errors"][0]["message"]
                self.assertIn("'echo'", msg)
                self.assertIn("'verb'", msg)
                self.assertIn("'verb' would get nothing", msg)

    def test_priority_5_four_repros_at_start_tempo_map_and_outer_bus(self):
        """Priority 5: All 4 repro rows (shared reverb, body fx, insert bus lpf, shared compressor) agree across check --audio, render, and render --stems at start, in tempo_map, and inside bus(fx=...)."""
        import numpy as np
        from monochord.check import check_script

        def _read_wav_float(path: str) -> np.ndarray:
            with wave.open(path, "rb") as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
                return raw.reshape(-1, wf.getnchannels())

        def _rms_db(arr: np.ndarray) -> float:
            r = float(np.sqrt(np.mean(arr * arr)))
            return 20.0 * np.log10(max(r, 1e-12))

        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.1)\nwith tempo_map([(0, 180), (1, 240)], curve='linear'):\n    sleep(0.1)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('lpf', cutoff='3500hz')):\n",
                "    ",
            ),
        ]

        repros = [
            (
                "row1_reverb",
                "with fx('reverb', mix=0.5, room=0.4):\n"
                "    @in_thread(name='clap')\n"
                "    def _c():\n"
                "        sample('clap', amp=0.35)\n"
                "        sleep(0.25)\n"
                "    @in_thread(name='pad')\n"
                "    def _p():\n"
                "        use_synth('saw')\n"
                "        play('C4', sustain=0.15, release=0.15, amp=0.25)\n"
                "        sleep(0.25)\n",
                ("clap", "pad"),
                True,
                None,
            ),
            (
                "row2_body",
                "@in_thread(name='sho')\n"
                "def _s():\n"
                "    with fx('body', mix=0.7):\n"
                "        use_synth('saw')\n"
                "        play('A4', sustain=0.15, release=0.15, amp=0.22)\n"
                "        sleep(0.25)\n"
                "with fx('body', mix=0.7):\n"
                "    @in_thread(name='hichiriki')\n"
                "    def _h():\n"
                "        use_synth('pulse')\n"
                "        play('E4', sustain=0.15, release=0.15, amp=0.22)\n"
                "        sleep(0.25)\n",
                ("sho", "hichiriki"),
                True,
                None,
            ),
            (
                "row3_bassbus",
                "with bus('bassbus', fx=fx('lpf', cutoff=50)):\n"
                "    pass\n"
                "@in_thread(name='bass', bus='bassbus')\n"
                "def _b():\n"
                "    use_synth('saw')\n"
                "    play('C2', sustain=0.2, release=0.15, amp=0.4)\n"
                "    sleep(0.25)\n",
                ("bass",),
                True,
                None,
            ),
            (
                "row4_comp",
                "with fx('compressor', threshold_db=-24, ratio=6, makeup_db=6):\n"
                "    @in_thread(name='lead')\n"
                "    def _l():\n"
                "        use_synth('saw')\n"
                "        play('C4', sustain=0.15, release=0.15, amp=0.22)\n"
                "        sleep(0.25)\n"
                "    @in_thread(name='bass')\n"
                "    def _b():\n"
                "        use_synth('saw')\n"
                "        play('C2', sustain=0.15, release=0.15, amp=0.22)\n"
                "        sleep(0.25)\n",
                ("lead", "bass"),
                False,
                "compressor",
            ),
        ]

        for ctx_label, prefix, indent in contexts:
            for r_label, body, thread_names, linear_sum, expected_nl in repros:
                case_id = f"{r_label}_{ctx_label}"
                with self.subTest(case=case_id):
                    indented_body = "\n".join(indent + l for l in body.splitlines())
                    full_body = "\n".join("    " + l for l in (prefix + indented_body).splitlines())
                    sp = os.path.join(self.tmp_dir, f"p5_{case_id}.py")
                    with open(sp, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "from monochord import bus\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full_body}\n"
                        )
                    chk = check_script(sp, analyze_audio=True)
                    self.assertTrue(chk["ok"], chk)

                    w_no = os.path.join(self.tmp_dir, f"p5_{case_id}_no.wav")
                    w_st = os.path.join(self.tmp_dir, f"p5_{case_id}_st.wav")
                    st_dir = os.path.join(self.tmp_dir, f"p5_{case_id}_stems")

                    r_no = render_script(sp, output=w_no, stems_dir=None, lufs=False)
                    r_st = render_script(sp, output=w_st, stems_dir=st_dir, lufs=False)
                    self.assertTrue(r_no["ok"], r_no)
                    self.assertTrue(r_st["ok"], r_st)

                    with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
                        self.assertEqual(f1.read(), f2.read(), f"Master WAV differed in {case_id}")

                    tr_chk = chk["tracks"][0]
                    tr_no = r_no["tracks"][0]
                    tr_st = r_st["tracks"][0]

                    t_chk = {d["thread"]: d for d in tr_chk["threads"]}
                    t_no = {d["thread"]: d for d in tr_no["threads"]}
                    t_st = {d["thread"]: d for d in tr_st["threads"]}
                    s_chk = {d["source"]: d for d in tr_chk["stems"]}
                    s_st = {d["source"]: d for d in tr_st["stems"]}

                    for tname in thread_names:
                        for key in ("peak_db", "rms_db", "centroid_hz"):
                            tol = 0.5 if key == "centroid_hz" else 0.15
                            self.assertEqual(
                                t_chk[tname][key],
                                t_no[tname][key],
                                msg=f"{case_id} {tname} {key}: check vs render",
                            )
                            self.assertEqual(
                                t_no[tname][key],
                                t_st[tname][key],
                                msg=f"{case_id} {tname} {key}: render vs render --stems (threads)",
                            )
                            self.assertAlmostEqual(
                                t_st[tname][key],
                                s_st[tname][key],
                                delta=tol,
                                msg=f"{case_id} {tname} {key}: threads vs stems",
                            )
                            self.assertAlmostEqual(
                                s_chk[tname][key],
                                s_st[tname][key],
                                delta=tol,
                                msg=f"{case_id} {tname} {key}: check stems vs render stems",
                            )
                        if expected_nl:
                            self.assertIn(expected_nl, s_st[tname].get("shared_nonlinear_fx", []))
                            self.assertIn(expected_nl, t_no[tname].get("shared_nonlinear_fx", []))
                            self.assertIn("passes through shared nonlinear", s_st[tname].get("note", ""))

                    if r_label == "row3_bassbus":
                        # Single thread through insert bus: bass stem matches master and has no separate stem_bassbus.wav by default
                        self.assertAlmostEqual(s_st["bass"]["rms_db"], tr_st["rms_db"], places=1)
                        self.assertAlmostEqual(s_st["bass"]["peak_db"], tr_st["peak_db"], places=1)
                        self.assertLess(s_st["bass"]["centroid_hz"], 800.0)
                        self.assertFalse(os.path.exists(os.path.join(st_dir, "stem_bassbus.wav")))

                        # With bus_stems=True (--bus-stems), stem_bassbus.wav is written post-FX and matches bass.wav
                        w_bs = os.path.join(self.tmp_dir, f"p5_{case_id}_bs.wav")
                        bs_dir = os.path.join(self.tmp_dir, f"p5_{case_id}_bus_stems")
                        r_bs = render_script(sp, output=w_bs, stems_dir=bs_dir, bus_stems=True, lufs=False)
                        self.assertTrue(r_bs["ok"], r_bs)
                        stem_bassbus_wav = os.path.join(bs_dir, "stem_bassbus.wav")
                        bass_wav = os.path.join(bs_dir, "bass.wav")
                        self.assertTrue(os.path.exists(stem_bassbus_wav))
                        self.assertTrue(os.path.exists(bass_wav))
                        s_bs = {d["source"]: d for d in r_bs["tracks"][0]["stems"]}
                        self.assertIn("stem_bassbus", s_bs)
                        self.assertLess(s_bs["stem_bassbus"]["centroid_hz"], 800.0)
                        if ctx_label == "in_outer_bus":
                            stem_outer_wav = os.path.join(bs_dir, "stem_outer.wav")
                            self.assertTrue(os.path.exists(stem_outer_wav))
                            self.assertAlmostEqual(
                                s_bs["stem_bassbus"]["rms_db"],
                                r_bs["tracks"][0]["buses"]["bassbus"]["rms_db"],
                                delta=0.2,
                            )
                            with open(stem_outer_wav, "rb") as fb1, open(bass_wav, "rb") as fb2:
                                self.assertEqual(fb1.read(), fb2.read())
                        else:
                            self.assertAlmostEqual(s_bs["stem_bassbus"]["rms_db"], s_bs["bass"]["rms_db"], delta=0.2)
                            self.assertAlmostEqual(s_bs["stem_bassbus"]["peak_db"], s_bs["bass"]["peak_db"], delta=0.2)
                            with open(stem_bassbus_wav, "rb") as fb1, open(bass_wav, "rb") as fb2:
                                self.assertEqual(fb1.read(), fb2.read())

                    if linear_sum:
                        master_arr = _read_wav_float(w_st)
                        sum_arr = np.zeros_like(master_arr)
                        for tname in thread_names:
                            stem_wav = os.path.join(st_dir, f"{tname}.wav")
                            self.assertTrue(os.path.exists(stem_wav))
                            sum_arr += _read_wav_float(stem_wav)
                        self.assertAlmostEqual(_rms_db(sum_arr), _rms_db(master_arr), delta=0.1)

    def test_priority_5_stems_plus_send_bus_sum_to_master_within_0_1_db(self):
        """Priority 5 Item 2: Thread stems (post-insert-bus-FX) + send-bus stems sum to the master within 0.1 dB at start, in tempo_map, and inside bus(fx=...)."""
        import numpy as np
        from monochord.check import check_script

        def _read_wav_float(path: str) -> np.ndarray:
            with wave.open(path, "rb") as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32767.0
                return raw.reshape(-1, wf.getnchannels())

        def _rms_db(arr: np.ndarray) -> float:
            r = float(np.sqrt(np.mean(arr * arr)))
            return 20.0 * np.log10(max(r, 1e-12))

        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.1)\nwith tempo_map([(0, 180), (1, 240)], curve='linear'):\n    sleep(0.1)\n",
                "    ",
            ),
            (
                "in_outer_bus",
                "with bus('outer', fx=fx('hpf', cutoff='40hz')):\n",
                "    ",
            ),
        ]

        body = (
            "with bus('hall', fx=fx('reverb', room=0.4, mix=1.0), send=0.25):\n"
            "    with bus('bassbus', fx=fx('lpf', cutoff='180hz'), amp=0.8):\n"
            "        @in_thread(name='bass')\n"
            "        def _b():\n"
            "            use_synth('saw')\n"
            "            play('C2', sustain=0.15, release=0.15, amp=0.25, send=0.0)\n"
            "            sleep(0.25)\n"
            "    with bus('music', fx=fx('eq', high_shelf=2.0)):\n"
            "        @in_thread(name='keys')\n"
            "        def _k():\n"
            "            use_synth('tri')\n"
            "            play('E4', sustain=0.15, release=0.15, amp=0.2)\n"
            "            sleep(0.25)\n"
            "        @in_thread(name='lead')\n"
            "        def _l():\n"
            "            use_synth('sine')\n"
            "            play('G4', sustain=0.15, release=0.15, amp=0.2)\n"
            "            sleep(0.25)\n"
        )

        for ctx_label, prefix, indent in contexts:
            with self.subTest(case=ctx_label):
                indented = "\n".join(indent + l for l in body.splitlines())
                full_body = "\n".join("    " + l for l in (prefix + indented).splitlines())
                sp = os.path.join(self.tmp_dir, f"p5_sum_{ctx_label}.py")
                with open(sp, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "from monochord import bus\n"
                        "with run_track('out.wav', play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        f"{full_body}\n"
                    )
                chk = check_script(sp, analyze_audio=True)
                self.assertTrue(chk["ok"], chk)

                w_no = os.path.join(self.tmp_dir, f"p5_sum_{ctx_label}_no.wav")
                w_st = os.path.join(self.tmp_dir, f"p5_sum_{ctx_label}_st.wav")
                st_dir = os.path.join(self.tmp_dir, f"p5_sum_{ctx_label}_stems")
                r_no = render_script(sp, output=w_no, stems_dir=None, lufs=False)
                r_st = render_script(sp, output=w_st, stems_dir=st_dir, lufs=False)
                self.assertTrue(r_no["ok"], r_no)
                self.assertTrue(r_st["ok"], r_st)

                with open(w_no, "rb") as f1, open(w_st, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

                master_arr = _read_wav_float(w_st)
                sum_arr = np.zeros_like(master_arr)
                for s_name in ("bass", "keys", "lead", "stem_hall"):
                    s_path = os.path.join(st_dir, f"{s_name}.wav")
                    self.assertTrue(os.path.exists(s_path), f"Missing {s_name}.wav in {ctx_label}")
                    sum_arr += _read_wav_float(s_path)

                self.assertAlmostEqual(_rms_db(sum_arr), _rms_db(master_arr), delta=0.1)
                self.assertLess(float(np.max(np.abs(sum_arr - master_arr))), 0.002)

    def test_nested_insert_bus_telemetry_and_max_amp_arg(self):
        """Quickfix 6: Each insert bus is metered at its own output before parent bus processing, and max_amp_arg is not scaled by bus amp."""
        from monochord.check import check_script

        nested_path = os.path.join(self.tmp_dir, "qf6_nested.py")
        standalone_path = os.path.join(self.tmp_dir, "qf6_standalone.py")
        single_bus_path = os.path.join(self.tmp_dir, "qf6_single_bus.py")

        with open(nested_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/repro_nested_bus.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with section('main_sec', beats=2.0):\n"
                "        with bus('outer_bus', amp=0.1, fx=fx('lpf', cutoff='250hz', slope=24)):\n"
                "            with bus(\n"
                "                'inner_bus',\n"
                "                amp=1.0,\n"
                "                fx=fx('compressor', threshold_db=-24.0, ratio=8.0, attack=0.002, release=0.05),\n"
                "            ):\n"
                "                @in_thread(name='bright_lead')\n"
                "                def _lead():\n"
                "                    play('A5', synth='saw', sustain=1.5, release=0.3, amp=0.6, pan=-0.4)\n"
                "                    sleep(2.0)\n"
                "        sleep(2.0)\n"
            )
        with open(standalone_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/repro_standalone.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with section('main_sec', beats=2.0):\n"
                "        with bus(\n"
                "            'inner_bus',\n"
                "            amp=1.0,\n"
                "            fx=fx('compressor', threshold_db=-24.0, ratio=8.0, attack=0.002, release=0.05),\n"
                "        ):\n"
                "            @in_thread(name='bright_lead')\n"
                "            def _lead():\n"
                "                play('A5', synth='saw', sustain=1.5, release=0.3, amp=0.6, pan=-0.4)\n"
                "                sleep(2.0)\n"
                "        sleep(2.0)\n"
            )
        with open(single_bus_path, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('render/repro_single.wav', play_after=False):\n"
                "    use_bpm(240)\n"
                "    with bus('trim_bus', amp=0.25):\n"
                "        @in_thread(name='note_th')\n"
                "        def _n():\n"
                "            play('A4', synth='sine', sustain=0.5, release=0.1, amp=0.6)\n"
                "        @in_thread(name='smp_th')\n"
                "        def _s():\n"
                "            sample('kick', amp=0.5, normalize=True)\n"
                "    with bus('muted_bus', amp=0.0):\n"
                "        @in_thread(name='muted_th')\n"
                "        def _m():\n"
                "            play('C4', synth='sine', sustain=0.5, release=0.1, amp=0.7)\n"
                "    sleep(1.0)\n"
            )

        chk_dry = check_script(nested_path, analyze_audio=False)
        chk_aud = check_script(nested_path, analyze_audio=True)
        chk_ref = check_script(standalone_path, analyze_audio=True)

        w_no = os.path.join(self.tmp_dir, "qf6_no.wav")
        w_bst = os.path.join(self.tmp_dir, "qf6_bst.wav")
        bst_dir = os.path.join(self.tmp_dir, "qf6_bst_dir")
        r_no = render_script(nested_path, output=w_no, no_backup=True, no_midi=True)
        r_bst = render_script(
            nested_path, output=w_bst, stems_dir=bst_dir, bus_stems=True, format="float32", no_backup=True, no_midi=True
        )

        self.assertTrue(chk_dry["ok"], chk_dry)
        self.assertTrue(chk_aud["ok"], chk_aud)
        self.assertTrue(chk_ref["ok"], chk_ref)
        self.assertTrue(r_no["ok"], r_no)
        self.assertTrue(r_bst["ok"], r_bst)

        ref_inner = chk_ref["tracks"][0]["buses"]["inner_bus"]
        for label, rep in (("check_audio", chk_aud), ("render", r_no), ("render_bus_stems", r_bst)):
            tr = rep["tracks"][0]
            b_in = tr["buses"]["inner_bus"]
            b_out = tr["buses"]["outer_bus"]
            th = {t["thread"]: t for t in tr["threads"]}["bright_lead"]

            # inner_bus reports its own ~14.5 dB GR AND its own un-attenuated, un-LPF'd output (~-19 dBFS)
            self.assertGreater(b_in["gain_reduction_db"]["max"], 12.0, label)
            self.assertEqual(b_out["gain_reduction_db"], {"max": 0.0, "mean": 0.0}, label)
            self.assertGreater(b_in["peak_db"], -25.0, label)
            self.assertAlmostEqual(b_in["peak_db"], ref_inner["peak_db"], delta=0.1, msg=label)
            self.assertAlmostEqual(b_in["rms_db"], ref_inner["rms_db"], delta=0.1, msg=label)
            self.assertAlmostEqual(b_in["lufs"], ref_inner["lufs"], delta=0.1, msg=label)
            self.assertAlmostEqual(
                b_in["spectrum_db"]["brilliance_4k_10k"],
                ref_inner["spectrum_db"]["brilliance_4k_10k"],
                delta=0.2,
                msg=label,
            )
            self.assertGreater(
                b_in["spectrum_db"]["brilliance_4k_10k"] - b_out["spectrum_db"]["brilliance_4k_10k"],
                30.0,
                label,
            )

            # outer_bus reports the -20 dB + 250 Hz LPF'd output, matching master and bright_lead's post-insert level
            self.assertLess(b_out["peak_db"], -60.0, label)
            self.assertEqual(b_out["peak_db"], th["peak_db"], label)
            self.assertEqual(b_out["rms_db"], th["rms_db"], label)
            # At -72.6 dBFS peak / -94.1 dBFS RMS, 16-bit PCM TPDF dither floor (-93 dBFS) adds ~1.8 dB to master WAV RMS; float32 matches to 0.0 dB
            if label == "render_bus_stems":
                self.assertAlmostEqual(b_out["peak_db"], tr["peak_db"], delta=0.05, msg=label)
                self.assertAlmostEqual(b_out["rms_db"], tr["rms_db"], delta=0.05, msg=label)
            else:
                self.assertAlmostEqual(b_out["peak_db"], tr["peak_db"], delta=0.6, msg=label)
                self.assertAlmostEqual(b_out["rms_db"], tr["rms_db"], delta=2.0, msg=label)
            self.assertEqual(th["max_amp_arg"], 0.6, label)

        self.assertEqual(chk_dry["tracks"][0]["threads"][0]["max_amp_arg"], 0.6)

        # --bus-stems WAVs match buses['inner_bus'] and buses['outer_bus']
        stems_map = {s["source"]: s for s in r_bst["tracks"][0]["stems"]}
        self.assertAlmostEqual(
            stems_map["stem_inner_bus"]["peak_db"],
            r_bst["tracks"][0]["buses"]["inner_bus"]["peak_db"],
            delta=0.15,
        )
        self.assertAlmostEqual(
            stems_map["stem_inner_bus"]["rms_db"],
            r_bst["tracks"][0]["buses"]["inner_bus"]["rms_db"],
            delta=0.15,
        )
        self.assertAlmostEqual(
            stems_map["stem_outer_bus"]["peak_db"],
            r_bst["tracks"][0]["buses"]["outer_bus"]["peak_db"],
            delta=0.05,
        )
        self.assertAlmostEqual(
            stems_map["stem_outer_bus"]["rms_db"],
            r_bst["tracks"][0]["buses"]["outer_bus"]["rms_db"],
            delta=0.05,
        )
        self.assertAlmostEqual(
            stems_map["bright_lead"]["peak_db"],
            r_bst["tracks"][0]["peak_db"],
            delta=0.05,
        )

        # Single-bus and muted-bus max_amp_arg invariance across check, check --audio, and render
        s_dry = check_script(single_bus_path, analyze_audio=False)
        s_aud = check_script(single_bus_path, analyze_audio=True)
        s_ren = render_script(
            single_bus_path,
            output=os.path.join(self.tmp_dir, "qf6_single.wav"),
            lufs=False,
            no_backup=True,
            no_midi=True,
        )
        for s_label, s_rep in (("dry", s_dry), ("aud", s_aud), ("ren", s_ren)):
            self.assertTrue(s_rep["ok"], (s_label, s_rep))
            th_map = {t["thread"]: t["max_amp_arg"] for t in s_rep["tracks"][0]["threads"]}
            self.assertEqual(th_map["note_th"], 0.6, s_label)
            self.assertEqual(th_map["smp_th"], 0.5, s_label)
            self.assertEqual(th_map["muted_th"], 0.7, s_label)

        # Windowed (--section and --from-beat/--to-beat) and --mono parity on nested buses
        chk_sec = check_script(nested_path, analyze_audio=True, section="main_sec")
        chk_win = check_script(nested_path, analyze_audio=True, from_beat=0.0, to_beat=2.0)
        r_sec = render_script(
            nested_path,
            output=os.path.join(self.tmp_dir, "qf6_sec.wav"),
            section="main_sec",
            no_backup=True,
            no_midi=True,
        )
        self.assertEqual(chk_sec["tracks"][0]["buses"], chk_win["tracks"][0]["buses"])
        self.assertEqual(chk_sec["tracks"][0]["buses"], r_sec["tracks"][0]["buses"])
        self.assertGreater(chk_sec["tracks"][0]["buses"]["inner_bus"]["peak_db"], -25.0)
        self.assertLess(chk_sec["tracks"][0]["buses"]["outer_bus"]["peak_db"], -60.0)

        r_mono = render_script(
            nested_path,
            output=os.path.join(self.tmp_dir, "qf6_mono.wav"),
            stems_dir=os.path.join(self.tmp_dir, "qf6_mono_stems"),
            bus_stems=True,
            mono=True,
            no_backup=True,
            no_midi=True,
        )
        self.assertTrue(r_mono["ok"], r_mono)
        self.assertGreater(r_mono["tracks"][0]["buses"]["inner_bus"]["peak_db"], -25.0)
        self.assertLess(r_mono["tracks"][0]["buses"]["outer_bus"]["peak_db"], -60.0)

    def test_three_level_nested_insert_buses_and_dynamic_amp_env_three_places(self):
        """Quickfix 6: 3-level nested insert buses (a -> b -> c) and dynamic bus amp=[(beat, val)] at start, in mid-piece tempo_map, and inside bus(fx=...)."""
        from monochord.check import check_script

        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(1.0)\nwith tempo_map([(0, 180), (2, 240)], curve='linear'):\n    sleep(0.5)\n",
                "    ",
            ),
            (
                "in_enclosing_bus_fx",
                "with bus('master_sub', fx=fx('hpf', cutoff='30hz')):\n",
                "    ",
            ),
        ]
        body = (
            "with bus('verb', fx=fx('reverb', room=0.4, mix=1.0), send=0.25):\n"
            "    with bus('bus_a', amp=[(0, 0.25), (2, 0.25)], fx=fx('lpf', cutoff='350hz', slope=24)):\n"
            "        with bus('bus_b', amp=0.5, fx=fx('lpf', cutoff='2000hz', slope=24)):\n"
            "            with bus('bus_c', amp=1.0, fx=fx('compressor', threshold_db=-20.0, ratio=4.0, attack=0.002, release=0.05)):\n"
            "                @in_thread(name='lead3')\n"
            "                def _l3():\n"
            "                    play('A4', synth='saw', sustain=1.2, release=0.2, amp=0.5)\n"
            "                    sleep(1.5)\n"
        )
        for ctx_label, prefix, indent in contexts:
            with self.subTest(context=ctx_label):
                ind = "\n".join(indent + l for l in body.splitlines())
                full = "\n".join("    " + l for l in (prefix + ind).splitlines())
                sp = os.path.join(self.tmp_dir, f"qf6_3lvl_{ctx_label}.py")
                with open(sp, "w") as f:
                    f.write(
                        "from monochord import *\n"
                        "with run_track('out.wav', play_after=False, tail='cut'):\n"
                        "    use_bpm(240)\n"
                        f"{full}\n"
                        "    sleep(2.0)\n"
                    )
                chk = check_script(sp, analyze_audio=True)
                w_bst = os.path.join(self.tmp_dir, f"qf6_3lvl_{ctx_label}.wav")
                bst_dir = os.path.join(self.tmp_dir, f"qf6_3lvl_{ctx_label}_stems")
                r_bst = render_script(
                    sp, output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False, no_backup=True, no_midi=True
                )
                self.assertTrue(chk["ok"], chk)
                self.assertTrue(r_bst["ok"], r_bst)

                buses_c = chk["tracks"][0]["buses"]
                buses_r = r_bst["tracks"][0]["buses"]
                for b_name in ("bus_a", "bus_b", "bus_c", "verb"):
                    for k in ("peak_db", "rms_db", "gain_reduction_db"):
                        self.assertEqual(buses_c[b_name][k], buses_r[b_name][k], f"{ctx_label}:{b_name}:{k}")

                # Strict monotonic attenuation from c -> b (-6 dB + 2kHz LPF) -> a (-12 dB + 350Hz LPF)
                self.assertGreater(buses_c["bus_c"]["gain_reduction_db"]["max"], 4.0)
                self.assertEqual(buses_c["bus_b"]["gain_reduction_db"]["max"], 0.0)
                self.assertEqual(buses_c["bus_a"]["gain_reduction_db"]["max"], 0.0)
                self.assertGreater(buses_c["bus_c"]["rms_db"] - buses_c["bus_b"]["rms_db"], 5.5)
                self.assertGreater(buses_c["bus_b"]["rms_db"] - buses_c["bus_a"]["rms_db"], 14.0)
                self.assertGreater(buses_c["verb"]["rms_db"], -80.0)

                th_map = {t["thread"]: t for t in chk["tracks"][0]["threads"]}
                self.assertEqual(th_map["lead3"]["max_amp_arg"], 0.5)

                stems_map = {s["source"]: s for s in r_bst["tracks"][0]["stems"]}
                for b_name in ("bus_a", "bus_b", "bus_c", "verb"):
                    self.assertAlmostEqual(
                        stems_map[f"stem_{b_name}"]["rms_db"],
                        buses_r[b_name]["rms_db"],
                        delta=0.15,
                    )

    def test_qf6_parallel_send_leak_from_muted_or_scaled_outer_insert_bus(self):
        """Quickfix 6 review 1: Outer insert bus amp=0.0 (or !=1.0 / envelope) scales parallel send taps and never leaks to master."""
        from monochord.check import check_script

        # 1. Muted outer bus (scalar amp=0.0 and envelope amp=[(0, 0.0), (1, 0.0)]) with parallel send buses
        for mode, outer_amp_expr in (("scalar_zero", "amp=0.0"), ("env_zero", "amp=[(0, 0.0), (1, 0.0)]")):
            for with_fx in (False, True):
                label = f"{mode}_fx_{with_fx}"
                with self.subTest(case=label):
                    outer_fx = ", fx=fx('lpf', cutoff='400hz')" if with_fx else ""
                    inner_fx = ", fx=fx('level', amp=1.0)" if with_fx else ""
                    sp = os.path.join(self.tmp_dir, f"qf6_r1_{label}.py")
                    with open(sp, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            "    with bus('verb', fx=fx('reverb', room=0.4, mix=1.0), send=0.0):\n"
                            "        pass\n"
                            "    with bus('verb2', fx=fx('echo', phase=0.25, decay=0.5, mix=1.0), send=0.0):\n"
                            "        pass\n"
                            f"    with bus('outer', {outer_amp_expr}{outer_fx}):\n"
                            f"        with bus('inner', amp=1.0{inner_fx}):\n"
                            "            play('A4', synth='saw', sustain=0.4, release=0.1, amp=0.6, bus='verb', send=0.8)\n"
                            "            play('E5', synth='saw', sustain=0.4, release=0.1, amp=0.5, bus='verb2', send=0.7)\n"
                            "            sleep(0.8)\n"
                        )
                    chk = check_script(sp, analyze_audio=True)
                    w_no = os.path.join(self.tmp_dir, f"qf6_r1_{label}_no.wav")
                    w_bst = os.path.join(self.tmp_dir, f"qf6_r1_{label}_bst.wav")
                    bst_dir = os.path.join(self.tmp_dir, f"qf6_r1_{label}_stems")
                    r_no = render_script(sp, output=w_no, lufs=False, no_backup=True, no_midi=True)
                    r_bst = render_script(
                        sp, output=w_bst, stems_dir=bst_dir, bus_stems=True, lufs=False, no_backup=True, no_midi=True
                    )
                    self.assertTrue(chk["ok"], chk)
                    self.assertTrue(r_no["ok"], r_no)
                    self.assertTrue(r_bst["ok"], r_bst)

                    for rep_lbl, rep in (("chk", chk), ("r_no", r_no), ("r_bst", r_bst)):
                        tr = rep["tracks"][0]
                        self.assertEqual(tr["peak_db"], -120.0, f"{label}:{rep_lbl}")
                        self.assertEqual(tr["pre_limiter_peak"], 0.0, f"{label}:{rep_lbl}")
                        self.assertEqual(tr["buses"]["outer"]["peak_db"], -120.0, f"{label}:{rep_lbl}")
                        self.assertEqual(tr["buses"]["verb"]["peak_db"], -120.0, f"{label}:{rep_lbl}")
                        self.assertEqual(tr["buses"]["verb2"]["peak_db"], -120.0, f"{label}:{rep_lbl}")
                        self.assertGreater(tr["buses"]["inner"]["peak_db"], -25.0, f"{label}:{rep_lbl}")

                    with open(w_no, "rb") as f1, open(w_bst, "rb") as f2:
                        self.assertEqual(f1.read(), f2.read())

        # 2. Attenuated outer bus (amp=0.25 and amp=[(0, 0.25), (2, 0.25)]) attenuates parallel send by -12.04 dB in all 3 contexts
        contexts = [
            ("at_start", "", ""),
            (
                "in_tempo_map",
                "sleep(0.5)\nwith tempo_map([(0, 180), (2, 240)], curve='linear'):\n    sleep(0.25)\n",
                "    ",
            ),
            (
                "in_enclosing_bus_fx",
                "with bus('master_sub', fx=fx('hpf', cutoff='30hz')):\n",
                "    ",
            ),
        ]
        for ctx_label, prefix, indent in contexts:
            with self.subTest(scale_ctx=ctx_label):
                def _make_script(name_tag: str, outer_amp: str) -> str:
                    body = (
                        "with bus('verb', fx=fx('reverb', room=0.4, mix=1.0), send=0.0):\n"
                        "    pass\n"
                        f"with bus('outer', {outer_amp}):\n"
                        "    with bus('inner', amp=1.0):\n"
                        "        play('A4', synth='saw', sustain=0.4, release=0.1, amp=0.6, bus='verb', send=0.8)\n"
                        "        sleep(0.8)\n"
                    )
                    ind = "\n".join(indent + l for l in body.splitlines())
                    full = "\n".join("    " + l for l in (prefix + ind).splitlines())
                    p = os.path.join(self.tmp_dir, f"qf6_r1_sc_{ctx_label}_{name_tag}.py")
                    with open(p, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"{full}\n"
                        )
                    return p

                c_ref = check_script(_make_script("ref", "amp=1.0"), analyze_audio=True)
                c_sc = check_script(_make_script("sc", "amp=0.25"), analyze_audio=True)
                c_env = check_script(_make_script("env", "amp=[(0, 0.25), (2, 0.25)]"), analyze_audio=True)
                self.assertAlmostEqual(
                    c_ref["tracks"][0]["buses"]["verb"]["rms_db"] - c_sc["tracks"][0]["buses"]["verb"]["rms_db"],
                    12.04,
                    delta=0.25,
                )
                self.assertAlmostEqual(
                    c_sc["tracks"][0]["buses"]["verb"]["rms_db"],
                    c_env["tracks"][0]["buses"]["verb"]["rms_db"],
                    delta=0.15,
                )

        # 3. Send bus nested inside inner insert bus, all wrapped in muted outer(amp=0.0)
        sp_sub_wet = os.path.join(self.tmp_dir, "qf6_r1_subsend_wet.py")
        sp_sub_dry = os.path.join(self.tmp_dir, "qf6_r1_subsend_dry.py")
        for sp_s, s_lvl in ((sp_sub_wet, "1.0"), (sp_sub_dry, "0.0")):
            with open(sp_s, "w") as f:
                f.write(
                    "from monochord import *\n"
                    "with run_track('out.wav', play_after=False, tail='cut'):\n"
                    "    use_bpm(240)\n"
                    "    with bus('outer', amp=0.0):\n"
                    "        with bus('grp', amp=0.5):\n"
                    f"            with bus('verb', fx=fx('level', amp=1.0), send={s_lvl}):\n"
                    "                play('A4', synth='saw', sustain=0.4, release=0.1, amp=0.6)\n"
                    "                sleep(0.8)\n"
                )
        chk_sub_wet = check_script(sp_sub_wet, analyze_audio=True)
        chk_sub_dry = check_script(sp_sub_dry, analyze_audio=True)
        self.assertTrue(chk_sub_wet["ok"], chk_sub_wet)
        self.assertTrue(chk_sub_dry["ok"], chk_sub_dry)
        self.assertEqual(chk_sub_wet["tracks"][0]["peak_db"], -120.0)
        self.assertEqual(chk_sub_wet["tracks"][0]["buses"]["outer"]["peak_db"], -120.0)
        self.assertEqual(chk_sub_wet["tracks"][0]["buses"]["verb"]["peak_db"], -120.0)
        # 1.0 dry + 1.0 nested send doubles grp (+6.02 dB) before outer(amp=0.0) mutes master
        self.assertAlmostEqual(
            chk_sub_wet["tracks"][0]["buses"]["grp"]["rms_db"]
            - chk_sub_dry["tracks"][0]["buses"]["grp"]["rms_db"],
            6.02,
            delta=0.25,
        )

    def test_qf6_muted_outer_bus_excludes_inner_gr_and_distortion_from_master_and_sections(self):
        """Quickfix 6 review 2: Muted outer insert bus keeps inner compressor GR and distortion on inner bus only, not master or sections."""
        from monochord.check import check_script

        # 1. Single muted inner chain (tests _record_compressor_gr and _record_distortion_fx)
        sp_only = os.path.join(self.tmp_dir, "qf6_r2_only.py")
        with open(sp_only, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with section('sec_a', beats=1.0):\n"
                "        with bus('outer', amp=0.0):\n"
                "            with bus('inner', amp=1.0, fx=[\n"
                "                fx('compressor', threshold_db=-26.0, ratio=10.0, attack=0.001, release=0.04),\n"
                "                fx('distortion', distort=0.85),\n"
                "            ]):\n"
                "                @in_thread(name='t1')\n"
                "                def _t1():\n"
                "                    play('A4', synth='saw', sustain=0.6, release=0.1, amp=0.7)\n"
                "                @in_thread(name='t2')\n"
                "                def _t2():\n"
                "                    play('E5', synth='saw', sustain=0.6, release=0.1, amp=0.7)\n"
                "                sleep(1.0)\n"
            )
        chk_only = check_script(sp_only, analyze_audio=True)
        r_only = render_script(
            sp_only, output=os.path.join(self.tmp_dir, "qf6_r2_only.wav"), no_backup=True, no_midi=True
        )
        self.assertTrue(chk_only["ok"], chk_only)
        self.assertTrue(r_only["ok"], r_only)
        self.assertFalse(any("distortion" in w for w in chk_only["warnings"]), chk_only["warnings"])

        for lbl, rep in (("chk", chk_only), ("ren", r_only)):
            tr = rep["tracks"][0]
            self.assertGreater(tr["buses"]["inner"]["gain_reduction_db"]["max"], 12.0, lbl)
            self.assertGreater(tr["buses"]["inner"]["distortion_db"]["max"], -15.0, lbl)
            self.assertEqual(tr["buses"]["outer"]["gain_reduction_db"], {"max": 0.0, "mean": 0.0}, lbl)
            self.assertEqual(tr["buses"]["outer"]["distortion_db"], {"max": -120.0, "mean": -120.0}, lbl)
            self.assertEqual(tr["gain_reduction_db"], {"max": 0.0, "mean": 0.0}, lbl)
            self.assertEqual(tr["distortion_db"], {"max": -120.0, "mean": -120.0}, lbl)
            sec = tr["sections"][0]
            self.assertEqual(sec["gain_reduction_db"], {"max": 0.0, "mean": 0.0}, lbl)
            self.assertEqual(sec["distortion_db"], {"max": -120.0, "mean": -120.0}, lbl)

        # 2. Multi-compressor block (muted inner compressor + unmuted active compressor -> tests _record_block_compressor_gr)
        sp_multi = os.path.join(self.tmp_dir, "qf6_r2_multi.py")
        sp_ref = os.path.join(self.tmp_dir, "qf6_r2_ref.py")
        with open(sp_multi, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with section('sec_a', beats=1.0):\n"
                "        with bus('outer', amp=0.0):\n"
                "            with bus('inner', amp=1.0, fx=fx('compressor', threshold_db=-30.0, ratio=12.0, attack=0.001, release=0.04)):\n"
                "                @in_thread(name='muted_part')\n"
                "                def _m():\n"
                "                    play('A4', synth='saw', sustain=0.6, release=0.1, amp=0.8)\n"
                "        with bus('live', amp=1.0, fx=fx('compressor', threshold_db=-14.0, ratio=3.0, attack=0.005, release=0.05)):\n"
                "            @in_thread(name='live_part')\n"
                "            def _l():\n"
                "                play('C4', synth='sine', sustain=0.6, release=0.1, amp=0.5)\n"
                "        sleep(1.0)\n"
            )
        with open(sp_ref, "w") as f:
            f.write(
                "from monochord import *\n"
                "with run_track('out.wav', play_after=False, tail='cut'):\n"
                "    use_bpm(240)\n"
                "    with section('sec_a', beats=1.0):\n"
                "        with bus('live', amp=1.0, fx=fx('compressor', threshold_db=-14.0, ratio=3.0, attack=0.005, release=0.05)):\n"
                "            @in_thread(name='live_part')\n"
                "            def _l():\n"
                "                play('C4', synth='sine', sustain=0.6, release=0.1, amp=0.5)\n"
                "        sleep(1.0)\n"
            )
        chk_multi = check_script(sp_multi, analyze_audio=True)
        chk_ref = check_script(sp_ref, analyze_audio=True)
        self.assertTrue(chk_multi["ok"], chk_multi)
        self.assertGreater(chk_multi["tracks"][0]["buses"]["inner"]["gain_reduction_db"]["max"], 15.0)
        self.assertEqual(chk_multi["tracks"][0]["gain_reduction_db"], chk_ref["tracks"][0]["gain_reduction_db"])
        self.assertEqual(
            chk_multi["tracks"][0]["sections"][0]["gain_reduction_db"],
            chk_ref["tracks"][0]["sections"][0]["gain_reduction_db"],
        )

    def test_qf6_oneshot_sample_and_instrument_under_dynamics_and_muted_bus(self):
        """Quickfix 6 review 3: One-shot sample() and sample_instrument() under dynamics() + bus(amp=0.0) preserve _unscaled_amp_env and max_amp_arg."""
        import numpy as np
        from monochord.check import check_script

        inst_dir = os.path.join(self.tmp_dir, "dyn_inst")
        os.makedirs(inst_dir, exist_ok=True)
        sr = 44100
        t = np.arange(int(0.6 * sr), dtype=np.float64) / sr
        pcm = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
        c4_wav = os.path.join(inst_dir, "A4.wav")
        with wave.open(c4_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        for use_late_tempo_map in (False, True):
            with self.subTest(late_tempo_map=use_late_tempo_map):
                def _write_case(tag: str, muted_outer: bool) -> str:
                    outer_hdr = "with bus('outer', amp=0.0):\n        " if muted_outer else ""
                    extra_ind = "    " if muted_outer else ""
                    tm_open = (
                        "    with tempo_map([(0, 120), (4, 120)], curve='step'):\n        sleep(2.0)\n"
                        if use_late_tempo_map
                        else "    sleep(2.0)\n"
                    )
                    bpm_line = "    use_bpm(240)\n" if use_late_tempo_map else "    use_bpm(120)\n"
                    p = os.path.join(self.tmp_dir, f"qf6_r3_{tag}_{use_late_tempo_map}.py")
                    with open(p, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            f"{bpm_line}"
                            f"    {outer_hdr}with bus('inner', amp=1.0):\n"
                            f"        {extra_ind}@in_thread(name='smp_t')\n"
                            f"        {extra_ind}def _st():\n"
                            f"        {extra_ind}    with dynamics([(0, 0.2), (1.0, 1.0)], curve='linear'):\n"
                            f"        {extra_ind}        sample({c4_wav!r}, amp=0.8)\n"
                            f"        {extra_ind}@in_thread(name='inst_t')\n"
                            f"        {extra_ind}def _it():\n"
                            f"        {extra_ind}    with dynamics([(0, 0.2), (1.0, 1.0)], curve='linear'):\n"
                            f"        {extra_ind}        sample_instrument({inst_dir!r}, 'A4', amp=0.8)\n"
                            f"{tm_open}"
                        )
                    return p

                p_muted = _write_case("muted", True)
                p_ref = _write_case("ref", False)
                chk_dry_m = check_script(p_muted, analyze_audio=False)
                chk_aud_m = check_script(p_muted, analyze_audio=True)
                chk_aud_r = check_script(p_ref, analyze_audio=True)
                self.assertTrue(chk_dry_m["ok"], chk_dry_m)
                self.assertTrue(chk_aud_m["ok"], chk_aud_m)
                self.assertTrue(chk_aud_r["ok"], chk_aud_r)

                th_ref = {d["thread"]: d["max_amp_arg"] for d in chk_aud_r["tracks"][0]["threads"]}
                th_dry = {d["thread"]: d["max_amp_arg"] for d in chk_dry_m["tracks"][0]["threads"]}
                th_aud = {d["thread"]: d["max_amp_arg"] for d in chk_aud_m["tracks"][0]["threads"]}
                self.assertGreater(th_ref["smp_t"], 0.5)
                self.assertGreater(th_ref["inst_t"], 0.5)
                self.assertEqual(th_dry["smp_t"], th_ref["smp_t"])
                self.assertEqual(th_dry["inst_t"], th_ref["inst_t"])
                self.assertEqual(th_aud["smp_t"], th_ref["smp_t"])
                self.assertEqual(th_aud["inst_t"], th_ref["inst_t"])

                # Audio on inner bus matches the unmuted reference (proving _unscaled_amp_env ramped instead of staying flat at 0.16!)
                self.assertEqual(
                    chk_aud_m["tracks"][0]["buses"]["inner"]["peak_db"],
                    chk_aud_r["tracks"][0]["buses"]["inner"]["peak_db"],
                )
                self.assertEqual(
                    chk_aud_m["tracks"][0]["buses"]["inner"]["rms_db"],
                    chk_aud_r["tracks"][0]["buses"]["inner"]["rms_db"],
                )
                self.assertEqual(chk_aud_m["tracks"][0]["peak_db"], -120.0)

    def test_qf6_release_sample_preserved_on_inner_bus_under_muted_outer_bus(self):
        """Quickfix 6 review 4: sample_instrument release samples render on buses['inner'] and stem_inner.wav under bus('outer', amp=0.0)."""
        import numpy as np
        from monochord.check import check_script

        sustain_dir = os.path.join(self.tmp_dir, "rel_inst_main")
        rel_dir = os.path.join(self.tmp_dir, "rel_inst_rel")
        os.makedirs(sustain_dir, exist_ok=True)
        os.makedirs(rel_dir, exist_ok=True)
        sr = 44100
        t_sus = np.arange(int(0.5 * sr), dtype=np.float64) / sr
        # Quiet 220 Hz sine sustain + bright 6000 Hz release burst so release sample dominates brilliance & tail
        pcm_sus = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_sus) * 32767.0).astype("<i2")
        t_rel = np.arange(int(0.15 * sr), dtype=np.float64) / sr
        pcm_rel = (0.9 * np.sin(2.0 * np.pi * 6000.0 * t_rel) * 32767.0).astype("<i2")
        with wave.open(os.path.join(sustain_dir, "A3.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_sus.tobytes())
        with wave.open(os.path.join(rel_dir, "A3.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_rel.tobytes())

        for use_late_tempo_map in (False, True):
            with self.subTest(late_tempo_map=use_late_tempo_map):
                def _write_rel_case(tag: str, muted_outer: bool) -> str:
                    outer_hdr = "with bus('outer', amp=0.0):\n        " if muted_outer else ""
                    extra_ind = "    " if muted_outer else ""
                    tm_tail = (
                        "    with tempo_map([(0, 180), (2, 180)], curve='step'):\n        sleep(1.5)\n"
                        if use_late_tempo_map
                        else "    sleep(1.5)\n"
                    )
                    p = os.path.join(self.tmp_dir, f"qf6_r4_{tag}_{use_late_tempo_map}.py")
                    with open(p, "w") as f:
                        f.write(
                            "from monochord import *\n"
                            "with run_track('out.wav', play_after=False, tail='cut'):\n"
                            "    use_bpm(240)\n"
                            f"    {outer_hdr}with bus('inner', amp=1.0):\n"
                            f"        {extra_ind}@in_thread(name='inst_rel')\n"
                            f"        {extra_ind}def _ir():\n"
                            f"        {extra_ind}    sample_instrument(\n"
                            f"        {extra_ind}        {sustain_dir!r},\n"
                            f"        {extra_ind}        'A3',\n"
                            f"        {extra_ind}        amp=0.8,\n"
                            f"        {extra_ind}        sustain=0.4,\n"
                            f"        {extra_ind}        release=0.05,\n"
                            f"        {extra_ind}        release_folder={rel_dir!r},\n"
                            f"        {extra_ind}        release_amp=1.0,\n"
                            f"        {extra_ind}    )\n"
                            f"{tm_tail}"
                        )
                    return p

                p_muted = _write_rel_case("muted", True)
                p_ref = _write_rel_case("ref", False)

                st_m_dir = os.path.join(self.tmp_dir, f"qf6_r4_st_m_{use_late_tempo_map}")
                st_r_dir = os.path.join(self.tmp_dir, f"qf6_r4_st_r_{use_late_tempo_map}")
                r_m = render_script(
                    p_muted,
                    output=os.path.join(self.tmp_dir, f"qf6_r4_m_{use_late_tempo_map}.wav"),
                    stems_dir=st_m_dir,
                    bus_stems=True,
                    format="float32",
                    lufs=False,
                    no_backup=True,
                    no_midi=True,
                )
                r_r = render_script(
                    p_ref,
                    output=os.path.join(self.tmp_dir, f"qf6_r4_r_{use_late_tempo_map}.wav"),
                    stems_dir=st_r_dir,
                    bus_stems=True,
                    format="float32",
                    lufs=False,
                    no_backup=True,
                    no_midi=True,
                )
                self.assertTrue(r_m["ok"], r_m)
                self.assertTrue(r_r["ok"], r_r)

                b_m = r_m["tracks"][0]["buses"]["inner"]
                b_r = r_r["tracks"][0]["buses"]["inner"]
                # Release burst at 6 kHz adds strong brilliance_4k_10k; without release sample it is <-70 dB
                self.assertGreater(b_r["spectrum_db"]["brilliance_4k_10k"], -35.0)
                self.assertEqual(b_m["peak_db"], b_r["peak_db"])
                self.assertEqual(b_m["rms_db"], b_r["rms_db"])
                self.assertEqual(b_m["spectrum_db"], b_r["spectrum_db"])
                self.assertEqual(r_m["tracks"][0]["peak_db"], -120.0)

                with open(os.path.join(st_m_dir, "stem_inner.wav"), "rb") as f1, open(
                    os.path.join(st_r_dir, "stem_inner.wav"), "rb"
                ) as f2:
                    self.assertEqual(f1.read(), f2.read())



if __name__ == "__main__":
    unittest.main()
