"""Unit tests for rings, seeded randomness, pattern helpers, scoping and in_thread."""

import contextlib
import gc
import io
import os
import tempfile
import threading
import unittest

from monochord import (
    ring, spread, choose, shuffle, rand, rand_i, rrand, rrand_i, dice, one_in,
    use_random_seed, play, in_thread, with_bpm,
    use_bpm, use_synth, sleep, chord,
    use_groove, use_dynamics,
    run_track, fx, bus, dynamics, groove,
)
from monochord.dsl.api import (
    Ring, Session, get_current_dynamics, get_current_groove, get_session, set_session,
    get_timeline_context,
)


class TestRing(unittest.TestCase):

    def test_indexing_wraps(self):
        r = ring("C4", "E4", "G4")
        self.assertEqual(r[0], "C4")
        self.assertEqual(r[4], "E4")
        self.assertEqual(r[-1], "G4")
        self.assertEqual(len(r), 3)

    def test_single_list_is_unpacked(self):
        self.assertEqual(ring([1, 2, 3]), ring(1, 2, 3))
        self.assertEqual(ring(1, 2), [1, 2])

    def test_empty_ring_index_raises(self):
        with self.assertRaises(IndexError):
            ring()[0]

    def test_transforms(self):
        r = ring(1, 2, 3)
        self.assertEqual(r.reverse(), [3, 2, 1])
        self.assertEqual(r.rotate(1), [3, 1, 2])
        self.assertEqual(r.rotate(-1), [2, 3, 1])
        self.assertEqual(r.reflect(), [1, 2, 3, 2, 1])
        self.assertEqual(ring(1).reflect(), [1])
        self.assertEqual(r.mirror(), [1, 2, 3, 3, 2, 1])
        self.assertEqual(r.stretch(2), [1, 1, 2, 2, 3, 3])
        self.assertEqual(r.repeat(2), [1, 2, 3, 1, 2, 3])
        self.assertEqual(r.take(2), [1, 2])
        self.assertEqual(r.drop(2), [3])
        self.assertIsInstance(r[0:2], Ring)

    def test_tick_and_look(self):
        r = ring("C4", "E4", "G4")
        self.assertEqual(r.look(), "C4")
        self.assertEqual(r.tick(), "C4")
        self.assertEqual(r.look(), "C4")
        self.assertEqual(r.tick(), "E4")
        self.assertEqual(r.look(), "E4")
        self.assertEqual(r.tick(step=2), "C4")
        self.assertEqual(r.tick(key="alt"), "C4")
        self.assertEqual(r.look(key="alt"), "C4")

    def test_tick_and_look_isolated_across_in_thread(self):
        """Sharing a top-level ring across @in_thread blocks must keep tick/look thread-local."""
        captured = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with run_track("render/t.wav", play_after=False):
                        use_bpm(120)
                        r = ring("D4", "E4", "F#4", "A4")

                        @in_thread(name="t1")
                        def _t1():
                            captured["t1_look0"] = r.look()
                            captured["t1"] = [r.tick() for _ in range(3)]
                            captured["t1_look_end"] = r.look()
                            captured["t1_alt"] = [r.tick(key="alt", step=2) for _ in range(2)]

                        @in_thread(name="t2")
                        def _t2():
                            captured["t2_look0"] = r.look()
                            captured["t2"] = [r.tick() for _ in range(3)]
                            captured["t2_look_end"] = r.look()
                            captured["t2_alt"] = [r.tick(key="alt", step=2) for _ in range(2)]
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(captured["t1_look0"], "D4")
        self.assertEqual(captured["t1"], ["D4", "E4", "F#4"])
        self.assertEqual(captured["t1_look_end"], "F#4")
        self.assertEqual(captured["t1_alt"], ["D4", "F#4"])
        self.assertEqual(captured["t2_look0"], "D4")
        self.assertEqual(captured["t2"], ["D4", "E4", "F#4"])
        self.assertEqual(captured["t2_look_end"], "F#4")
        self.assertEqual(captured["t2_alt"], ["D4", "F#4"])

    def test_tick_isolated_parent_and_nested_in_thread(self):
        """Parent and nested @in_thread blocks maintain independent ring counters."""
        prev = set_session(Session())
        try:
            r = ring("D4", "E4", "F#4", "A4")
            self.assertEqual(r.tick(), "D4")
            outer_vals = []
            inner_vals = []

            @in_thread(name="outer")
            def _outer():
                outer_vals.append(r.tick())
                @in_thread(name="inner")
                def _inner():
                    inner_vals.extend([r.tick() for _ in range(3)])
                outer_vals.append(r.look())
                outer_vals.append(r.tick())

            self.assertEqual(r.look(), "D4")
            self.assertEqual(r.tick(), "E4")
            self.assertEqual(outer_vals, ["D4", "D4", "E4"])
            self.assertEqual(inner_vals, ["D4", "E4", "F#4"])
        finally:
            set_session(prev)

    def test_tick_persists_across_scoped_context_managers(self):
        """Entering fx/bus/groove/dynamics/with_bpm in the same thread must not reset ring.tick()."""
        prev = set_session(Session())
        try:
            r = ring("C4", "D4", "E4", "F4", "G4", "A4")
            seq = []
            seq.append(r.tick())
            with fx("reverb"):
                seq.append(r.tick())
            with bus("lead"):
                seq.append(r.tick())
            with groove("swing"):
                seq.append(r.tick())
            with dynamics([(0, 0.5), (4, 1.0)]):
                seq.append(r.tick())
            with with_bpm(90):
                seq.append(r.tick())
            self.assertEqual(seq, ["C4", "D4", "E4", "F4", "G4", "A4"])
        finally:
            set_session(prev)

    def test_tick_distinct_equal_rings_and_unhashable_items(self):
        """Two equal Ring instances have independent counters, and unhashable items work."""
        r1 = ring("C4", "E4", "G4")
        r2 = ring("C4", "E4", "G4")
        self.assertEqual(r1, r2)
        self.assertEqual(r1.tick(), "C4")
        self.assertEqual(r1.tick(), "E4")
        self.assertEqual(r2.tick(), "C4")
        self.assertEqual(r1.look(), "E4")
        self.assertEqual(r2.look(), "C4")

        r_unhashable = ring(["C4", "E4"], ["G4", "B4"])
        self.assertEqual(r_unhashable.look(), ["C4", "E4"])
        self.assertEqual(r_unhashable.tick(), ["C4", "E4"])
        self.assertEqual(r_unhashable.tick(), ["G4", "B4"])

    def test_tick_ephemeral_rings_do_not_collide_or_leak(self):
        """Short-lived rings must not reuse stale counters or leak WeakKeyDictionary entries."""
        prev = set_session(Session())
        try:
            results = [ring("A", "B", "C").tick() for _ in range(50)]
            self.assertEqual(results, ["A"] * 50)
            gc.collect()
            ctx = get_timeline_context()
            self.assertEqual(len(ctx.ring_ticks), 0)
        finally:
            set_session(prev)

    def test_tick_isolated_across_os_threads(self):
        """Sharing a Ring across real OS threading.Thread instances is thread-local."""
        r = ring("C4", "E4", "G4", "B4")
        out = {}

        def worker(tag):
            out[tag] = [r.tick() for _ in range(3)]

        # Run sequentially across two distinct OS threads so shared state would deterministically leak
        t1 = threading.Thread(target=worker, args=("a",))
        t1.start()
        t1.join()
        t2 = threading.Thread(target=worker, args=("b",))
        t2.start()
        t2.join()
        self.assertEqual(out["a"], ["C4", "E4", "G4"])
        self.assertEqual(out["b"], ["C4", "E4", "G4"])

    def test_shared_ring_in_threads_check_and_render_deterministic(self):
        """Shared ring across @in_thread renders deterministically and matches check dry-run."""
        from monochord.check import check_script
        from monochord.render import render_script

        script = (
            "from monochord import *\n"
            "with run_track('render/out.wav', play_after=False):\n"
            "    use_bpm(120)\n"
            "    r = ring('D4', 'E4', 'F#4', 'A4')\n"
            "    @in_thread(name='t1')\n"
            "    def _t1():\n"
            "        notes = [r.tick() for _ in range(3)]\n"
            "        print('t1:', notes)\n"
            "        for n in notes:\n"
            "            play(n, synth='sine', release=0.2, amp=0.3)\n"
            "            sleep(0.5)\n"
            "    @in_thread(name='t2')\n"
            "    def _t2():\n"
            "        notes = [r.tick() for _ in range(3)]\n"
            "        print('t2:', notes)\n"
            "        for n in notes:\n"
            "            play(n, synth='sine', release=0.2, amp=0.3)\n"
            "            sleep(0.5)\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                script_path = os.path.join(tmpdir, "song.py")
                with open(script_path, "w", encoding="utf-8") as fh:
                    fh.write(script)

                chk = check_script(script_path)
                self.assertTrue(chk["ok"])
                self.assertEqual(chk["tracks"][0]["notes"], 6)
                self.assertIn("t1: ['D4', 'E4', 'F#4']", chk["stdout"])
                self.assertIn("t2: ['D4', 'E4', 'F#4']", chk["stdout"])

                out1 = os.path.join(tmpdir, "render", "r1.wav")
                out2 = os.path.join(tmpdir, "render", "r2.wav")
                rep1 = render_script(script_path, output=out1, seed=7, no_backup=True)
                rep2 = render_script(script_path, output=out2, seed=7, no_backup=True)
                self.assertTrue(rep1["ok"])
                self.assertTrue(rep2["ok"])
                self.assertIn("t2: ['D4', 'E4', 'F#4']", rep1["stdout"])
                with open(out1, "rb") as f1, open(out2, "rb") as f2:
                    b1, b2 = f1.read(), f2.read()
                self.assertGreater(len(b1), 44)
                self.assertEqual(b1, b2)
            finally:
                os.chdir(orig_cwd)

    def test_spread_matches_sonic_pi(self):
        def bits(hits, steps):
            return "".join("x" if b else "." for b in spread(hits, steps))
        self.assertEqual(bits(3, 8), "x..x..x.")
        self.assertEqual(bits(5, 8), "x.xx.xx.")
        self.assertEqual(bits(4, 4), "xxxx")
        self.assertEqual(bits(0, 4), "....")
        for hits in range(0, 14):
            self.assertEqual(sum(spread(hits, 13)), hits)
            self.assertEqual(len(spread(hits, 13)), 13)

    def test_spread_validates(self):
        with self.assertRaises(ValueError):
            spread(5, 3)


class TestRandom(unittest.TestCase):

    def setUp(self):
        self.previous = set_session(Session())

    def tearDown(self):
        set_session(self.previous)

    def draw(self):
        return [rand(), rand_i(100), rrand(5, 6), rrand_i(1, 6), dice(), one_in(2),
                choose([1, 2, 3, 4]), list(shuffle([1, 2, 3, 4]))]

    def test_seed_makes_results_repeatable(self):
        use_random_seed(42)
        first = self.draw()
        use_random_seed(42)
        self.assertEqual(self.draw(), first)
        use_random_seed(43)
        self.assertNotEqual(self.draw(), first)

    def test_default_stream_is_deterministic_per_session(self):
        a = self.draw()
        set_session(Session())
        self.assertEqual(self.draw(), a)

    def test_ranges(self):
        use_random_seed(1)
        for _ in range(200):
            self.assertTrue(0.0 <= rand(2) < 2)
            self.assertIn(rand_i(3), (0, 1, 2))
            self.assertTrue(5 <= rrand(5, 6) <= 6)
            self.assertIn(rrand_i(1, 3), (1, 2, 3))
            self.assertIn(dice(4), (1, 2, 3, 4))

    def test_choose_empty_raises(self):
        with self.assertRaises(ValueError):
            choose([])

    def test_shuffle_keeps_items(self):
        self.assertEqual(sorted(shuffle([3, 1, 2])), [1, 2, 3])


class TestPatternsAndScopes(unittest.TestCase):

    def setUp(self):
        self.session = Session()
        self.previous = set_session(self.session)

    def tearDown(self):
        set_session(self.previous)

    def starts(self):
        return [e.start_time for e in self.session.backend.events]

    def test_with_bpm_restores_tempo(self):
        use_bpm(120)
        with with_bpm(60):
            sleep(1)
            self.assertEqual(self.session.clock.bpm, 60)
        self.assertEqual(self.session.clock.bpm, 120)
        self.assertAlmostEqual(self.session.clock.logical_seconds, 1.0)

    def test_with_bpm_restores_after_error(self):
        with self.assertRaises(RuntimeError):
            with with_bpm(60):
                raise RuntimeError
        self.assertEqual(self.session.clock.bpm, 120)

    def test_in_thread_offline_starts_now_without_advancing_caller(self):
        sleep(1)

        @in_thread
        def bass():
            play(36)
            sleep(2)
            play(43)

        play(60)
        times = {round(e.freq): e.start_time for e in self.session.backend.events}
        self.assertAlmostEqual(times[round(65.41)], 0.5)
        self.assertAlmostEqual(times[round(98.0)], 1.5)
        self.assertAlmostEqual(times[round(261.63)], 0.5)  # caller kept its own time
        self.assertAlmostEqual(self.session.clock.logical_seconds, 0.5)

    def test_in_thread_inherits_synth_and_does_not_leak(self):
        use_synth("saw")

        @in_thread
        def lead():
            use_synth("tri")
            play(60)

        play(60)
        self.assertEqual([e.synth for e in self.session.backend.events], ["tri", "saw"])

    def test_in_thread_does_not_leak_groove_dynamics(self):
        self.assertIsNone(get_current_groove())
        self.assertIsNone(get_current_dynamics())

        @in_thread
        def worker():
            use_groove("swing")
            use_dynamics([(0, 0.2), (4, 0.8)])

        self.assertIsNone(get_current_groove())
        self.assertIsNone(get_current_dynamics())

    def test_clear_groove_dynamics_in_child_does_not_wipe_session_default(self):
        try:
            use_groove("swing")
            use_dynamics([(0, 0.2), (4, 0.8)])
            self.assertIsNotNone(get_current_groove())
            self.assertIsNotNone(get_current_dynamics())

            @in_thread
            def worker():
                self.assertIsNotNone(get_current_groove())
                self.assertIsNotNone(get_current_dynamics())
                use_groove(None)
                use_dynamics(None)
                self.assertIsNone(get_current_groove())
                self.assertIsNone(get_current_dynamics())

            self.assertIsNotNone(get_current_groove())
            self.assertIsNotNone(get_current_dynamics())
        finally:
            use_groove(None)
            use_dynamics(None)


if __name__ == "__main__":
    unittest.main()
