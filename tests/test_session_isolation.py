"""Unit tests for multi-session and multi-project isolation (Priority 3.3).

Verifies that two or more projects/sessions running in separate threads within
the same process do not leak state, BPM, synths, sample paths, sample cache,
random number generator streams, or render contexts to one another.
"""

import os
import random
import tempfile
import threading
import unittest

from monochord.core.clock import Clock
from monochord.core.samples import (
    add_sample_dir,
    clear_sample_cache,
    get_sample,
    get_sample_dirs,
    resolve_sample_path,
    set_sample_dir,
)
from monochord.dsl.api import (
    Session,
    choose,
    get_current_synth,
    get_render_context,
    get_session,
    play,
    rand,
    run_track,
    set_default_seed,
    set_dry_run,
    set_render_context,
    set_session,
    sleep,
    use_bpm,
    use_random_seed,
    use_synth,
)


class TestSessionIsolation(unittest.TestCase):

    def test_concurrent_sessions_distinct_bpm_and_synth(self):
        """Two concurrent threads with different sessions maintain isolated BPM, clock and synth."""
        sess_a = Session()
        sess_b = Session()
        barrier = threading.Barrier(2)
        errors = []

        def worker_a():
            try:
                set_session(sess_a)
                use_bpm(160)
                use_synth("saw")
                barrier.wait(timeout=5)
                # Verify state hasn't been corrupted by worker_b
                if sess_a.clock.bpm != 160:
                    errors.append(f"Session A BPM is {sess_a.clock.bpm}, expected 160")
                if get_current_synth() != "saw":
                    errors.append(f"Session A synth is {get_current_synth()}, expected saw")
                play(60)
                sleep(1)
                if sess_a.clock.logical_beats != 1.0:
                    errors.append(f"Session A logical beats {sess_a.clock.logical_beats}, expected 1.0")
            except Exception as e:
                errors.append(f"Worker A exception: {e}")

        def worker_b():
            try:
                set_session(sess_b)
                use_bpm(75)
                use_synth("square")
                barrier.wait(timeout=5)
                # Verify state hasn't been corrupted by worker_a
                if sess_b.clock.bpm != 75:
                    errors.append(f"Session B BPM is {sess_b.clock.bpm}, expected 75")
                if get_current_synth() != "square":
                    errors.append(f"Session B synth is {get_current_synth()}, expected square")
                play(72)
                sleep(4)
                if sess_b.clock.logical_beats != 4.0:
                    errors.append(f"Session B logical beats {sess_b.clock.logical_beats}, expected 4.0")
            except Exception as e:
                errors.append(f"Worker B exception: {e}")

        t_a = threading.Thread(target=worker_a)
        t_b = threading.Thread(target=worker_b)
        t_a.start()
        t_b.start()
        t_a.join(timeout=5)
        t_b.join(timeout=5)

        self.assertFalse(t_a.is_alive())
        self.assertFalse(t_b.is_alive())
        self.assertEqual(errors, [])

    def test_sample_directories_isolated_per_session(self):
        """Sample search paths added in one session are not visible in another."""
        sess_a = Session()
        sess_b = Session()

        set_session(sess_a)
        set_sample_dir("/tmp/monochord_test_isolated_dir_a")
        dirs_a = get_sample_dirs()

        set_session(sess_b)
        set_sample_dir("/tmp/monochord_test_isolated_dir_b")
        dirs_b = get_sample_dirs()

        self.assertIn("/tmp/monochord_test_isolated_dir_a", dirs_a)
        self.assertNotIn("/tmp/monochord_test_isolated_dir_b", dirs_a)

        self.assertIn("/tmp/monochord_test_isolated_dir_b", dirs_b)
        self.assertNotIn("/tmp/monochord_test_isolated_dir_a", dirs_b)

    def test_sample_cache_isolated_per_session(self):
        """Sample buffer caches are isolated per session; clearing one does not clear the other."""
        sess_a = Session()
        sess_b = Session()

        path = resolve_sample_path("kick")

        set_session(sess_a)
        buf_a = get_sample(path)
        self.assertIn(path, sess_a.sample_cache)

        set_session(sess_b)
        self.assertEqual(sess_b.sample_cache, {})
        buf_b = get_sample(path)
        self.assertIn(path, sess_b.sample_cache)

        # Clear cache in Session B only
        clear_sample_cache()
        self.assertEqual(sess_b.sample_cache, {})

        # Switch back to Session A; its cache must remain intact
        set_session(sess_a)
        self.assertIn(path, sess_a.sample_cache)
        buf_a_cached = get_sample(path)
        self.assertIs(buf_a, buf_a_cached)

    def test_rng_stream_isolated_per_session(self):
        """Each session maintains an independent repeatable RNG stream."""
        sess_a = Session()
        sess_b = Session()

        set_session(sess_a)
        use_random_seed(42)
        r_a1 = rand()

        set_session(sess_b)
        use_random_seed(42)
        r_b1 = rand()

        self.assertEqual(r_a1, r_b1)

        # Advance Session A multiple times
        set_session(sess_a)
        vals_a = [rand() for _ in range(5)]

        # Session B advances once and should match the first value from A
        set_session(sess_b)
        val_b = rand()
        self.assertEqual(val_b, vals_a[0])

    def test_dry_run_and_render_context_isolated(self):
        """Dry run and render context flags are isolated per session."""
        sess_a = Session()
        sess_b = Session()

        set_session(sess_a)
        set_dry_run(True)
        dummy_ctx = {"title": "Project A"}
        set_render_context(dummy_ctx)

        self.assertTrue(sess_a.dry_run)
        self.assertEqual(get_render_context(), dummy_ctx)

        set_session(sess_b)
        self.assertFalse(sess_b.dry_run)
        self.assertIsNone(get_render_context())

        # Switch back to A
        set_session(sess_a)
        self.assertTrue(sess_a.dry_run)
        self.assertEqual(get_render_context(), dummy_ctx)

    def test_reset_isolation(self):
        """Resetting one session does not touch another session."""
        sess_a = Session()
        sess_b = Session()

        set_session(sess_a)
        use_synth("saw")
        use_bpm(150)

        set_session(sess_b)
        use_synth("square")
        use_bpm(90)

        # Reset A
        sess_a.reset()
        self.assertEqual(sess_a.current_synth, "beep")
        self.assertEqual(sess_a.clock.bpm, 120.0)

        # Check B is untouched
        self.assertEqual(sess_b.current_synth, "square")
        self.assertEqual(sess_b.clock.bpm, 90.0)


if __name__ == "__main__":
    unittest.main()
