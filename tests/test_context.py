"""Unit tests for Priority 3.1: Immutable TimelineContext and per-thread stack."""

import dataclasses
import random
import threading
import unittest

from monochord.dsl.api import (
    Session, set_session, get_session,
    play, sleep, in_thread, fx, groove, use_groove,
    use_synth, use_bpm, with_bpm,
    dynamics, use_dynamics,
    bus,
    rand, rrand, choose, use_random_seed,
    get_current_clock, get_current_groove, get_current_dynamics,
    _THREAD_LOCAL, _clear_thread_context,
)
from monochord.dsl.context import (
    TimelineContext, get_timeline_context, push_timeline_context,
    pop_timeline_context, set_timeline_context, derive_child_seed,
)


class TestTimelineContext(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        set_session(self.session)
        _clear_thread_context()

    def tearDown(self):
        _clear_thread_context()

    def test_timeline_context_immutable(self):
        ctx = get_timeline_context()
        self.assertIsInstance(ctx, TimelineContext)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ctx.synth = "saw"

    def test_sibling_threads_get_distinct_random_streams(self):
        """Sibling threads should get distinct, deterministic random streams (QUICKFIXES #11)."""
        use_random_seed(12345)
        results = {}

        @in_thread(name="lead")
        def lead():
            results["lead"] = [rand() for _ in range(5)]

        @in_thread(name="bass")
        def bass():
            results["bass"] = [rand() for _ in range(5)]

        self.assertIn("lead", results)
        self.assertIn("bass", results)
        self.assertNotEqual(results["lead"], results["bass"])

        # Re-running with same seed must produce identical results
        results_rerun = {}
        use_random_seed(12345)

        @in_thread(name="lead")
        def lead2():
            results_rerun["lead"] = [rand() for _ in range(5)]

        @in_thread(name="bass")
        def bass2():
            results_rerun["bass"] = [rand() for _ in range(5)]

        self.assertEqual(results["lead"], results_rerun["lead"])
        self.assertEqual(results["bass"], results_rerun["bass"])

    def test_sibling_unnamed_threads_distinct_random_streams(self):
        """Unnamed sibling threads also get distinct random streams."""
        use_random_seed(99)
        seqs = []

        @in_thread
        def worker1():
            seqs.append([rand() for _ in range(3)])

        @in_thread
        def worker2():
            seqs.append([rand() for _ in range(3)])

        self.assertEqual(len(seqs), 2)
        self.assertNotEqual(seqs[0], seqs[1])

    def test_context_manager_reuse_no_self_prev(self):
        """Reusing the same context manager instance must not suffer reuse races or stale restores."""
        shared_groove = groove("swing")
        self.assertIsNone(get_current_groove())

        with shared_groove:
            self.assertIsNotNone(get_current_groove())
            with shared_groove:
                self.assertIsNotNone(get_current_groove())
            self.assertIsNotNone(get_current_groove())

        self.assertIsNone(get_current_groove())

        # Reuse again
        with shared_groove:
            self.assertIsNotNone(get_current_groove())
        self.assertIsNone(get_current_groove())

    def test_fx_reuse_no_self_prev(self):
        """Reusing the same fx instance nested or sequentially works cleanly."""
        shared_fx = fx("echo", phase=0.5, decay=1.0)
        ctx0 = get_timeline_context()
        self.assertEqual(len(ctx0.fx_stack), 0)

        with shared_fx:
            ctx1 = get_timeline_context()
            self.assertEqual(len(ctx1.fx_stack), 1)
            with shared_fx:
                ctx2 = get_timeline_context()
                self.assertEqual(len(ctx2.fx_stack), 2)
            ctx1_after = get_timeline_context()
            self.assertEqual(len(ctx1_after.fx_stack), 1)

        ctx0_after = get_timeline_context()
        self.assertEqual(len(ctx0_after.fx_stack), 0)

    def test_child_thread_modifications_do_not_leak(self):
        """State changes in child thread must never leak to parent."""
        use_synth("beep")
        use_random_seed(42)

        @in_thread(name="worker")
        def worker():
            use_synth("saw")
            use_groove("swing")
            use_dynamics([(0, 0.1), (4, 0.9)])
            use_random_seed(999)

        # Parent thread state must be completely preserved
        self.assertEqual(get_timeline_context().synth, "beep")
        self.assertIsNone(get_current_groove())
        self.assertIsNone(get_current_dynamics())

    def test_exception_in_context_manager_pops_stack(self):
        """Exceptions inside context managers must pop the stack cleanly."""
        get_timeline_context()
        initial_depth = len(_THREAD_LOCAL.context_stack)
        try:
            with fx("echo"):
                self.assertEqual(len(_THREAD_LOCAL.context_stack), initial_depth + 1)
                raise RuntimeError("simulated error inside fx")
        except RuntimeError:
            pass

        self.assertEqual(len(_THREAD_LOCAL.context_stack), initial_depth)
        self.assertEqual(len(get_timeline_context().fx_stack), 0)

    def test_no_dead_offline_flag(self):
        """QUICKFIXES #33: Ensure unused offline flag is removed from context and storage."""
        ctx = get_timeline_context()
        self.assertFalse(hasattr(ctx, "offline"))
        self.assertFalse(hasattr(_THREAD_LOCAL, "offline"))


if __name__ == "__main__":
    unittest.main()
