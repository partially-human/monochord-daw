"""Backend capability hooks, per-event param isolation, and FX end hook."""

import threading
import time
import unittest

from monochord.backend.base import AudioBackend
from monochord.backend.native.engine import NativeSynthBackend
from monochord.dsl.api import Session, fx, play, run_track, set_session, use_synth


class TestCapabilities(unittest.TestCase):
    def setUp(self):
        self.previous = set_session(Session())

    def tearDown(self):
        set_session(self.previous)

    def test_native_rejects_unplayable_synth_at_use_synth(self):
        with self.assertRaises(ValueError) as cm:
            use_synth("tb303")
        self.assertIn("Available", str(cm.exception))

    def test_native_resolves_aliases(self):
        self.assertEqual(NativeSynthBackend().resolve_synth(":Prophet"), "dsaw")

    def test_default_backend_hooks_are_permissive(self):
        class Stub(AudioBackend):
            def schedule_note(self, e): pass
            def render_wav(self, f): pass
            def play_live(self): pass
            def reset(self): pass
            def close(self): pass
        stub = Stub()
        self.assertEqual(stub.resolve_synth(":Anything"), "anything")
        self.assertIsNone(stub.synth_params("anything"))
        stub.end_fx("x", 1.0)  # no-op
        stub.retime_all_fx_timelines()  # no-op

    def test_play_unknown_param_still_rejected_on_native(self):
        with self.assertRaises(TypeError):
            play(60, bogus=1)

    def test_chord_notes_do_not_share_extra_params(self):
        play([60, 64, 67], synth="dsaw", detune=0.2)
        from monochord.dsl.api import get_session
        events = get_session().backend.events
        events[0].extra_params["detune"] = 9
        self.assertEqual(events[1].extra_params["detune"], 0.2)

    def test_run_track_accepts_backend(self):
        backend = NativeSynthBackend()
        with run_track("/tmp/_unused.wav", play_after=False, backend=backend) as session:
            self.assertIs(session.backend, backend)

    def test_fx_exit_notifies_backend(self):
        calls = []
        backend = NativeSynthBackend()
        backend.end_fx = lambda fx_id, end: calls.append((fx_id, end))
        session = Session(backend=backend)
        set_session(session)
        with fx("reverb"):
            play(60)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].startswith("reverb"))


if __name__ == "__main__":
    unittest.main()
