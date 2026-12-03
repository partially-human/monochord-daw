"""Unit tests for audio import: float32, extensible WAV, and audio formats."""

import io
import os
import struct
import tempfile
import unittest

from monochord.core.samples import (
    SampleBuffer,
    clear_sample_cache,
    get_sample,
    load_sample,
    resolve_sample_path,
    set_active_project_path,
)


def _make_wav_header(
    format_tag: int,
    channels: int,
    sample_rate: int,
    bits_per_sample: int,
    data_bytes: bytes,
    extensible_subformat: int = 0,
) -> bytes:
    bytes_per_sample = bits_per_sample // 8
    block_align = channels * bytes_per_sample
    byte_rate = sample_rate * block_align

    fmt_body = bytearray()
    fmt_body.extend(struct.pack("<HHIIHH", format_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample))

    if format_tag == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE
        cb_size = 22
        valid_bits = bits_per_sample
        channel_mask = 3 if channels == 2 else 1
        # Subformat GUID: subformat as uint16, then standard PCM/float remainder
        guid = struct.pack("<H", extensible_subformat) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt_body.extend(struct.pack("<HHI", cb_size, valid_bits, channel_mask))
        fmt_body.extend(guid)

    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + bytes(fmt_body)
    data_chunk = b"data" + struct.pack("<I", len(data_bytes)) + data_bytes

    total_len = 4 + len(fmt_chunk) + len(data_chunk)
    riff_header = b"RIFF" + struct.pack("<I", total_len) + b"WAVE"
    return riff_header + fmt_chunk + data_chunk


class TestAudioImport(unittest.TestCase):
    def setUp(self):
        clear_sample_cache()
        set_active_project_path(None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def tearDown(self):
        clear_sample_cache()
        set_active_project_path(None)

    def test_load_float32_wav(self):
        # 1 channel, 44100Hz, 32-bit IEEE float with 4 samples: 0.0, 0.5, -0.5, 1.0
        data = struct.pack("<4f", 0.0, 0.5, -0.5, 1.0)
        wav_bytes = _make_wav_header(format_tag=3, channels=1, sample_rate=44100, bits_per_sample=32, data_bytes=data)
        path = os.path.join(self.tmp.name, "float32.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)

        buf = load_sample(path)
        self.assertEqual(buf.sample_rate, 44100)
        self.assertEqual(buf.channels, 1)
        self.assertEqual(buf.n_frames, 4)
        self.assertAlmostEqual(buf.data_l[0], 0.0)
        self.assertAlmostEqual(buf.data_l[1], 0.5)
        self.assertAlmostEqual(buf.data_l[2], -0.5)
        self.assertAlmostEqual(buf.data_l[3], 1.0)
        self.assertEqual(list(buf.data_l), list(buf.data_r))
        self.assertIn("IEEE Float", buf.format_desc)

    def test_load_float64_wav(self):
        data = struct.pack("<2d", 0.75, -0.25)
        wav_bytes = _make_wav_header(format_tag=3, channels=1, sample_rate=48000, bits_per_sample=64, data_bytes=data)
        path = os.path.join(self.tmp.name, "float64.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)

        buf = load_sample(path)
        self.assertEqual(buf.sample_rate, 48000)
        self.assertEqual(buf.n_frames, 2)
        self.assertAlmostEqual(buf.data_l[0], 0.75)
        self.assertAlmostEqual(buf.data_l[1], -0.25)

    def test_load_extensible_pcm_wav(self):
        # 16-bit PCM inside WAVE_FORMAT_EXTENSIBLE
        data = struct.pack("<2h", 16384, -16384)
        wav_bytes = _make_wav_header(
            format_tag=0xFFFE,
            channels=1,
            sample_rate=44100,
            bits_per_sample=16,
            data_bytes=data,
            extensible_subformat=1,  # PCM
        )
        path = os.path.join(self.tmp.name, "ext_pcm.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)

        buf = load_sample(path)
        self.assertEqual(buf.n_frames, 2)
        self.assertAlmostEqual(buf.data_l[0], 0.5, places=3)
        self.assertAlmostEqual(buf.data_l[1], -0.5, places=3)
        self.assertIn("Extensible", buf.format_desc)

    def test_load_extensible_float_wav(self):
        # 32-bit float inside WAVE_FORMAT_EXTENSIBLE (standard export of many DAWs)
        data = struct.pack("<2f", 0.4, -0.8)
        wav_bytes = _make_wav_header(
            format_tag=0xFFFE,
            channels=1,
            sample_rate=44100,
            bits_per_sample=32,
            data_bytes=data,
            extensible_subformat=3,  # Float
        )
        path = os.path.join(self.tmp.name, "ext_float.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)

        buf = load_sample(path)
        self.assertEqual(buf.n_frames, 2)
        self.assertAlmostEqual(buf.data_l[0], 0.4, places=5)
        self.assertAlmostEqual(buf.data_l[1], -0.8, places=5)
        self.assertIn("Extensible Float", buf.format_desc)

    def test_load_pcm_32bit_integer(self):
        # 32-bit signed integer PCM
        data = struct.pack("<2i", 1073741824, -1073741824)
        wav_bytes = _make_wav_header(format_tag=1, channels=1, sample_rate=44100, bits_per_sample=32, data_bytes=data)
        path = os.path.join(self.tmp.name, "pcm32.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes)

        buf = load_sample(path)
        self.assertEqual(buf.n_frames, 2)
        self.assertAlmostEqual(buf.data_l[0], 0.5, places=4)
        self.assertAlmostEqual(buf.data_l[1], -0.5, places=4)

    def test_corrupt_wav_raises_value_error(self):
        bad_path = os.path.join(self.tmp.name, "bad.wav")
        with open(bad_path, "wb") as f:
            f.write(b"NOT_A_WAV_FILE_HEADER")
        with self.assertRaises(ValueError):
            load_sample(bad_path)


if __name__ == "__main__":
    unittest.main()
