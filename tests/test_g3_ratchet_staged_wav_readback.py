"""Exercise bounded staged hashing without changing supported WAV formats."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

from studio_core.audio.offline_synth import pcm16_header
from studio_core.export.export_suite import _read_staged_wav_digest, _wav_digest


class _ObservedStream:
    def __init__(self, stream, *, short=False, extra=False):
        self.stream = stream
        self.short = short
        self.extra = extra
        self.blocks = []
        self.rewinds = 0

    def fileno(self):
        return self.stream.fileno()

    def read(self, length):
        raw = self.stream.read(length)
        return b"\x00" if self.extra and length == 1 and not raw else raw

    def readinto(self, target):
        self.blocks.append(len(target))
        return self.stream.readinto(target[:-1] if self.short else target)

    def seek(self, offset):
        self.rewinds += 1
        return self.stream.seek(offset)


class StagedWavReadbackTests(unittest.TestCase):
    def test_canonical_digest_has_bounded_full_reads_and_old_metadata(self):
        payload = bytes(range(256)) * 3073 + b"\x00\x80\xff\x7f"
        raw = pcm16_header(44100, len(payload)) + payload
        with TemporaryDirectory() as root:
            path = Path(root) / "canonical.wav"
            path.write_bytes(raw)
            with path.open("rb") as stream:
                observed = _ObservedStream(stream)
                result = _read_staged_wav_digest(observed, path.name, True)
        self.assertEqual(result, _wav_digest(raw, path.name))
        self.assertEqual(result["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(observed.blocks, [262144, 262144, 262144, 260])
        self.assertEqual(observed.rewinds, 0)

    def test_noncanonical_mono_rewinds_same_handle_into_original_parser(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "mono.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                out.writeframes(b"\x00\x00\x00\x80\xff\x7f" * 100)
            expected = _wav_digest(path.read_bytes(), path.name)
            with path.open("rb") as stream:
                observed = _ObservedStream(stream)
                self.assertEqual(_read_staged_wav_digest(observed, path.name, True), expected)
                self.assertEqual(observed.rewinds, 1)
        self.assertEqual(expected["channels"], 1)
        self.assertEqual(expected["sample_rate"], 8000)

    def test_failed_exact_read_or_growing_eof_produces_no_digest(self):
        payload = b"\x80\x7f\x00\x00" * 1024
        raw = pcm16_header(8000, len(payload)) + payload
        with TemporaryDirectory() as root:
            path = Path(root) / "read.wav"
            path.write_bytes(raw)
            for change in ("short", "extra"):
                with self.subTest(change=change), path.open("rb") as stream:
                    observed = _ObservedStream(stream, **{change: True})
                    with self.assertRaisesRegex(ValueError, "Audio file length changed"):
                        _read_staged_wav_digest(observed, path.name, True)
