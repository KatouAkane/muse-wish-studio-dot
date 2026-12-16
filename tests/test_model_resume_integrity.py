"""Offline resume byte-integrity tests; synthetic generators, no I/O or model."""

import hashlib
import unittest
from unittest.mock import patch

from studio_core import model_resume_integrity as integrity
from studio_core.model_resume_integrity import StreamVerdict, verify_resume_stream


_PREFIX = b"\x00bC"
_SUFFIX = b"\x01fghi"
_TAG = '"synthetic-model-v1"'
_RANGE = (("ETag", _TAG), ("Content-Length", "5"), ("Content-Range", "bytes 3-7/8"))
_FULL = (("ETag", _TAG), ("Content-Length", "8"))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _chunks(*pieces):
    yield from pieces


class _Observed:
    def __init__(self, events, name, chunks):
        self.events, self.name, self.chunks = events, name, chunks

    def __iter__(self):
        self.events.append(self.name)
        return iter(self.chunks)


class TestOfflineResumeIntegrity(unittest.TestCase):
    def verify(self, **overrides):
        config = {
            "expected_size": len(_PREFIX) + len(_SUFFIX),
            "expected_sha256": _sha(_PREFIX + _SUFFIX),
            "verified_offset": len(_PREFIX),
            "pinned_prefix_sha256": _sha(_PREFIX),
            "strong_etag": _TAG,
            "status": 206,
            "headers": _RANGE,
            "prefix_chunks": _chunks(_PREFIX),
            "suffix_chunks": _chunks(_SUFFIX),
        }
        return verify_resume_stream(**(config | overrides))

    def test_actual_split_stream_matches_both_independent_pins(self):
        for split in (1, 2, 3, 4):
            with self.subTest(split=split):
                self.assertIs(self.verify(
                    prefix_chunks=_chunks(_PREFIX[:1], _PREFIX[1:]),
                    suffix_chunks=_chunks(_SUFFIX[:split], _SUFFIX[split:]),
                ), StreamVerdict.MATCHED_PINNED_BYTES)

    def test_header_decision_is_rechecked_before_touching_either_iterator(self):
        for status, headers in ((200, _FULL), (416, _RANGE), (206, _FULL),
                                (206, (("ETag", '"changed"'), *_RANGE[1:]))):
            events = []
            with self.subTest(status=status, headers=headers):
                self.assertIs(self.verify(status=status, headers=headers,
                    prefix_chunks=_Observed(events, "prefix", (_PREFIX,)),
                    suffix_chunks=_Observed(events, "suffix", (_SUFFIX,)),
                ), StreamVerdict.REJECT)
                self.assertEqual(events, [])

    def test_independent_prefix_digest_and_exact_eof_precede_any_suffix_pull(self):
        for segments, pin in (((b"Bad",), _sha(_PREFIX)),
                              ((_PREFIX,), _sha(b"Bad")),
                              ((_PREFIX[:-1],), _sha(_PREFIX)),
                              ((_PREFIX, b"!"), _sha(_PREFIX))):
            events = []
            with self.subTest(segments=segments, pin=pin):
                self.assertIs(self.verify(pinned_prefix_sha256=pin,
                    prefix_chunks=_Observed(events, "prefix", segments),
                    suffix_chunks=_Observed(events, "suffix", (_SUFFIX,)),
                ), StreamVerdict.REJECT)
                self.assertEqual(events, ["prefix"])
        self.assertIs(self.verify(pinned_prefix_sha256=""), StreamVerdict.REJECT)

    def test_body_length_must_match_even_with_correct_declared_range(self):
        self.assertIs(self.verify(suffix_chunks=_chunks(_SUFFIX[:-1])), StreamVerdict.REJECT)
        self.assertIs(self.verify(suffix_chunks=_chunks(_SUFFIX + b"!")), StreamVerdict.REJECT)
        seen = []
        def extra_after_exact_length():
            for index, piece in enumerate((_SUFFIX, b"!", b"not pulled")):
                seen.append(index)
                yield piece
        self.assertIs(self.verify(suffix_chunks=extra_after_exact_length()), StreamVerdict.REJECT)
        self.assertEqual(seen, [0, 1])

    def test_full_digest_rejects_correct_size_but_wrong_bytes(self):
        self.assertIs(self.verify(suffix_chunks=_chunks(b"wrong")), StreamVerdict.REJECT)
        self.assertIs(self.verify(prefix_chunks=_chunks(b"Bad"), pinned_prefix_sha256=_sha(b"Bad")),
                      StreamVerdict.REJECT)
        self.assertIs(self.verify(expected_sha256=_sha(_SUFFIX)), StreamVerdict.REJECT)

    def test_finite_total_chunk_and_shared_count_bounds(self):
        def split():
            return {"prefix_chunks": _chunks(_PREFIX[:1], _PREFIX[1:]),
                    "suffix_chunks": _chunks(_SUFFIX[:2], _SUFFIX[2:])}
        with patch.object(integrity, "_MAX_CHUNK", 4):
            self.assertIs(self.verify(), StreamVerdict.REJECT)
            self.assertIs(self.verify(**split()), StreamVerdict.MATCHED_PINNED_BYTES)
        with patch.object(integrity, "_MAX_CHUNKS", 3):
            self.assertIs(self.verify(**split()), StreamVerdict.REJECT)
        with patch.object(integrity, "_MAX_CHUNKS", 4):
            self.assertIs(self.verify(**split()), StreamVerdict.MATCHED_PINNED_BYTES)
        events = []
        with patch.object(integrity, "_MAX_SIZE", 7):
            self.assertIs(self.verify(prefix_chunks=_Observed(events, "prefix", (_PREFIX,))),
                          StreamVerdict.REJECT)
        self.assertEqual(events, [])

    def test_bad_chunks_and_interrupted_iterators_fail_closed(self):
        for chunk in (b"", bytearray(_SUFFIX), memoryview(_SUFFIX), "wrong", None):
            with self.subTest(chunk=type(chunk)):
                self.assertIs(self.verify(suffix_chunks=_chunks(chunk)), StreamVerdict.REJECT)
        def disconnect_after_last_bytes():
            yield _SUFFIX
            raise RuntimeError("synthetic stream ended without EOF")
        self.assertIs(self.verify(suffix_chunks=disconnect_after_last_bytes()), StreamVerdict.REJECT)
        self.assertIs(self.verify(is_cancelled=lambda: 1), StreamVerdict.REJECT)

    def test_cancellation_before_during_and_after_bytes_never_matches(self):
        events = []
        self.assertIs(self.verify(is_cancelled=lambda: True,
            prefix_chunks=_Observed(events, "prefix", (_PREFIX,)),
            suffix_chunks=_Observed(events, "suffix", (_SUFFIX,)),
        ), StreamVerdict.CANCELLED)
        self.assertEqual(events, [])
        for phase in ("prefix", "suffix", "eof"):
            events = []
            cancelled = False
            def cancel_on_pull(piece):
                nonlocal cancelled
                events.append(phase)
                cancelled = True
                yield piece
                events.append("unexpected extra pull")
            def cancel_at_eof():
                nonlocal cancelled
                yield _SUFFIX
                events.append("eof")
                cancelled = True
            with self.subTest(phase=phase):
                overrides = {"is_cancelled": lambda: cancelled}
                if phase == "prefix":
                    overrides["prefix_chunks"] = cancel_on_pull(_PREFIX)
                    overrides["suffix_chunks"] = _Observed(events, "unexpected suffix", (_SUFFIX,))
                elif phase == "suffix":
                    overrides["suffix_chunks"] = cancel_on_pull(_SUFFIX)
                else:
                    overrides["suffix_chunks"] = cancel_at_eof()
                self.assertIs(self.verify(**overrides), StreamVerdict.CANCELLED)
                self.assertEqual(events, [phase])
