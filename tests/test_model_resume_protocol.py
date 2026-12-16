"""Synthetic header-only checks: no transport, model, file or service."""

import unittest

from studio_core.model_resume_protocol import ResumeDecision, decide_resume


_TAG = '"pinned-representation"'
_SUFFIX = (
    ("ETag", _TAG),
    ("Content-Length", "75"),
    ("Content-Range", "bytes 25-99/100"),
)
_FULL = (("ETag", _TAG), ("Content-Length", "100"))


class TestPinnedModelResumeDecision(unittest.TestCase):
    def decide(self, *, headers=_SUFFIX, **changes):
        settings = {
            "expected_size": 100,
            "expected_sha256": "a" * 64,
            "verified_offset": 25,
            "strong_etag": _TAG,
            "status": 206,
            "headers": headers,
        }
        return decide_resume(**(settings | changes))

    def test_exact_identity_and_suffix_are_eligible(self):
        self.assertIs(self.decide(), ResumeDecision.APPEND_EXACT_SUFFIX)
        self.assertIs(
            self.decide(headers=[*(_SUFFIX[1:]), ("eTaG", f"\t{_TAG} "),
                                 ("Content-Encoding", "IDENTITY"),
                                 ("Content-Type", "application/octet-stream")]),
            ResumeDecision.APPEND_EXACT_SUFFIX,
        )
        self.assertIs(self.decide(verified_offset=99, headers=(
            ("Content-Length", "1"), ("Content-Range", "bytes 99-99/100"), ("ETag", _TAG),
        )), ResumeDecision.APPEND_EXACT_SUFFIX)

    def test_matching_200_only_requests_fresh_start(self):
        self.assertIs(self.decide(status=200, headers=_FULL), ResumeDecision.RESTART_FROM_ZERO)
        for headers in (
            _SUFFIX,
            (*_FULL, ("Content-Range", "")),
            (("ETag", '"different"'), _FULL[1]),
            (("ETag", _TAG), ("Content-Length", "75")),
            (_FULL[1],),
        ):
            with self.subTest(headers=headers):
                self.assertIs(self.decide(status=200, headers=headers), ResumeDecision.REJECT)

    def test_refuses_other_statuses_including_unsatisfiable_range(self):
        for status in (204, 301, 304, 404, 416, 500, "206"):
            with self.subTest(status=status):
                self.assertIs(self.decide(status=status), ResumeDecision.REJECT)
        self.assertIs(self.decide(status=416, verified_offset=100, headers=(
            ("Content-Range", "bytes */100"), ("ETag", _TAG), ("Content-Length", "0"),
        )), ResumeDecision.REJECT)

    def test_refuses_wrong_ranges_and_framing(self):
        for value in ("bytes 24-99/100", "bytes 25-98/100", "bytes 25-99/101",
                      "bytes 25-99/*", "bytes 25-99/100, bytes 0-1/100", "items 25-99/100"):
            with self.subTest(range=value):
                self.assertIs(self.decide(headers=(*_SUFFIX[:2], ("Content-Range", value))),
                              ResumeDecision.REJECT)
        for length in ("", "0", "74", "76", "075", "75, 75"):
            with self.subTest(length=length):
                self.assertIs(self.decide(headers=(_SUFFIX[0], ("Content-Length", length), _SUFFIX[2])),
                              ResumeDecision.REJECT)
        for extra in (("Content-Encoding", "gzip"), ("Transfer-Encoding", "chunked"),
                      ("Content-Type", "multipart/byteranges; boundary=synth"),
                      ("Content-Type", "text/html"),
                      ("Content-Type", "application/json, application/octet-stream")):
            with self.subTest(header=extra):
                self.assertIs(self.decide(headers=(*_SUFFIX, extra)), ResumeDecision.REJECT)

    def test_refuses_missing_duplicate_and_untrusted_validators(self):
        for skip in range(len(_SUFFIX)):
            with self.subTest(missing=skip):
                self.assertIs(self.decide(headers=_SUFFIX[:skip] + _SUFFIX[skip + 1:]),
                              ResumeDecision.REJECT)
        for key, value in _SUFFIX:
            with self.subTest(duplicate=key):
                self.assertIs(self.decide(headers=(*_SUFFIX, (key.lower(), value))),
                              ResumeDecision.REJECT)
        for remote in ('"different"', f"W/{_TAG}", _TAG[1:-1], f'{_TAG}, {_TAG}'):
            with self.subTest(etag=remote):
                self.assertIs(self.decide(headers=(("ETag", remote), *_SUFFIX[1:])),
                              ResumeDecision.REJECT)
        for headers in (None, dict(_SUFFIX), (*_SUFFIX, ("Invalid Field", "test")),
                        (*_SUFFIX, ("X-Trace", "test\r\n")), (*_SUFFIX, ("X-Trace",))):
            with self.subTest(headers=headers):
                self.assertIs(self.decide(headers=headers), ResumeDecision.REJECT)

    def test_refuses_missing_pinned_metadata_or_invalid_partial_length(self):
        for override in (
            {"expected_size": 0}, {"expected_size": 1 << 63}, {"expected_size": True},
            {"verified_offset": 0}, {"verified_offset": -1}, {"verified_offset": 100},
            {"verified_offset": True}, {"expected_sha256": None}, {"expected_sha256": "bad"},
            {"strong_etag": ""}, {"strong_etag": f"W/{_TAG}"}, {"strong_etag": '""'},
        ):
            with self.subTest(override=override):
                self.assertIs(self.decide(**override), ResumeDecision.REJECT)
