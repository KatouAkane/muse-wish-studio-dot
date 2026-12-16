"""Pure response-header decision for a pinned artifact's attempted HTTP resume.

The caller must first establish its fixed source and the identity/length of its
private partial file. Even APPEND_EXACT_SUFFIX requires bounded body reads and
full local size/SHA-256 verification before any artifact may be published.
"""

from enum import Enum
import re


class ResumeDecision(Enum):
    APPEND_EXACT_SUFFIX = "append_exact_suffix"
    RESTART_FROM_ZERO = "restart_from_zero"
    REJECT = "reject"


_HEADER_NAME = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}", re.ASCII)
_STRONG_ETAG = re.compile(r'"[!#-~]{1,128}"', re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_RELEVANT = frozenset({
    "content-encoding", "content-length", "content-range", "content-type",
    "etag", "transfer-encoding",
})
_MAX_ARTIFACT_SIZE = (1 << 63) - 1


def decide_resume(
    *,
    expected_size: int,
    expected_sha256: str,
    verified_offset: int,
    strong_etag: str,
    status: int,
    headers: list[tuple[str, str]] | tuple[tuple[str, str], ...],
) -> ResumeDecision:
    """Classify a single, identity-encoded suffix request with no redirects.

    Supply raw header pairs (before duplicate fields are combined or lost).
    A matching HTTP 200 means discard that response and start fresh, never
    append. Offset zero and complete partials are not handled here. This
    helper deliberately rejects ambiguous, encoded or unsupported responses.
    """
    reject = ResumeDecision.REJECT
    if (
        type(expected_size) is not int
        or type(verified_offset) is not int
        or not 0 < verified_offset < expected_size <= _MAX_ARTIFACT_SIZE
        or not isinstance(expected_sha256, str)
        or not _SHA256.fullmatch(expected_sha256)
        or not isinstance(strong_etag, str)
        or not _STRONG_ETAG.fullmatch(strong_etag)
        or type(status) is not int
        or status not in (200, 206)
        or not isinstance(headers, (list, tuple))
        or len(headers) > 64
    ):
        return reject

    observed: dict[str, str] = {}
    for pair in headers:
        if not isinstance(pair, tuple) or len(pair) != 2:
            return reject
        name, value = pair
        if (
            not isinstance(name, str)
            or not _HEADER_NAME.fullmatch(name)
            or not isinstance(value, str)
            or len(value) > 512
            or any(ord(ch) == 127 or (ord(ch) < 32 and ch != "\t") for ch in value)
        ):
            return reject
        key = name.lower()
        if key in _RELEVANT:
            if key in observed:
                return reject
            observed[key] = value.strip(" \t")

    if (
        observed.get("etag") != strong_etag
        or "transfer-encoding" in observed
        or observed.get("content-encoding", "identity").lower() != "identity"
        or observed.get("content-type", "application/octet-stream").lower()
        not in ("application/octet-stream", "application/json")
    ):
        return reject

    if status == 200:
        if "content-range" in observed or observed.get("content-length") != str(expected_size):
            return reject
        return ResumeDecision.RESTART_FROM_ZERO

    suffix = f"bytes {verified_offset}-{expected_size - 1}/{expected_size}"
    if (
        observed.get("content-range") != suffix
        or observed.get("content-length") != str(expected_size - verified_offset)
    ):
        return reject
    return ResumeDecision.APPEND_EXACT_SUFFIX
