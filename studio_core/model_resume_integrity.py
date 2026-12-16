"""Bounded, offline byte identity witness for a proposed model resume.

There is no transport, storage, publishing or installation here. Source and
partial identity, actual timeout and cancellation, and any publication belong
to a separately reviewed adapter. Prefix SHA-256 must be independently pinned.
"""

from collections.abc import Callable, Iterable
from enum import Enum
import hashlib
from hmac import compare_digest
import re

from .model_resume_protocol import ResumeDecision, decide_resume


class StreamVerdict(Enum):
    MATCHED_PINNED_BYTES = "matched_pinned_bytes"
    REJECT = "reject"
    CANCELLED = "cancelled"


# Lab bounds, not a catalogue or deployment policy.
_MAX_SIZE = 16 << 30
_MAX_CHUNK = 1 << 20
_MAX_CHUNKS = 131_072
_PIN = re.compile(r"[0-9a-f]{64}", re.ASCII)


class _Cancelled(Exception):
    pass


def _read_exact(
    chunks: Iterable[bytes],
    remaining: int,
    budget: int,
    update: Callable[[bytes], None],
    checkpoint: Callable[[], None],
) -> int:
    checkpoint()
    source = iter(chunks)
    while True:
        checkpoint()
        try:
            chunk = next(source)
        except StopIteration:
            checkpoint()
            if remaining:
                raise ValueError("short byte stream")
            return budget
        checkpoint()
        if type(chunk) is not bytes or not budget:
            raise ValueError("unsupported chunk or exhausted chunk budget")
        size = len(chunk)
        if not 0 < size <= min(_MAX_CHUNK, remaining):
            raise ValueError("empty, oversized or extra chunk")
        update(chunk)
        remaining -= size
        budget -= 1
        del chunk


def verify_resume_stream(
    *,
    expected_size: int,
    expected_sha256: str,
    verified_offset: int,
    pinned_prefix_sha256: str,
    strong_etag: str,
    status: int,
    headers: list[tuple[str, str]] | tuple[tuple[str, str], ...],
    prefix_chunks: Iterable[bytes],
    suffix_chunks: Iterable[bytes],
    is_cancelled: Callable[[], bool] | None = None,
) -> StreamVerdict:
    """Compare consumed bytes, not a saved hash context, to both pinned digests.

    Only immutable byte chunks are accepted. Iterators must yield promptly;
    this function cannot impose a wall-clock deadline on a blocked iterator.
    A match is evidence only, not permission to publish or write any artifact.
    """
    def checkpoint() -> None:
        if is_cancelled is None:
            return
        result = is_cancelled()
        if type(result) is not bool:
            raise ValueError("invalid cancellation result")
        if result:
            raise _Cancelled

    try:
        if (
            type(expected_size) is not int
            or not 0 < expected_size <= _MAX_SIZE
            or not isinstance(pinned_prefix_sha256, str)
            or not _PIN.fullmatch(pinned_prefix_sha256)
            or decide_resume(
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                verified_offset=verified_offset,
                strong_etag=strong_etag,
                status=status,
                headers=headers,
            ) is not ResumeDecision.APPEND_EXACT_SUFFIX
        ):
            return StreamVerdict.REJECT

        digest = hashlib.sha256()
        budget = _read_exact(prefix_chunks, verified_offset, _MAX_CHUNKS, digest.update, checkpoint)
        if not compare_digest(digest.hexdigest(), pinned_prefix_sha256):
            return StreamVerdict.REJECT
        _read_exact(suffix_chunks, expected_size - verified_offset, budget, digest.update, checkpoint)
        if not compare_digest(digest.hexdigest(), expected_sha256):
            return StreamVerdict.REJECT
        checkpoint()
        return StreamVerdict.MATCHED_PINNED_BYTES
    except _Cancelled:
        return StreamVerdict.CANCELLED
    except Exception:
        # No failed or cancelled stream can return success; no payload/error details leave the witness.
        return StreamVerdict.REJECT
