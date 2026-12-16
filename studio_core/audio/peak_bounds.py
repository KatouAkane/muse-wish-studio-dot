"""Conservative bounds for exact portable 4x true-peak search; no audio is cached."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable

import numpy as np

_TILE = 16384
_REFINE = 4096
_REFINE_MIN_TILES = 16
_CONTEXT = 10
_DC, _SLOPE, _L1 = 1.001, 1.121, 2.242
# Absolute headroom for this bounded domain (float64 |x| <= 1 and <=21 taps):
# the FIR's <=42 rounded multiply/add operations contribute <2^-45;
# differencing, coefficient-bound checks, evaluation of the bound and
# gradual underflow are all included. In particular this is not a dB tolerance.
_MARGIN = 2.0 ** -40


@lru_cache(maxsize=4)
def _caps_hold(fir: tuple[float, ...]) -> bool:
    if len(fir) != 81 or not all(math.isfinite(w) and abs(w) <= _L1 for w in fir):
        return False
    for p in range(4):
        weights = fir[p::4]
        if math.fsum(map(abs, weights)) >= _L1 - _MARGIN:
            return False
        # If x[a] is the largest-weight tap's sample, write each other x[j]
        # as x[a] plus/minus the intervening adjacent differences. The sum
        # of absolute prefix/suffix weights bounds the difference term.
        a = max(range(len(weights)), key=lambda i: abs(weights[i]))
        sums = [math.fsum(weights[:i+1] if i < a else weights[i+1:])
                for i in range(len(weights) - 1)]
        if (abs(math.fsum(weights)) >= _DC - _MARGIN
                or math.fsum(map(abs, sums)) >= _SLOPE - _MARGIN):
            return False
    return True


def bounded_peak(stereo: np.ndarray, fir: np.ndarray,
                 exact_tile: Callable[[int, int], float]) -> float | None:
    """Return the same maximum as the full FIR, or None to use the original scan."""
    if (type(stereo) is not np.ndarray or stereo.ndim != 2 or stereo.shape[1] != 2
            or stereo.dtype != np.float64 or not 524288 <= len(stereo) <= 6000000
            or not _caps_hold(tuple(map(float, fir)))):
        return None

    n = len(stereo)
    tiles = []
    for pos in range(0, n, _TILE):
        start = max(0, pos - _CONTEXT)
        stop = min(n, pos + _TILE + _CONTEXT)
        block = stereo[start:stop]
        hi, lo = float(block.max()), float(block.min())
        if not (math.isfinite(hi) and math.isfinite(lo) and -1.0 <= lo <= hi <= 1.0):
            return None
        tiles.append((pos, start, stop, max(abs(hi), abs(lo))))

    seed = max(tiles, key=lambda t: t[3])[0]
    best = exact_tile(seed, _TILE)
    if not math.isfinite(best) or best <= _MARGIN:
        # Preserve the legacy order and signed zero for silence/tiny samples.
        return None

    differences = np.empty((_TILE + 2 * _CONTEXT - 1, 2), dtype=np.float64)
    def can_skip(start: int, stop: int, mag: float) -> bool:
        if mag * _L1 + _MARGIN <= best:
            return True
        if mag * _DC + _MARGIN >= best:
            return False
        block = stereo[start:stop]
        d = np.subtract(block[1:], block[:-1], out=differences[:stop-start-1])
        slope = max(float(d.max()), -float(d.min()))
        if start == 0:
            slope = max(slope, abs(float(block[0,0])), abs(float(block[0,1])))
        if stop == n:
            slope = max(slope, abs(float(block[-1,0])), abs(float(block[-1,1])))
        return mag * _DC + slope * _SLOPE + _MARGIN <= best

    coarse: list[tuple[int, int]] = []
    for pos, start, stop, mag in tiles:
        if pos == seed or can_skip(start, stop, mag):
            continue
        coarse.append((pos, min(_TILE, n - pos)))
        if len(coarse) + 1 > 3 * len(tiles) // 5:
            # Don't change the accepted dense/out-of-domain fallback.
            return None
    if not coarse:
        return best

    spans = coarse
    if len(coarse) >= _REFINE_MIN_TILES:
        # Most of a coarse tile can be quiet despite a short attack around
        # its maximum. Apply the very same proof to disjoint output spans;
        # each bound independently sees the full 10-frame halo on both sides.
        refined: list[tuple[int, int]] = []
        for pos, length in coarse:
            stop_pos = pos + length
            for left in range(pos, stop_pos, _REFINE):
                right = min(left + _REFINE, stop_pos)
                start, stop = max(0, left - _CONTEXT), min(n, right + _CONTEXT)
                block = stereo[start:stop]  # finite and in-domain from the coarse pass
                mag = max(float(block.max()), -float(block.min()))
                if can_skip(start, stop, mag):
                    continue
                if refined and refined[-1][0] >= pos and refined[-1][0] + refined[-1][1] == left:
                    previous_left, previous_count = refined[-1]
                    refined[-1] = (previous_left, previous_count + right - left)
                else:
                    refined.append((left, right - left))
        # In addition to an estimated per-call cost, require at least 25%
        # fewer evaluated frames. If indecisive, use the original schedule.
        old_frames = sum(length for _, length in coarse)
        new_frames = sum(length for _, length in refined)
        if 4 * (new_frames + 256 * max(0, len(refined) - len(coarse))) <= 3 * old_frames:
            spans = refined
    if not spans:
        return best

    def scan(group: list[tuple[int, int]]) -> float:
        return max(exact_tile(pos, length) for pos, length in group)

    if len(spans) <= 4:
        return max(best, scan(spans))
    group_size = max(2, min(8, (len(spans) + 3) // 4))
    groups = [spans[i:i+group_size] for i in range(0, len(spans), group_size)]
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="peak") as pool:
        return max(best, *pool.map(scan, groups))
