"""Conservative bounds for exact portable 4x true-peak search; no audio is cached."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Callable

import numpy as np

_TILE = 16384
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
    needed = []
    for pos, start, stop, mag in tiles:
        if pos == seed or mag * _L1 + _MARGIN <= best:
            continue
        if mag * _DC + _MARGIN < best:
            block = stereo[start:stop]
            d = np.subtract(block[1:], block[:-1], out=differences[:stop-start-1])
            slope = max(float(d.max()), -float(d.min()))
            if start == 0:
                slope = max(slope, abs(float(block[0,0])), abs(float(block[0,1])))
            if stop == n:
                slope = max(slope, abs(float(block[-1,0])), abs(float(block[-1,1])))
            if mag * _DC + slope * _SLOPE + _MARGIN <= best:
                continue
        needed.append(pos)
        if len(needed) + 1 > 3 * len(tiles) // 5:
            # Loud/dense files get the original large FIR tiles rather than
            # paying for many small SciPy invocations with little to prune.
            return None

    def scan(group: list[int]) -> float:
        return max(exact_tile(pos, _TILE) for pos in group)

    if not needed:
        return best
    if len(needed) <= 4:
        return max(best, scan(needed))
    group_size = max(2, min(8, (len(needed) + 3) // 4))
    groups = [needed[i:i+group_size] for i in range(0, len(needed), group_size)]
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="peak") as pool:
        return max(best, *pool.map(scan, groups))
