"""Synthetic, bit-for-bit checks for the strictly bounded portable peak search."""
import math
import struct
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

from studio_core.audio import mix_math, offline_synth
from studio_core.audio.peak_bounds import _TILE
from tests.parallel_suite import load_tests


def _full_fir(stereo):
    y = signal.upfirdn(offline_synth._PEAK_FIR, np.ascontiguousarray(stereo.T), up=4, axis=-1)
    y = y[:, 40:40+4*len(stereo)]
    return max(float(y.max()), -float(y.min()))


def _bits(x):
    return struct.pack("!d", x)


class ExactPeakBounds(unittest.TestCase):
    def test_pruned_scan_matches_unpruned_across_seams_and_rails(self):
        n = 37*_TILE + 35
        i = np.arange(n, dtype=np.float64)
        audio = np.column_stack((.07*np.sin(i*.07), .055*np.cos(i*.115)))
        # Finite IEEE rails; include attacks that span a block, legacy block,
        # and terminal zero-padding. The winning inter-sample peak exceeds 1.
        audio[0,1] = 1.
        audio[_TILE-2:_TILE+2,0] = (-.66, 1., 1., -.49)
        audio[8*_TILE-2:8*_TILE+2,1] = (.39, -1., -1., .62)
        audio[-2:,0] = (1., -.5)
        source_bits = audio.tobytes()
        expected = _full_fir(audio)
        self.assertGreater(expected, 1.)
        with patch.object(mix_math, "_library", return_value=None), patch.object(
                offline_synth.signal, "upfirdn", wraps=signal.upfirdn) as fir:
            result = offline_synth.true_peak_4x(audio)
        self.assertEqual(_bits(result), _bits(expected))
        self.assertEqual(audio.tobytes(), source_bits)
        self.assertGreater(len(fir.call_args_list), 0)
        self.assertLess(len(fir.call_args_list), 37)
        self.assertTrue(all(call.args[1].shape[-1] <= _TILE + 20 for call in fir.call_args_list))
        # F-contiguous master input exercises the same tap/phase calculations.
        with patch.object(mix_math, "_library", return_value=None):
            self.assertEqual(_bits(offline_synth.true_peak_4x(np.asfortranarray(audio))), _bits(expected))

    def test_dense_silence_nonfinite_and_out_of_domain_use_legacy(self):
        n = 33*_TILE + 7
        dense = np.tile(np.array([[.93, -.86], [-.74, .81]]), (n//2+1, 1))[:n].copy()
        rails = dense.copy()
        rails[42,0] = -1.01
        nonfinite = dense.copy()
        nonfinite[2,0] = np.nan
        tiny = np.full_like(dense, 5e-324)
        zero = np.full_like(dense, -0.0)
        with patch.object(mix_math, "_library", return_value=None):
            for title, audio in (("dense", dense), ("out-of-domain", rails), ("nonfinite", nonfinite),
                                 ("subnormal", tiny), ("signed zero", zero), ("float32", dense.astype(np.float32))):
                with self.subTest(title=title):
                    with patch.object(offline_synth, "bounded_peak", return_value=None):
                        expected = offline_synth.true_peak_4x(audio)
                    with patch.object(offline_synth.signal, "upfirdn", wraps=signal.upfirdn) as fir:
                        result = offline_synth.true_peak_4x(audio)
                    if math.isnan(expected):
                        self.assertTrue(math.isnan(result))
                    else:
                        self.assertEqual(_bits(result), _bits(expected))
                    self.assertTrue(any(call.args[1].shape[call.kwargs["axis"]] >= 131072 for call in fir.call_args_list))

    def test_grouped_multitile_extrema_agree_exactly(self):
        rng = np.random.default_rng(71087)
        audio = rng.uniform(-.17, .17, (39*_TILE + 19, 2))
        for tile in (2, 5, 9, 12, 19, 23, 27, 39):
            i = tile*_TILE
            audio[i-3:i+2,tile%2] = rng.choice(np.array([-.95, -.83, .61, .91]), size=5)
        expected = _full_fir(audio)
        with patch.object(mix_math, "_library", return_value=None), patch.object(
                offline_synth.signal, "upfirdn", wraps=signal.upfirdn) as fir:
            self.assertEqual(_bits(offline_synth.true_peak_4x(audio)), _bits(expected))
        self.assertGreater(len(fir.call_args_list), 4)
        self.assertTrue(all(call.args[1].shape[-1] <= _TILE + 20 for call in fir.call_args_list))
