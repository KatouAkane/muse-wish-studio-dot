"""Synthetic, bit-exact tests of the second-level bounded FIR schedule."""
import struct
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

from studio_core.audio import mix_math, offline_synth, peak_bounds
from tests.parallel_suite import load_tests


def _full_bits(samples):
    y = signal.upfirdn(offline_synth._PEAK_FIR, np.ascontiguousarray(samples.T), up=4, axis=-1)
    y = y[:, 40:40 + 4 * len(samples)]
    return struct.pack("!d", max(float(y.max()), -float(y.min())))


class FinePeakBounds(unittest.TestCase):
    def test_refined_fir_matches_both_coarse_and_full_at_all_relevant_seams(self):
        base, fine = peak_bounds._TILE, peak_bounds._REFINE
        n = 49 * base + 31
        audio = np.zeros((n, 2), dtype=np.float64)
        audio[0, 1] = .69
        audio[base - 2:base + 2, 0] = (-.66, 1., 1., -.49)
        for i, chunk in enumerate(range(2, 42, 2)):
            edge = chunk * base + (1 + i % 3) * fine
            audio[edge - 1:edge + 1, i % 2] = (.67, -.67)
        audio[8 * base - 1:8 * base + 1, 1] = (.67, -.67)
        audio[-2:, 0] = (.68, -.66)
        expected = _full_bits(audio)
        self.assertGreater(struct.unpack("!d", expected)[0], 1.)
        fir_func = signal.upfirdn
        with patch.object(mix_math, "_library", return_value=None):
            with patch.object(peak_bounds, "_REFINE_MIN_TILES", 1000), patch.object(
                    offline_synth.signal, "upfirdn", wraps=fir_func) as coarse:
                baseline = struct.pack("!d", offline_synth.true_peak_4x(audio))
            with patch.object(offline_synth.signal, "upfirdn", wraps=fir_func) as refined:
                actual = struct.pack("!d", offline_synth.true_peak_4x(audio))
            self.assertEqual(actual, expected)
            self.assertEqual(actual, baseline)
            coarse_lengths = [call.args[1].shape[-1] for call in coarse.call_args_list]
            fine_lengths = [call.args[1].shape[-1] for call in refined.call_args_list]
            self.assertGreaterEqual(len(coarse_lengths), 17)
            self.assertTrue(any(fine <= size <= 2 * fine + 20 for size in fine_lengths))
            self.assertLess(4 * sum(fine_lengths), 3 * sum(coarse_lengths))
            self.assertEqual(struct.pack("!d", offline_synth.true_peak_4x(np.asfortranarray(audio))), expected)
            # Reversing the stereo axis exchanges the exact two independent lanes.
            self.assertEqual(struct.pack("!d", offline_synth.true_peak_4x(audio[:, ::-1])), expected)

    def test_dense_and_invalid_inputs_retain_legacy_dispatch(self):
        n = 33 * peak_bounds._TILE + 7
        tone = np.tile(np.array([[.93, -.86], [-.74, .81]]), (n//2 + 1, 1))[:n].copy()
        invalid = tone.copy()
        invalid[n//2, 1] = np.inf
        for samples, seed_calls in ((tone, 1), (invalid, 0)):
            with self.subTest(finite=bool(np.isfinite(samples).all())):
                calls = []
                def sentinel(pos, length):
                    calls.append((pos, length))
                    return 1.0
                self.assertIsNone(peak_bounds.bounded_peak(samples, offline_synth._PEAK_FIR, sentinel))
                self.assertEqual(len(calls), seed_calls)
