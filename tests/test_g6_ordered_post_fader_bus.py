"""G6 post-fader bus witness: exact sample bits before unchanged master DSP."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from studio_core.audio.offline_synth import _BAKED_BUS_TILE_FRAMES, _sum_post_fader_bus


def _spec(*, mute=False, solo=False):
    return SimpleNamespace(mute=mute, solo=solo)


def _prior(ambience, tracks, specs):
    """Literal accepted 69472658 mixer; order and its solo+mute behavior are deliberate."""
    out = ambience.copy()
    any_solo = any(spec.solo for spec in specs.values())
    for name, source in tracks.items():
        trait = specs[name]
        if (trait.solo if any_solo else not trait.mute):
            out += source
    return out


class G6OrderedPostFaderBusTest(unittest.TestCase):
    def assertSameBits(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_boundaries_order_negative_zero_subnormals_and_pcm_edges(self):
        step = _BAKED_BUS_TILE_FRAMES
        rng = np.random.default_rng(68419)
        for n in (0, 1, step-1, step, step+1, 2*step-1, 2*step, 2*step+7):
            with self.subTest(length=n):
                bed = rng.standard_normal((n,2))*.01
                channels = {name:rng.standard_normal((n,2))*.15 for name in ("a", "b", "quiet")}
                specs = {name:_spec() for name in channels}
                for i in {0,step-1,step,2*step-1,2*step,n-1}:
                    if 0 <= i < n:
                        # Exact left association, including a case where regrouping loses .5.
                        bed[i] = [-0., 2.**49]
                        channels["a"][i] = [-0., -2.**49]
                        channels["b"][i] = [-0., .5]
                        channels["quiet"][i] = [-0., np.nextafter(0.,1.)]
                if n > 11:
                    # Quiet nonzero tails + one LSB either side of the PCM rail.
                    bed[8:12] = [[0.,-0.], [0.,0.], [.999969482421875,-1.], [1.,-.999969482421875]]
                    channels["a"][8:12] = [[np.nextafter(0.,1.),-np.nextafter(0.,1.)],
                                            [2.**-1022,-2.**-1022],
                                            [2.**-54,-2.**-54], [-2.**-54,2.**-54]]
                    for name in ("b","quiet"):
                        channels[name][8:12] = 0.
                original = [x.copy() for x in (bed,*channels.values())]
                for source in (bed,*channels.values()):
                    source.flags.writeable = False
                actual = _sum_post_fader_bus(bed,channels,specs)
                self.assertSameBits(actual,_prior(bed,channels,specs))
                self.assertTrue(actual.flags.writeable)
                self.assertFalse(np.shares_memory(actual,bed))
                for source, frozen in zip((bed,*channels.values()),original):
                    self.assertSameBits(source,frozen)

    def test_legacy_solo_overrides_own_mute_and_stereo_order(self):
        size = _BAKED_BUS_TILE_FRAMES + 7
        bed = np.tile(np.array([-.25, .125]), (size,1))
        by_name = {n:np.tile(np.array(v), (size,1)) for n,v in
                   (("a", (1.,-2.)), ("b", (4.,-7.)), ("c", (8.,-9.)), ("d", (2.,.5)))}
        variants = [
            {"a":_spec(), "b":_spec(mute=True), "c":_spec(), "d":_spec()},
            {"a":_spec(mute=True,solo=True), "b":_spec(), "c":_spec(solo=True), "d":_spec(mute=True)},
            {n:_spec(mute=True) for n in by_name},
            {"a":_spec(solo=True), "b":_spec(), "c":_spec(), "d":_spec()},
        ]
        for specs in variants:
            with self.subTest(flags=[(x.mute,x.solo) for x in specs.values()]):
                self.assertSameBits(_sum_post_fader_bus(bed,by_name,specs),_prior(bed,by_name,specs))

    def test_non_contiguous_and_floating_exception_fallback(self):
        n = _BAKED_BUS_TILE_FRAMES + 3
        bases = np.linspace(-1,1,4*n).reshape(n,4)
        bed = bases[:,::2]
        tracks = {"a":bases[::-1,1::2], "b":bases[:,2:4]}
        specs = {name:_spec() for name in tracks}
        self.assertSameBits(_sum_post_fader_bus(bed,tracks,specs),_prior(bed,tracks,specs))
        huge = np.finfo(np.float64).max
        bed = np.full((n,2),huge)
        tracks = {"a":np.full((n,2),huge), "b":np.full((n,2),-huge)}
        with np.errstate(over="raise"):
            with self.assertRaises(FloatingPointError):
                _sum_post_fader_bus(bed,tracks,specs)
        with np.errstate(over="ignore",invalid="ignore"):
            self.assertFalse(np.isfinite(_sum_post_fader_bus(bed,tracks,specs)).any())
