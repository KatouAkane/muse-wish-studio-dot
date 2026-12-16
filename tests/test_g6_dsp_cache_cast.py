"""Exact mixing invariants at the restored dry-buffer/DSP cache seam."""
from collections import OrderedDict
import unittest
from unittest.mock import patch

import numpy as np

from studio_core.audio import remix
from studio_core.audio.offline_synth import encode_stereo_wav, render_blueprint_stems_and_master
from studio_core.models import SectionSpec, TrackMixSpec, WishBlueprint


class DspCacheCastTest(unittest.TestCase):
    def test_only_cache_misses_widen_owned_dry_inputs(self):
        rate = 8000
        frames = 14800  # One 6/8 bar at 120 quarter BPM plus the usual 350-ms tail.
        names = ("vocal", "chords", "bass", "drums", "arp")
        hits = ("chords", "bass", "drums")
        bp = WishBlueprint(
            title="DSP cache witness", wish_text="", bpm=120, time_sig="6/8",
            ambience_texture="none", sections=[SectionSpec(id="test", kind="Verse", label="Test", bars=1)],
            tracks_mix=[TrackMixSpec(name, name, "retro_linn" if name == "drums" else "rhodes_ep",
                                    reverb_send=0) for name in names],
        )
        angle = np.arange(frames) * (2 * np.pi * 97 / rate)
        dry = {name: np.column_stack((.08 * np.sin((i + 1) * angle),
                                     .05 * np.cos((i + 2) * angle))).astype(np.float32)
               for i, name in enumerate(names)}
        dry["arp"].fill(0)
        dry_bytes = {name: buf.tobytes() for name, buf in dry.items()}
        case = self
        digest = "9" * 64

        class Float32Probe(np.ndarray):
            def __array_finalize__(self, source):
                self.events = getattr(source, "events", None)

            def astype(self, dtype, *args, **kwargs):
                if self.ndim == 2 and self.events is not None and np.dtype(dtype) == np.dtype(np.float64):
                    self.events.append("cast")
                return np.asarray(self).astype(dtype, *args, **kwargs)

        class RestoreFixture(remix.DryCache):
            def __init__(self, namespace):
                super().__init__(None, bp, rate, .04, False)
                self.digest, self.hit = namespace, True
                self.events = {name: [] for name in names}

            def restore(self, ordered_names, count):
                case.assertEqual(tuple(ordered_names), names)
                case.assertEqual(count, frames)
                events = self.events

                class DryBuffers(dict):
                    def pop(self, name):
                        events[name].append("pop")
                        return super().pop(name)

                buffers = DryBuffers()
                for name, buf in dry.items():
                    probe = buf.view(Float32Probe)
                    probe.events = events[name]
                    buffers[name] = probe
                return buffers, [200, 2000]

            def channel(self, spec, process):
                self.events[spec.name].append("lookup")
                return super().channel(spec, process)

        def render(cache):
            return render_blueprint_stems_and_master(bp, sample_rate=rate, cache=cache)

        with patch.object(remix, "_fx", OrderedDict()):
            render(RestoreFixture(digest))
            keys = {name: (digest, name, *remix._effects(spec, bp))
                    for name, spec in zip(names, bp.tracks_mix, strict=True)}
            retained = {name: remix._fx[keys[name]] for name in hits}
            retained_bytes = {name: buf.tobytes() for name, buf in retained.items()}
            self.assertTrue(all(not buf.flags.writeable for buf in retained.values()))
            # Model a cold edited channel plus a silent miss with real retained neighbors.
            for name in ("vocal", "arp"):
                del remix._fx[keys[name]]
            bp.tracks_mix[1].gain_db = -6
            bp.automation_lanes["chords"] = {"volume": [
                {"beat": 0, "value": .5}, {"beat": 3, "value": 1.0},
            ]}
            uncached = RestoreFixture(None)
            reference = render(uncached)
            mixed = RestoreFixture(digest)
            actual = render(mixed)
            self.assertEqual(tuple(actual["stems"]), names)
            self.assertEqual(tuple(reference["stems"]), names)
            for name in names:
                self.assertEqual(uncached.events[name], ["pop", "lookup", "cast"], name)
                sequence = ["pop", "lookup"] if name in hits else ["pop", "lookup", "cast"]
                self.assertEqual(mixed.events[name], sequence, name)
            for name in ("master", *names):
                a = actual["master"] if name == "master" else actual["stems"][name]
                b = reference["master"] if name == "master" else reference["stems"][name]
                self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), name)
                self.assertEqual(a.tobytes(), b.tobytes(), name)
                self.assertEqual(encode_stereo_wav(a, rate), encode_stereo_wav(b, rate), name)
                if name != "master":
                    self.assertFalse(np.shares_memory(a, dry[name]), name)
                if name in retained:
                    self.assertFalse(np.shares_memory(a, retained[name]), name)
                    a[0, 0] = .8125
                    self.assertEqual(retained[name].tobytes(), retained_bytes[name], name)
            self.assertEqual({name: buf.tobytes() for name, buf in dry.items()}, dry_bytes)
