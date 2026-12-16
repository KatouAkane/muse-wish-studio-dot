"""Bit identity and bounded residency for the optional owned chord DSP prefix."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from studio_core.audio import mix_math, remix, studio_fx, _dry_owner_edit
from studio_core.dry_ownership import DryLeaf
from studio_core.models import TrackMixSpec


RATE = 16000
FRAMES = 8209
OWNER = "gen_20261216_170000_aaaaaaaa"
PROJECT = ("synth-instance", (1, "project-directory"), (1, "audio-directory"))
DIGEST = "a" * 64


def bits(x):
    return np.ascontiguousarray(x).view(np.uint64)


class OwnedChordPrefixTest(unittest.TestCase):
    def setUp(self):
        self.bp = SimpleNamespace(
            game_loop_mode=False, vocal_gender="female", bpm=120,
            automation_lanes={"chords": {
                "filter_cutoff": [{"beat": 0, "value": 620}, {"beat": .69, "value": 6500}],
                "reverb_send": [{"beat": 0, "value": .11}, {"beat": .57, "value": .48}],
            }},
        )
        self.spec = TrackMixSpec(name="chords", role="chords", label="Chords", instrument="rhodes_ep",
                                 eq_low_db=1.3, eq_mid_db=-.5, eq_high_db=.7, comp_amount=.47,
                                 vocal_pocket_duck=.38, reverb_send=.27, reverb_predelay_ms=7,
                                 sidechain_duck=.43)
        self.source = remix._OwnedChordInput(PROJECT, DryLeaf(OWNER, "chords.wav", DIGEST), RATE, FRAMES)
        self.dry = remix.DryCache(None, self.bp, RATE, 0, False)
        self.dry._owned_chord = self.source
        frames = np.arange(FRAMES, dtype=np.float64)
        self.raw = np.column_stack((.39*np.sin(frames*.51), .23*np.cos(frames*.24)))
        self.raw[277:327, :] = -0.0
        self.raw[-71:-18, :] = 1e-266
        self.a = np.interp(frames, [0, 201, 819, 5111, FRAMES-1], [0, .2, .02, .05, 0])
        self.b = np.interp(frames, [0, 278, 280, 6157, FRAMES-1], [.12, 0, .1, 0, .08])
        self.kicks = [5, 777, 5311]
        for target, name, val in ((remix, "_fx", OrderedDict()), (remix, "_chord_prefix", None),
                                  (mix_math, "_library", lambda: None), (remix, "_library", lambda: None),
                                  (studio_fx, "_library", lambda: None)):
            self.enterContext(patch.object(target, name, val))

    def access(self, *, raw=None, spec=None, envelope=None):
        return self.dry._chord_prefix_for(
            self.raw if raw is None else raw, self.spec if spec is None else spec,
            self.a if envelope is None else envelope,
        )

    def render(self, envelope, lookup=None):
        return studio_fx.process_strip(self.raw, RATE, self.spec, self.kicks, envelope,
                                       self.bp, chord_prefix=lookup)

    def test_full_prefix_is_exact_across_changed_envelope_and_owns_no_mutable_suffix(self):
        raw_before = bits(self.raw).copy()
        expected_a = self.render(self.a)
        expected_b = self.render(self.b)
        self.assertNotEqual(bits(expected_a).tobytes(), bits(expected_b).tobytes())
        access = self.access()
        self.assertIsNotNone(access)
        np.testing.assert_array_equal(bits(self.render(self.a, access)), bits(expected_a))
        key, saved = remix._chord_prefix
        self.assertEqual(key.source, self.source)
        self.assertIsNotNone(saved.channel)
        self.assertIsNotNone(saved.band)
        self.assertTrue(all(not x.flags.writeable and not np.shares_memory(x, self.raw)
                            for x in (saved.channel, saved.band)))
        before = tuple(bits(x).copy() for x in (saved.channel, saved.band))
        with (patch.object(studio_fx, "_pre_pocket_strip", side_effect=AssertionError("recomputed pre-strip")),
              patch.object(studio_fx, "_chord_band", side_effect=AssertionError("recomputed band"))):
            actual = self.render(self.b, self.access(envelope=self.b))
        np.testing.assert_array_equal(bits(actual), bits(expected_b))
        actual.fill(0)
        for original, immutable in zip(before, (saved.channel, saved.band), strict=True):
            np.testing.assert_array_equal(original, bits(immutable))
        np.testing.assert_array_equal(raw_before, bits(self.raw))

    def test_bound_reclaims_optional_band_and_channel_before_changing_old_cache(self):
        unit = self.raw.nbytes
        expected = self.render(self.b)
        shared = np.zeros_like(self.raw)
        with patch.object(remix, "_MAX_FX_BYTES", 3 * unit):
            remix._remember(("old", "bass"), shared)
            remix._remember(("current", "bass"), shared)
            self.render(self.a, self.access())
            self.assertEqual(remix._chord_prefix[1].nbytes, 2 * unit)
            self.assertEqual(list(remix._fx), [("old", "bass"), ("current", "bass")])
            remix._remember(("current", "arp"), np.zeros_like(self.raw))
            self.assertIsNone(remix._chord_prefix[1].band)
            self.assertEqual(remix._chord_prefix[1].nbytes, unit)
            with patch.object(studio_fx, "_pre_pocket_strip", side_effect=AssertionError("lost retained pre-strip")):
                np.testing.assert_array_equal(bits(self.render(self.b, self.access(envelope=self.b))), bits(expected))
            remix._remember(("current", "drums"), np.zeros_like(self.raw))
            self.assertIsNone(remix._chord_prefix)
            self.assertEqual(list(remix._fx), [("current", "bass"), ("current", "arp"), ("current", "drums")])
            self.assertIs(remix._fx[("current", "bass")], shared)

    def test_key_and_fallback_require_canonical_portable_current_source(self):
        self.render(self.a, self.access())
        mutations = (
            (replace(self.source, project=("new-instance", *PROJECT[1:])), self.spec, self.raw, RATE),
            (replace(self.source, leaf=replace(self.source.leaf, sha256="b"*64)), self.spec, self.raw, RATE),
            (replace(self.source, rate=22050), self.spec, self.raw, 22050),
            (replace(self.source, frames=FRAMES-1), self.spec, self.raw[:-1], RATE),
            (self.source, replace(self.spec, eq_mid_db=.5), self.raw, RATE),
            (self.source, replace(self.spec, comp_amount=.19), self.raw, RATE),
            (self.source, replace(self.spec, vocal_pocket_duck=.42), self.raw, RATE),
        )
        class Miss(Exception):
            pass
        def must_build():
            raise Miss
        for source, spec, raw, rate in mutations:
            self.dry._owned_chord, self.dry.rate = source, rate
            with self.subTest(source=source, spec=spec):
                lookup = self.access(raw=raw, spec=spec, envelope=self.a[:len(raw)])
                self.assertIsNotNone(lookup)
                with self.assertRaises(Miss):
                    lookup(must_build)
        self.dry._owned_chord, self.dry.rate = self.source, RATE
        for invalid in (replace(self.spec, role="arp"), replace(self.spec, name="custom"),
                        replace(self.spec, vocal_pocket_duck=0)):
            self.assertIsNone(self.access(spec=invalid))
        self.assertIsNone(self.access(raw=np.asfortranarray(self.raw)))
        with patch.object(remix, "_library", return_value=object()):
            self.assertIsNone(self.access())
        self.bp.game_loop_mode = True
        self.assertIsNone(self.access())
        self.bp.game_loop_mode = False
        self.bp.vocal_gender = "instrumental"
        self.assertIsNone(self.access())
        self.bp.vocal_gender = "female"
        self.dry._owned_chord = None
        self.assertIsNone(self.access())

    def test_optional_identity_is_only_exposed_inside_verified_vocal_snapshot(self):
        cred = {"engine_mode": "symbolic_whitebox", "generation_id": OWNER, "dry_digest": DIGEST}
        current = SimpleNamespace(instance_id=PROJECT[0], _directory_identity=PROJECT[1], revision=3,
                                  render_manifests={"audio": cred})
        audio = SimpleNamespace(identity=PROJECT[2])

        @contextmanager
        def pinned():
            yield current, audio

        dry_proof = _dry_owner_edit.DryEditSource("vocal", 3, OWNER, DIGEST)
        run = _dry_owner_edit.DryOwnerRun(pinned, dry_proof)
        with patch.object(_dry_owner_edit, "read_active_index", return_value=self.source.leaf):
            with run.verified_source(cred, {"chords"}) as (seen, index):
                self.assertIs(seen, audio)
                self.assertIs(index, self.source.leaf)
                self.assertEqual(run._chord_cache_project, PROJECT)
            self.assertIsNone(run._chord_cache_project)
            unrelated = _dry_owner_edit.DryOwnerRun(pinned, replace(dry_proof, track="chords"))
            with unrelated.verified_source(cred, {"chords"}):
                self.assertIsNone(unrelated._chord_cache_project)
            current.revision += 1
            with self.assertRaisesRegex(ValueError, "Dry edit source changed"):
                with run.verified_source(cred, {"chords"}):
                    self.fail("stale snapshot authorized")
            self.assertIsNone(run._chord_cache_project)


if __name__ == "__main__":
    unittest.main()
