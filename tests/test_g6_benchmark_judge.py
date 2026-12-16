"""Boundaries of the synthetic G6 judge, with no sockets or real project data."""
from contextlib import contextmanager
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import tarfile
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance


judge = script("benchmark_performance_edit")
witness = script("_performance_edit_witness")


def float_riff(stamp, sample=.25, second_peak=False):
    def chunk(kind, data):
        return kind + struct.pack("<I", len(data)) + data
    peak = chunk(b"PEAK", struct.pack("<II fI fI", 1, stamp, sample, 0, sample, 0))
    chunks = chunk(b"fmt ", struct.pack("<HHIIHH", 3, 2, 44100, 352800, 8, 32))
    chunks += peak + (peak if second_peak else b"") + chunk(b"data", struct.pack("<ff", sample, sample))
    payload = b"WAVE" + chunks
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def row(n, *, elapsed=100_000_000, dry_raw="a", wet="wet"):
    return {"phase": n, "plan": str(n), "wet_wav": wet, "wet_pcm": "pcm", "dry_pcm": "float",
            "five_gates": "five", "gates_passed": True, "failed_gate_codes": [], "dry_raw": dry_raw,
            "dry_peak_only_sha": "without-timestamp", "elapsed_ns": elapsed, "runtime": {"seed": "42"},
            "dry_owner_schema": None, "dry_borrowed_tracks": 0, "dry_borrowed_clips": 0,
            "physical_dry_tree_sha256": "physical-bytes-read"}


class TestG6Judge(unittest.TestCase):
    def test_empty_child_roots_and_no_inherited_provider_proxy(self):
        with (tempfile.TemporaryDirectory(prefix="g6-isolation-unit-") as tmp,
              patch.dict(os.environ, {"HOME": "/synthetic-untouched-home", "PYTHONPATH": "/synthetic-user-code",
                                      "OPENAI_API_KEY": "synthetic-not-a-key", "HTTP_PROXY": "synthetic-proxy",
                                      "MUSEWISH_REMOTE_GPU_URL": "synthetic-network-config"}, clear=False)):
            root = Path(tmp).resolve()
            e = judge.private_env(root, child=True)
            for var in ("HOME", "USERPROFILE", "MUSEWISH_MODELS_DIR", "MUSEWISH_GPU_EXCHANGE_DIR",
                        "MUSEWISH_DATA_ROOT", "MUSEWISH_PROJECTS_DIR", "MUSEWISH_CONTROL_DIR"):
                self.assertTrue(Path(e[var]).is_relative_to(root))
            for var in ("HOME", "MUSEWISH_MODELS_DIR", "MUSEWISH_GPU_EXCHANGE_DIR",
                        "MUSEWISH_PROJECTS_DIR", "MUSEWISH_CONTROL_DIR"):
                self.assertEqual(list(Path(e[var]).iterdir()), [])
            self.assertFalse({"OPENAI_API_KEY", "HTTP_PROXY", "PYTHONPATH", "MUSEWISH_REMOTE_GPU_URL"} & e.keys())

    def test_no_ordinary_push_can_be_scored(self):
        with tempfile.TemporaryDirectory(prefix="g6-origin-unit-") as tmp:
            root = Path(tmp).resolve()
            file = root / judge.THIS
            file.parent.mkdir()
            file.write_bytes(b"approved source\n")
            origin = f"https://github.com/{judge.REPO}\n".encode()
            responses = [os.fsencode(root), origin, origin, b"a" * 40, b"approved source\n"]
            with (patch.object(judge, "SOURCE", root), patch.object(judge, "git", side_effect=responses) as g,
                  patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_SERVER_URL": "https://github.com",
                                          "GITHUB_REPOSITORY": judge.REPO, "GITHUB_EVENT_NAME": "push",
                                          "GITHUB_REF": judge.BRANCH, "GITHUB_SHA": "a" * 40,
                                          "GITHUB_WORKSPACE": str(root),
                                          "GITHUB_WORKFLOW": "Dot Gate (muse-wish-studio)"}, clear=True)):
                with self.assertRaisesRegex(judge.JudgeError, "authorized manual"):
                    judge.source_id({}, True)
            self.assertEqual(g.call_count, 5)

    def test_archive_rejects_special_entry_before_extraction(self):
        with tempfile.TemporaryDirectory(prefix="g6-archive-unit-") as tmp:
            root = Path(tmp)
            for name, kind in (("backend/../escape.txt", tarfile.REGTYPE),
                               ("backend/link", tarfile.SYMTYPE), ("backend/link", tarfile.LNKTYPE)):
                with self.subTest(kind=kind, name=name):
                    archive = root / "fixture.tar"
                    with tarfile.open(archive, "w") as out:
                        member = tarfile.TarInfo(name)
                        member.type = kind
                        if kind == tarfile.REGTYPE:
                            member.size = 6
                            out.addfile(member, io.BytesIO(b"unsafe"))
                        else:
                            member.linkname = "../nonexistent-synthetic-name"
                            out.addfile(member)
                    target = root / "source"
                    with self.assertRaisesRegex(judge.JudgeError, "unexpected tracked source"):
                        judge.unpack(archive, target)
                    self.assertEqual(list(target.iterdir()), [])
                    target.rmdir()

    def test_strict_threshold_and_nearest_rank(self):
        values = [row(n, elapsed=379_999_999 + n) for n in range(24)]
        out = judge.elapsed_report(values)
        self.assertEqual((out["strict_under_380ms"], out["p95_ns"], out["samples"]), (1, 380_000_021, 24))
        same = judge.elapsed_report([row(1, elapsed=379_999_999), row(2, elapsed=380_000_001)])
        self.assertEqual(same["median_ms"], 380.0)
        self.assertFalse(same["median_target_met"])
        base = {"median_ns_x2": 200_000_000}
        self.assertTrue(judge.gain_ge_five(base, {"median_ns_x2": 190_000_000}))
        self.assertFalse(judge.gain_ge_five(base, {"median_ns_x2": 190_000_001}))

    def test_peaktime_diagnostic_never_rewrites_raw_or_accepts_other_changes(self):
        a, b = float_riff(1), float_riff(2)
        self.assertNotEqual(witness.sha(a), witness.sha(b))
        self.assertEqual(witness.peak_timestamp_excluded_sha(a), witness.peak_timestamp_excluded_sha(b))
        self.assertNotEqual(witness.peak_timestamp_excluded_sha(a),
                            witness.peak_timestamp_excluded_sha(float_riff(1, .5)))
        with self.assertRaises(witness.ProofError):
            witness.peak_timestamp_excluded_sha(float_riff(1, second_peak=True))
        self.assertEqual(judge.compare_pair(row(1), row(1, dry_raw="different")), "verified_peaktime_only")
        with self.assertRaisesRegex(judge.JudgeError, "wet_wav"):
            judge.compare_pair(row(1), row(1, wet="different"))
        other = {**row(1, dry_raw="different"), "dry_peak_only_sha": "audio-changed"}
        self.assertEqual(judge.compare_pair(row(1), other), "other_internal_container_difference")

    def test_paired_ordinal_balance_and_same_upload_bytes(self):
        observed = []
        fail_at = None

        class FakeWorker:
            def __init__(self, role):
                self.role = role

            def call(self, op, **kw):
                if op == "init":
                    return row(-1)
                if op == "prepare_punch":
                    return {"input_sha": str(kw["n"])}
                observed.append((kw["n"], self.role, kw["input_sha"]))
                answer = row(kw["n"], dry_raw=self.role)
                if kw["n"] == fail_at:
                    answer.update(failed_gate_codes=["G5"], gates_passed=False)
                if self.role == "candidate":
                    answer.update(dry_owner_schema=1, dry_borrowed_tracks=8, elapsed_ns=90_000_000)
                return answer

            def finish(self, *, formal):
                self.assert_formal = formal
                return {"portable_gates_match": formal,
                        "model_formal_release": {"qualified": True, "verified_audio_members": 10,
                                                 "wet_sha256": "same", "five_gates_sha256": "same"}}

        @contextmanager
        def worker(driver, work, mode, role, deadline):
            yield FakeWorker(role)

        with patch.object(judge, "worker", worker):
            result = judge.pair_mode(None, None, "punch", 0)
        self.assertEqual(result["control"]["samples"], 24)
        self.assertEqual(result["candidate"]["samples"], 24)
        self.assertEqual(result["internal_dry_witness"]["validated_peak_timestamp_only_samples"], 25)
        self.assertFalse(result["internal_dry_witness"]["raw_float_wav_match_all"])
        self.assertTrue(result["user_hard_committed_audio"]["raw_wav_byte_identity"])
        self.assertTrue(result["formal_model_release_witness"]["ten_actual_exported_wav_pcm_and_five_gate_identity"])
        self.assertTrue(result["scoped_performance_acceptance_met"])
        first = []
        for n in range(1, 25):
            pair = [r for r in observed if r[0] == n]
            self.assertEqual({entry[1] for entry in pair}, {"control", "candidate"})
            self.assertEqual([entry[2] for entry in pair], [str(n), str(n)])
            first.append(pair[0][1])
        self.assertEqual(first.count("control"), 12)
        self.assertEqual(first.count("candidate"), 12)
        self.assertEqual(result["matched_gate_nonpass"], [])

        fail_at = 7
        with patch.object(judge, "worker", worker):
            failed = judge.pair_mode(None, None, "punch", 0)
        self.assertTrue(failed["median_gain_ge_five_percent"])
        self.assertFalse(failed["ratchet_eligible_for_this_mode"])
        self.assertEqual(failed["matched_gate_nonpass"],
                         [{"phase": "timed", "ordinal": 7, "failed_gate_codes": ["G5"]}])
        wrong = {**row(1), "gates_passed": False, "failed_gate_codes": ["G6"]}
        with self.assertRaisesRegex(judge.JudgeError, "paired fixed gate codes disagree"):
            judge.compare_pair(wrong, wrong)

    def test_versioned_physical_observer_rejects_changed_borrowed_bytes(self):
        old_id, new_id = "gen_20261216_120000_aaaaaaaa", "gen_20261216_120001_bbbbbbbb"
        names = {"vocal", "bass"}
        old_vocal, bass, take, new_vocal = [float_riff(n, value) for n, value in
                                          ((1, .12), (1, .4), (1, .21), (2, .13))]
        clip = witness.sha(take)
        base = {"key": "9" * 64, "files": {"vocal": witness.sha(old_vocal), "bass": witness.sha(bass)},
                "takes": {"vocal:verse": [clip]}}
        old_index = json.dumps(base).encode()
        marked = {**base, "files": {**base["files"], "vocal": witness.sha(new_vocal)}, "owner_schema": 1,
                  "track_owners": {"vocal": new_id, "bass": old_id}, "take_owners": {clip: old_id}}
        active_index = json.dumps(marked).encode()
        flat = {"generation_id": old_id, "dry_digest": witness.sha(old_index)}
        active = {"generation_id": new_id, "dry_generation": new_id, "dry_digest": witness.sha(active_index),
                  "dry_key": base["key"], "dry_owner_schema": 1}

        class Dir:
            def __init__(self, path):
                self.path = path

            @contextmanager
            def directory(self, components):
                yield Dir(self.path.joinpath(*components))

        def safe_file(directory, name, *, max_bytes):
            path = directory.path / name
            if not path.is_file() or path.stat().st_size > max_bytes:
                raise OSError("missing bounded unit fixture data")
            return path.open("rb")

        with tempfile.TemporaryDirectory(prefix="g6-owned-unit-") as tmp:
            root = Path(tmp)
            old, new = root / old_id / "dry", root / new_id / "dry"
            for path in (old, new):
                path.mkdir(parents=True)
            for folder, data in ((old, {"index.json": old_index, "vocal.wav": old_vocal, "bass.wav": bass,
                                        "take_" + clip + ".wav": take}),
                                 (new, {"index.json": active_index, "vocal.wav": new_vocal})):
                for name, raw in data.items():
                    (folder / name).write_bytes(raw)
            with patch.object(witness, "open_session_file", safe_file, create=True):
                seen = witness.verify_dry(Dir(root), flat, names)
                before = {"dry_track_leaves": seen[1], "dry_clip_leaves": seen[2]}
                owned = witness.verify_dry(Dir(root), active, names, previous=before)
                self.assertEqual(owned[3]["bass"], witness.sha(bass))
                self.assertEqual(owned[4], {clip: clip})
                self.assertEqual(owned[6:], (1, 1))
                for file in (old / "bass.wav", old / ("take_" + clip + ".wav")):
                    saved = file.read_bytes()
                    file.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
                    with self.assertRaisesRegex(witness.ProofError, "physical owned dry"):
                        witness.verify_dry(Dir(root), active, names, previous=before)
                    file.write_bytes(saved)
            with self.assertRaisesRegex(witness.ProofError, "undeclared"):
                witness.dry_leaves(active_index, {"dry_digest": witness.sha(active_index)}, new_id, names)
            with self.assertRaisesRegex(witness.ProofError, "version or key"):
                witness.dry_leaves(active_index, {**active, "dry_owner_schema": True}, new_id, names)


if __name__ == "__main__":
    unittest.main()
