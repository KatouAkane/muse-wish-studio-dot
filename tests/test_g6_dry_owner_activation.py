"""Actual HTTP performance edits and a fresh CLI handoff on isolated synthetic audio."""

from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread
from time import monotonic
import unittest
from unittest.mock import patch
from urllib.parse import urlencode
import base64

import numpy as np
import soundfile as sf
import uvicorn

from backend.app import create_app
from backend.project_store import ProjectStore
from studio_core.audio import live_recorder as live, offline_synth, pitch_tuner
from studio_core.audio.offline_synth import render_blueprint_to_files
from studio_core.audio.remix import remix_source
from studio_core.audio_qa_gate import run_audio_qa_gate
from studio_core.dry_ownership import OWNER_SCHEMA, open_leaves, read_active_index, read_owned_take
from studio_core.safe_fs import safe_read_bytes


RATE = 44100
ENGINE = "symbolic_whitebox"
WISH = {"wish_text": "餐桌上的手风琴", "form_preset": "sketch_45s", "generate_variants": False,
        "time_sig": "6/8", "genre_pack_id": "indie_folk_ballad", "use_byok_playwright": False}
CLI = Path(__file__).resolve().parents[1] / "studio_cli.py"
RENDER = {"engine_mode": ENGINE, "sample_rate": RATE, "run_qa": True, "prefer_edge_tts": False}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def loopback(app):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="critical", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        connection = HTTPConnection(*sock.getsockname(), timeout=120)
        try:
            deadline = monotonic() + 10
            while not server.started:
                if not thread.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Isolated HTTP server failed to start")
                thread.join(.01)

            def request(method, path, payload=None, *, wav=None, headers=None):
                mime = "audio/wav" if wav is not None else "application/json"
                raw = wav if wav is not None else json.dumps(payload).encode() if payload is not None else None
                connection.request(method, path, raw, {"Content-Type": mime, **(headers or {})})
                reply = connection.getresponse()
                return reply.status, reply.read()

            yield request
        finally:
            connection.close()
            server.should_exit = True
            thread.join(15)
            if thread.is_alive():
                raise RuntimeError("Isolated HTTP server did not close")


class DryOwnerActivationTest(unittest.TestCase):
    def json(self, request, method, route, payload=None, *, wav=None):
        status, body = request(method, route, payload, wav=wav)
        self.assertEqual(status, 200)
        return json.loads(body)

    def capture(self, store, project):
        cred = project.render_manifests["audio"]
        with store.stable_audio_snapshot(project) as (current, audio):
            self.assertEqual(current.render_manifests["audio"], cred)
            index = read_active_index(audio, cred, expected_tracks=cred["stems"])
            with open_leaves(audio, index, index.tracks.values()) as read:
                digests = {}
                voice = None
                for name, leaf in index.tracks.items():
                    raw = read(leaf)
                    digests[name] = sha(raw)
                    self.assertEqual(digests[name], leaf.sha256)
                    if name == "vocal":
                        voice = raw
            clips = {digest: sha(read_owned_take(audio, index, digest)) for digest in index.clips}
        self.assertIsNotNone(voice)
        self.assertEqual(clips, {digest: digest for digest in index.clips})
        return index, digests, voice

    def legacy_reference(self, project, directory, wet, edit):
        """Materialize all dry leaves and call the actual old mixer + audio gates."""
        source = project.render_manifests["audio"]
        token = live.pending.set(dict(edit, track="vocal"))
        try:
            with remix_source(wet, source):
                result = render_blueprint_to_files(project.blueprint, directory, RATE)
        finally:
            live.pending.reset(token)
        self.assertTrue(result["remixed"])
        quality = run_audio_qa_gate(project.blueprint, result["master_wav"], RATE, engine_mode=ENGINE)
        physical = {"master": sha(safe_read_bytes(directory, "master.wav"))}
        for name in source["stems"]:
            physical[name] = sha(safe_read_bytes(directory, f"stems/{name}.wav"))
        voice, sample_rate = sf.read(io.BytesIO(safe_read_bytes(directory, "dry/vocal.wav")),
                                     dtype="float32", always_2d=True)
        self.assertEqual(sample_rate, RATE)
        return physical, quality.to_dict()["gates"], voice

    def check_reference(self, outcome, current, voice, reference):
        digest, gates, expected_voice = reference
        cred = current.render_manifests["audio"]
        self.assertEqual({"master": cred["master"]["sha256"],
                          **{name: item["sha256"] for name, item in cred["stems"].items()}}, digest)
        actual_voice, rate = sf.read(io.BytesIO(voice), dtype="float32", always_2d=True)
        self.assertEqual(rate, RATE)
        # FLOAT WAV PEAK chunk metadata is not assumed deterministic. Compare
        # exact affected samples, but retain the raw SHA for all borrowed leaves.
        np.testing.assert_array_equal(actual_voice, expected_voice)
        self.assertEqual(outcome["qa_report"]["gates"], gates)
        self.assertTrue(outcome["qa_report"]["passed"])

    def test_real_tune_punch_faders_and_fresh_flow_handoff_keep_exact_owned_leaves(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            projects, models, flow = (root / n for n in ("projects", "models", "flow"))
            models.mkdir()
            flow.mkdir()
            settings = {"MUSEWISH_DATA_ROOT": str(root), "MUSEWISH_MODELS_DIR": str(models),
                        "MUSEWISH_PROJECTS_DIR": str(projects), "MUSEWISH_CONTROL_DIR": str(root / "control"),
                        "MUSEWISH_LOCAL_GPU_URL": "http://127.0.0.1:19999"}
            with patch.dict(os.environ, settings):
                store = ProjectStore(projects)
                app = create_app(projects_dir=projects, local_gpu_url=settings["MUSEWISH_LOCAL_GPU_URL"])
                with loopback(app) as request:
                    pid = self.json(request, "POST", "/api/wish", WISH)["project"]["project_id"]
                    api = f"/api/projects/{pid}"
                    self.json(request, "POST", api + "/render", RENDER)
                    cold = store.load_project(pid)
                    cold_index, cold_shas, cold_voice = self.capture(store, cold)
                    cold_gen = cold.render_manifests["audio"]["generation_id"]
                    audio = projects / pid / "audio"
                    self.assertIsNone(cold_index.version)
                    self.assertEqual(len(cold_shas), 9)
                    self.assertEqual(cold.blueprint.time_sig, "6/8")
                    self.assertEqual(request("GET", api + f"/files/audio/{cold_gen}/dry/vocal.wav",
                                             headers={"Range": "bytes=0-11"}), (206, cold_voice[:12]))

                    pitch = self.json(request, "GET", api + "/vocal-pitch")
                    unlocked = {sec.id for sec in cold.blueprint.sections if not sec.locked}
                    blob = next(b for b in pitch["blobs"] if b["section"] in unlocked and 25 <= round(b["center"]) <= 99)
                    section, target, strength = blob["section"], round(blob["center"]) + 1, .7
                    pre, _ = sf.read(io.BytesIO(cold_voice), dtype="float32", always_2d=True)
                    expected_tune = pitch_tuner.tune(pre, RATE, cold.blueprint, strength, section, blob["id"], target)
                    reference = self.legacy_reference(cold, root / "reference-tune", audio / cold_gen,
                                                      {"samples": expected_tune})
                    result = self.json(request, "POST", api + "/vocal-tune",
                                       {"revision": cold.revision, "section": section, "blob": blob["id"],
                                        "target": target, "strength": strength})
                    tuned = store.load_project(pid)
                    self.assertEqual(tuned.revision, cold.revision + 1)
                    tuned_index, tuned_shas, tuned_raw = self.capture(store, tuned)
                    tuned_gen = tuned.render_manifests["audio"]["generation_id"]
                    self.assertEqual(tuned_index.version, OWNER_SCHEMA)
                    self.assertEqual({p.name for p in (audio / tuned_gen / "dry").iterdir()},
                                     {"index.json", "vocal.wav"})
                    self.assertEqual(tuned_index.tracks["vocal"].owner, tuned_gen)
                    self.assertNotEqual(tuned_shas["vocal"], cold_shas["vocal"])
                    self.check_reference(result, tuned, tuned_raw, reference)
                    self.assertEqual(request("GET", api + f"/files/audio/{tuned_gen}/dry/vocal.wav",
                                             headers={"Range": "bytes=0-11"})[0], 404)

                    samples, _ = sf.read(io.BytesIO(tuned_raw), dtype="float32", always_2d=True)
                    a, b = live.window(tuned.blueprint, section, RATE, len(samples))
                    body = live.wav(samples[a:b] * np.float32(.92), RATE)
                    clip, offset = live.align(live.decode(body, RATE), samples[a:b], RATE, 0, False, -80)
                    n = min(round(.018 * RATE), (b - a) // 2)
                    edges = base64.b64encode(np.stack([samples[a:a+n], samples[b-n:b]])
                                             .astype("<f4").tobytes()).decode("ascii")
                    key = "vocal:" + section
                    reference = self.legacy_reference(tuned, root / "reference-punch", audio / tuned_gen,
                              {"samples": live.punch(samples, clip, a, RATE), "key": key,
                               "edges": edges, "clip": live.wav(clip, RATE), "offset": offset})
                    query = urlencode(dict(revision=tuned.revision, track="vocal", section=section,
                                           take=0, offset=0, auto="false", gate=-80))
                    result = self.json(request, "POST", api + "/takes?" + query, wav=body)
                    punched = store.load_project(pid)
                    self.assertEqual(punched.revision, tuned.revision + 1)
                    punch_index, punch_shas, punch_raw = self.capture(store, punched)
                    punch_gen = punched.render_manifests["audio"]["generation_id"]
                    self.check_reference(result, punched, punch_raw, reference)
                    self.assertNotEqual(punch_shas["vocal"], tuned_shas["vocal"])
                    self.assertEqual(punch_index.tracks["vocal"].owner, punch_gen)
                    meta = punch_index.mutable_metadata()
                    self.assertEqual(meta["punch_edges"][key], edges)
                    self.assertEqual(len(meta["takes"][key]), 1)
                    take = meta["takes"][key][0]
                    self.assertEqual(punch_index.clips[take].owner, punch_gen)
                    self.assertEqual({p.name for p in (audio / punch_gen / "dry").iterdir()},
                                     {"index.json", "vocal.wav", f"take_{take}.wav"})
                    for name in cold_shas.keys() - {"vocal"}:
                        self.assertEqual(punch_index.tracks[name], cold_index.tracks[name])
                        self.assertEqual(punch_shas[name], cold_shas[name])

                    wet_hash = punched.render_manifests["audio"]["master"]["sha256"]
                    for gain in (-14.25, -11.50):
                        self.json(request, "PATCH", api + "/tracks/chords", {"gain_db": gain})
                        mix = self.json(request, "POST", api + "/render", RENDER)
                        self.assertTrue(mix["render_result"]["remixed"])
                        self.assertTrue(mix["qa_report"]["passed"])
                        final = store.load_project(pid)
                        cred = final.render_manifests["audio"]
                        self.assertEqual(cred["dry_owner_schema"], OWNER_SCHEMA)
                        self.assertEqual(cred["dry_generation"], punch_gen)
                        self.assertNotEqual(cred["master"]["sha256"], wet_hash)
                        wet_hash = cred["master"]["sha256"]
                        self.assertFalse((audio / cred["generation_id"] / "dry").exists())

                    # Genuine transaction sweeping already ran twice: the
                    # unneeded tuned generation is gone while the early dry
                    # conductor and the punch holder remain authenticated.
                    self.assertFalse((audio / tuned_gen).exists())
                    self.assertTrue((audio / cold_gen).is_dir())
                    final_index, final_shas, final_raw = self.capture(store, final)
                    self.assertEqual(final_index.tracks, punch_index.tracks)
                    self.assertEqual(final_index.clips, punch_index.clips)
                    self.assertEqual((final_shas, final_raw), (punch_shas, punch_raw))
                    final_gen = cred["generation_id"]
                    self.assertEqual(request("GET", api + f"/files/audio/{final_gen}/dry/index.json")[0], 404)
                    master = safe_read_bytes(audio / final_gen, "master.wav")
                    self.assertEqual(request("GET", api + f"/files/audio/{final_gen}/master.wav",
                                             headers={"Range": "bytes=0-11"}), (206, master[:12]))
                    self.assertEqual(sha(master), wet_hash)

                # A new process with empty in-memory caches must resolve
                # the physical borrowed vocal and grid from the same project.
                command = [sys.executable, "-B", str(CLI), "handoff-flow", pid, "--projects-dir", str(projects),
                           "--flow-projects", str(flow), "--slug", "owned-handoff", "--json"]
                result = subprocess.run(command, cwd=root, capture_output=True, timeout=100)
                self.assertEqual(result.returncode, 0)
                draft = json.loads(result.stdout)
                self.assertIs(draft["quote_budget"]["approved_by_user"], False)
                self.assertEqual(sha(safe_read_bytes(flow / "owned-handoff", "vocal_dry.wav")), sha(punch_raw))
                self.assertEqual(sha(safe_read_bytes(flow / "owned-handoff", "bgm_master.wav")), wet_hash)


    def test_owned_master_write_failure_joins_writers_and_preserves_committed_audio(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            projects, models = root / "projects", root / "models"
            models.mkdir()
            settings = {"MUSEWISH_DATA_ROOT": str(root), "MUSEWISH_MODELS_DIR": str(models),
                        "MUSEWISH_PROJECTS_DIR": str(projects), "MUSEWISH_CONTROL_DIR": str(root / "control"),
                        "MUSEWISH_LOCAL_GPU_URL": "http://127.0.0.1:19999"}
            with patch.dict(os.environ, settings):
                store = ProjectStore(projects)
                app = create_app(projects_dir=projects, local_gpu_url=settings["MUSEWISH_LOCAL_GPU_URL"])
                with loopback(app) as request:
                    pid = self.json(request, "POST", "/api/wish", WISH)["project"]["project_id"]
                    api = f"/api/projects/{pid}"
                    original = offline_synth._write_stereo_pcm16
                    cold_writes = []

                    def cold_order(directory, name, samples, rate):
                        original(directory, name, samples, rate)
                        cold_writes.append((name, current_thread().name))

                    with patch.object(offline_synth, "_write_stereo_pcm16", cold_order):
                        self.json(request, "POST", api + "/render", RENDER)
                    self.assertEqual(len(cold_writes), 10)
                    self.assertEqual(cold_writes[-1][0], "master.wav")
                    self.assertFalse(cold_writes[-1][1].startswith("stem_"))
                    prior = store.load_project(pid)
                    cred = prior.render_manifests["audio"]
                    project_audio = projects / pid / "audio"
                    before = {child.name for child in project_audio.iterdir()}
                    original_master = sha(safe_read_bytes(project_audio / cred["generation_id"], "master.wav"))
                    self.assertEqual(original_master, cred["master"]["sha256"])

                    pitch = self.json(request, "GET", api + "/vocal-pitch")
                    unlocked = {sec.id for sec in prior.blueprint.sections if not sec.locked}
                    blob = next(b for b in pitch["blobs"]
                                if b["section"] in unlocked and 25 <= round(b["center"]) <= 99)
                    saw_stem = Event()
                    concurrent = []
                    finished = []

                    def fail_owned_master(directory, name, samples, rate):
                        if name == "master.wav":
                            concurrent.append((current_thread().name, saw_stem.wait(10)))
                            raise OSError("Synthetic staged master write failure")
                        saw_stem.set()
                        original(directory, name, samples, rate)
                        finished.append(name)

                    with patch.object(offline_synth, "_write_stereo_pcm16", fail_owned_master):
                        status, payload = request("POST", api + "/vocal-tune",
                                                  {"revision": prior.revision, "section": blob["section"],
                                                   "blob": blob["id"], "target": round(blob["center"]) + 1,
                                                   "strength": .7})
                    self.assertEqual(status, 400)
                    self.assertEqual(json.loads(payload)["detail"], "Synthetic staged master write failure")
                    self.assertEqual(len(concurrent), 1)
                    thread, overlapped = concurrent[0]
                    self.assertTrue(thread.startswith("stem_") and overlapped)
                    self.assertEqual(set(finished), {f"{name}.wav" for name in cred["stems"]})
                    latest = store.load_project(pid)
                    self.assertEqual(latest.revision, prior.revision)
                    self.assertEqual(latest.artifacts, prior.artifacts)
                    self.assertEqual(latest.render_manifests, prior.render_manifests)
                    self.assertEqual({child.name for child in project_audio.iterdir()}, before)
                    self.assertEqual(sha(safe_read_bytes(project_audio / cred["generation_id"], "master.wav")),
                                     original_master)

if __name__ == "__main__":
    unittest.main()
