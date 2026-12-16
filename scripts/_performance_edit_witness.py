"""Private child for the synthetic G6 judge; no project imports before root checks."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
from http.client import HTTPConnection
import io
import importlib
from importlib.metadata import version
import json
import platform
import os
from pathlib import Path
import re
import socket
import sys
from threading import Thread
from time import perf_counter_ns
from urllib.parse import urlencode
import zipfile

SAMPLE_RATE = 44100
FIXTURE = (9, 54.68, "6/8", SAMPLE_RATE)
WISH_FIXTURE = {"wish_text": "餐桌上的手风琴", "form_preset": "sketch_45s", "generate_variants": False,
                "time_sig": "6/8", "genre_pack_id": "indie_folk_ballad", "use_byok_playwright": False}
GATES = {"G1_true_peak", "G2_loudness_dynamics", "G3_harmonic_alignment",
         "G4_prosody_and_cliche", "G5_acoustic_clarity"}
GENERATION = re.compile(r"gen_[0-9]{8}_[0-9]{6}_[a-f0-9]{8}")
PROJECT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}")
TRACK = re.compile(r"[a-zA-Z0-9_-]{1,64}")
DIGEST = re.compile(r"[a-f0-9]{64}")
WIRE = 64 << 10
MAX_INPUT = 16 << 20


class ProofError(RuntimeError):
    pass


def require(ok, label):
    if not ok:
        raise ProofError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stable_sha256(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def paths():
    require(sys.flags.safe_path and sys.flags.no_user_site and not sys.flags.ignore_environment
            and len(sys.argv) == 3 and sys.argv[1] in ("punch", "vocal-tune")
            and sys.argv[2] in ("control", "candidate"), "invalid internal worker invocation")
    mode, role = sys.argv[1:]
    work = Path(__file__).resolve().parents[1]
    home = work / (mode + "-" + role)
    source = work / ("source-" + role)
    fixtures = work / ("fixture-" + mode)
    expected = {
        "MUSEWISH_G6_WORKER_ROOT": home,
        "HOME": home / "home", "USERPROFILE": home / "home", "APPDATA": home / "appdata",
        "LOCALAPPDATA": home / "localappdata", "XDG_CONFIG_HOME": home / "xdg/config",
        "XDG_DATA_HOME": home / "xdg/data", "XDG_CACHE_HOME": home / "xdg/cache",
        "TMP": home / "tmp", "TMPDIR": home / "tmp", "TEMP": home / "tmp",
        "MUSEWISH_DATA_ROOT": home / "data", "MUSEWISH_PROJECTS_DIR": home / "data/projects",
        "MUSEWISH_CONTROL_DIR": home / "control", "MUSEWISH_MODELS_DIR": home / "models",
        "MUSEWISH_GPU_EXCHANGE_DIR": home / "exchange",
    }
    require(Path(__file__).resolve() == work / "driver" / "_performance_edit_witness.py"
            and Path.cwd() == home / "cwd" and not home.is_symlink()
            and not (getattr(home, "is_junction", lambda: False)())
            and source.is_dir() and source.resolve() == source
            and fixtures.is_dir() and fixtures.resolve() == fixtures,
            "worker does not have private source and fixture roots")
    for key, want in expected.items():
        require(os.environ.get(key) == str(want) and want.is_dir()
                and want.resolve() == want, "worker project/home environment is not isolated")
    for rel in ("data/projects", "control", "models", "exchange", "home", "cwd"):
        require(not any((home / rel).iterdir()), "worker private directory was not empty")
    require(all(not key.upper().startswith(("OPENAI_", "PYTHONPATH", "PYTHONHOME"))
                and (not key.upper().endswith("_PROXY") or key.upper() == "NO_PROXY")
                and (not key.upper().startswith("MUSEWISH_") or key.upper() in expected
                     or key.upper() == "MUSEWISH_LOCAL_GPU_URL") for key in os.environ)
            and os.environ.get("MUSEWISH_LOCAL_GPU_URL") == "http://127.0.0.1:1"
            and os.environ.get("PYTHONHASHSEED") == "42",
            "unexpected environment inherited by worker")
    return mode, role, source, fixtures, expected["MUSEWISH_PROJECTS_DIR"]


def network_guard(peer):
    def guard(event, args):
        if event == "socket.connect":
            require(len(peer) == 1 and args[1] == peer[0], "non-benchmark socket denied")
        if event == "socket.getaddrinfo":
            require(args[0] == "127.0.0.1", "non-numeric loopback lookup denied")
    sys.addaudithook(guard)


def peak_timestamp_excluded_sha(raw):
    """Independent diagnostic: zero *only* the one valid stereo RIFF PEAK timestamp."""
    require(raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and len(raw) >= 44
            and int.from_bytes(raw[4:8], "little") + 8 == len(raw),
            "dry FLOAT WAV RIFF bounds invalid")
    start, peak, kinds = 12, None, set()
    for _ in range(32):
        if start == len(raw):
            break
        require(start + 8 <= len(raw), "dry FLOAT WAV chunk truncated")
        kind = raw[start:start + 4]
        size = int.from_bytes(raw[start + 4:start + 8], "little")
        end = start + 8 + size + (size & 1)
        require(end <= len(raw) and kind not in kinds, "dry FLOAT WAV chunk bounds invalid")
        kinds.add(kind)
        if kind == b"PEAK":
            require(size == 24 and raw[start + 8:start + 12] == b"\x01\0\0\0",
                    "unexpected FLOAT PEAK layout")
            peak = start + 12
        start = end
    require(start == len(raw) and {b"fmt ", b"data"} <= kinds, "dry FLOAT WAV chunk set invalid")
    if peak is None:
        return None
    h = hashlib.sha256()
    h.update(memoryview(raw)[:peak])
    h.update(b"\0\0\0\0")
    h.update(memoryview(raw)[peak + 4:])
    return h.hexdigest()


@contextmanager
def loopback(app, allowed_peer):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        address = sock.getsockname()
        allowed_peer[:] = [address]
        server = uvicorn.Server(uvicorn.Config(
            app, host=address[0], port=address[1], log_level="critical", access_log=False,
            timeout_keep_alive=120,
        ))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        connection = HTTPConnection(*address, timeout=180)
        try:
            deadline = perf_counter_ns() + 20_000_000_000
            while not server.started:
                require(thread.is_alive() and perf_counter_ns() < deadline, "loopback startup failed")
                thread.join(.01)

            def request(method, route, payload=None, *, wav=None):
                if wav is not None:
                    body, mime = wav, "audio/wav"
                elif payload is not None:
                    body, mime = json.dumps(payload, allow_nan=False).encode(), "application/json"
                else:
                    body, mime = None, "application/json"
                t0 = perf_counter_ns()
                connection.request(method, route, body, {"Content-Type": mime})
                response = connection.getresponse()
                raw = response.read((16 << 20) + 1)
                elapsed_ns = perf_counter_ns() - t0
                # Do not echo error snippets, paths, payload, or result text.
                require(response.status == 200 and len(raw) <= 16 << 20,
                        "local HTTP response did not finish successfully")
                return json.loads(raw), elapsed_ns

            yield request
        finally:
            connection.close()
            server.should_exit = True
            thread.join(20)
            require(not thread.is_alive(), "loopback shutdown failed")


def checked_file(directory, relative, limit):
    with open_session_file(directory, relative, max_bytes=limit) as stream:
        result = stream.read(limit + 1)
    require(0 < len(result) <= limit, "invalid bounded file")
    return result


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate authenticated dry index key")
        result[key] = value
    return result


def pinned_bytes(directory, name, limit, *, keep=True):
    digest, parts, size = hashlib.sha256(), [], 0
    with open_session_file(directory, name, max_bytes=limit) as stream:
        stat = os.fstat(stream.fileno())
        require(stat.st_nlink == 1 and 0 < stat.st_size <= limit, "invalid pinned audio leaf")
        while chunk := stream.read(1 << 20):
            size += len(chunk)
            require(size <= limit, "physical leaf exceeded bounded size")
            digest.update(chunk)
            if keep:
                parts.append(chunk)
        after = os.fstat(stream.fileno())
        require(size == stat.st_size == after.st_size and stat.st_mtime_ns == after.st_mtime_ns
                and after.st_nlink == 1, "pinned audio leaf changed during read")
    return digest.hexdigest(), b"".join(parts) if keep else None


def dry_leaves(raw, cred, index_generation, names):
    require(isinstance(raw, bytes) and 0 < len(raw) <= 1 << 20 and sha(raw) == cred.get("dry_digest"),
            "physical dry index digest mismatch")
    index = json.loads(raw, object_pairs_hook=unique_object)
    require(isinstance(index, dict) and DIGEST.fullmatch(index.get("key") or ""),
            "invalid authenticated dry index")
    files = index.get("files")
    require(isinstance(files, dict) and set(files) == set(names)
            and all(isinstance(s, str) and DIGEST.fullmatch(s) for s in files.values()),
            "dry track manifest incomplete")
    groups = index.get("takes", {})
    require(isinstance(groups, dict) and len(groups) <= 16, "invalid bounded take groups")
    clips = set()
    for key, takes in groups.items():
        require(isinstance(key, str) and isinstance(takes, list) and len(takes) <= 3,
                "invalid bounded take row")
        for value in takes:
            require(isinstance(value, str) and DIGEST.fullmatch(value), "invalid retained take digest")
            clips.add(value)
    require(len(clips) <= 12, "too many fixture takes")
    if "dry_owner_schema" not in cred:
        require(not any(k in index for k in ("owner_schema", "track_owners", "take_owners")),
                "undeclared versioned dry index")
        version = None
        track_owners = dict.fromkeys(files, index_generation)
        take_owners = dict.fromkeys(clips, index_generation)
    else:
        version = cred["dry_owner_schema"]
        require(type(version) is int and version == 1 and type(index.get("owner_schema")) is int
                and index["owner_schema"] == 1 and index["key"] == cred.get("dry_key"),
                "active declaration/index version or key disagrees")
        track_owners, take_owners = index.get("track_owners"), index.get("take_owners", {})
        require(isinstance(track_owners, dict) and set(track_owners) == set(files)
                and isinstance(take_owners, dict) and set(take_owners) == clips,
                "active owner table does not cover exactly its leaves")
    require(all(isinstance(owner, str) and GENERATION.fullmatch(owner)
                for owner in (*track_owners.values(), *take_owners.values())), "invalid direct dry owner")
    return (version,
            {n: (track_owners[n], n + ".wav", files[n]) for n in files},
            {s: (take_owners[s], "take_" + s + ".wav", s) for s in clips})


def verify_dry(audio, cred, names, previous=None):
    generation = cred["generation_id"]
    index_owner = cred.get("dry_generation")
    index_owner = generation if index_owner is None else index_owner
    require(isinstance(index_owner, str) and GENERATION.fullmatch(index_owner), "invalid direct index owner")
    with ExitStack() as pins:
        directories = {}

        def pin(owner):
            if owner not in directories:
                g = pins.enter_context(audio.directory((owner,)))
                directories[owner] = pins.enter_context(g.directory(("dry",)))
            return directories[owner]

        _, raw_index = pinned_bytes(pin(index_owner), "index.json", 1 << 20)
        version, tracks, takes = dry_leaves(raw_index, cred, index_owner, names)
        borrowed_tracks = sum(owner != index_owner for owner, _, _ in tracks.values())
        borrowed_clips = sum(owner != index_owner for owner, _, _ in takes.values())
        if previous is None:
            require(version is None, "cold fixture was not the legacy full render")
        elif version is not None:
            old_tracks, old_takes = previous["dry_track_leaves"], previous["dry_clip_leaves"]
            require(index_owner == generation and tracks["vocal"][0] == generation
                    and all(leaf == old_tracks[name] for name, leaf in tracks.items() if name != "vocal")
                    and all(owner == generation or old_takes.get(digest) == (owner, name, digest)
                            for digest, (owner, name, _) in takes.items())
                    and borrowed_tracks == len(names) - 1,
                    "candidate did not borrow the exact preceding immutable leaves")

        voice, track_hashes, take_hashes = None, {}, {}
        for name, (owner, filename, expected) in sorted(tracks.items()):
            observed, raw = pinned_bytes(pin(owner), filename, 40 << 20, keep=name == "vocal")
            require(observed == expected, "physical owned dry track digest disagrees")
            track_hashes[name] = observed
            if name == "vocal":
                voice = raw
        for digest, (owner, filename, expected) in sorted(takes.items()):
            observed, _ = pinned_bytes(pin(owner), filename, MAX_INPUT, keep=False)
            require(observed == expected, "physical owned dry take digest disagrees")
            take_hashes[digest] = observed
    require(voice is not None, "physical affected voice missing")
    return version, tracks, takes, track_hashes, take_hashes, voice, borrowed_tracks, borrowed_clips


def read_evidence(store, project, qa, names, previous=None):
    """Physically read both formats with one independent observer under the common lock."""
    pid = project["project_id"]
    cred = project["render_manifests"]["audio"]
    generation = cred["generation_id"]
    require(PROJECT.fullmatch(pid) and GENERATION.fullmatch(generation)
            and cred["generation_dir"] == "audio/" + generation
            and cred["engine_mode"] == "symbolic_whitebox" and cred["sample_rate"] == SAMPLE_RATE
            and cred["committed_revision"] == project["revision"]
            and cred["active_variant"] == project["active_variant"]
            and cred["blueprint_hash"] == compute_blueprint_hash(WishBlueprint.from_dict(project["blueprint"]))
            and set(cred["stems"]) == names, "scope or revision did not commit")
    gates = qa["gates"]
    require(set(gates) == GATES and type(qa["passed"]) is bool
            and all(type(v.get("passed")) is bool for v in gates.values())
            and qa["passed"] == all(v["passed"] for v in gates.values()),
            "five-gate evidence is missing or inconsistent")
    wet, pcm = {}, {}
    with store.project_session(pid, stable=True) as directory:
        disk = read_project(directory)
        require(disk.revision == project["revision"] and disk.active_variant == project["active_variant"]
                and disk.render_manifests["audio"] == cred
                and disk.qa_report.get("gates") == gates and disk.qa_report.get("passed") == qa["passed"],
                "on-disk audio revision or gates disagree with HTTP receipt")
        with directory.directory(("audio",)) as audio:
            with audio.directory((generation,)) as current:
                for track in ("master", *sorted(names)):
                    relative = "master.wav" if track == "master" else "stems/" + track + ".wav"
                    record = cred["master"] if track == "master" else cred["stems"][track]
                    digest, raw = pinned_bytes(current, relative, 32 << 20)
                    require(digest == record["sha256"] and canonical_pcm16_info(raw[:44])
                            == (SAMPLE_RATE, len(raw) - 44), "physical master or stem evidence disagrees")
                    wet[track], pcm[track] = digest, sha(memoryview(raw)[44:])
            version, tracks, takes, leaves, clips, raw, borrowed_tracks, borrowed_clips = verify_dry(
                audio, cred, names, previous)
    with sf.SoundFile(io.BytesIO(raw)) as stream:
        require(stream.samplerate == SAMPLE_RATE and stream.channels == 2 and stream.subtype == "FLOAT",
                "affected dry vocal format disagrees")
        voice = stream.read(dtype="float32", always_2d=True)
    require(np.isfinite(voice).all() and len(voice) > SAMPLE_RATE * 54,
            "affected dry vocal does not match load")
    return {
        "wet_wav_sha256": wet, "wet_pcm16_sha256": pcm, "dry_vocal_wav_sha256": leaves["vocal"],
        "dry_vocal_float32_sha256": sha(np.asarray(voice, dtype="<f4").tobytes()),
        "dry_peak_only_sha": peak_timestamp_excluded_sha(raw),
        "dry_manifest_hashes": leaves, "dry_take_hashes": clips, "dry_track_leaves": tracks,
        "dry_clip_leaves": takes, "dry_owner_schema": version, "dry_borrowed_tracks": borrowed_tracks,
        "dry_borrowed_clips": borrowed_clips, "five_gates_sha256": stable_sha256(gates),
        "five_gates_passed": qa["passed"],
        "failed_gate_codes": sorted(key.split("_", 1)[0] for key in gates if gates[key]["passed"] is False),
    }, voice


def public_json_safe(value):
    if isinstance(value, dict):
        return not {"dry_owner_schema", "owner_schema", "track_owners", "take_owners"} & value.keys() and all(
            public_json_safe(v) for v in value.values())
    if isinstance(value, list):
        return all(public_json_safe(v) for v in value)
    return True


def prove_formal_export(request, path, app_store, project, expected, names):
    reply, _ = request("POST", path + "/export",
                       {"sample_rate": SAMPLE_RATE, "engine_mode": "symbolic_whitebox", "create_zip": True})
    result, planned, status = reply["export_result"], reply["project"], reply["release_status"]
    with app_store.project_session(project["project_id"], stable=True) as directory:
        disk = read_project(directory)
        authoritative = evaluate_release_qualification(disk, directory=directory)
        require(disk.revision == planned["revision"] and disk.project_id == project["project_id"]
                and authoritative["qualified"] is status["qualified"]
                and result["release_qualified"] is status["qualified"], "model/HTTP formal release disagrees")
        if authoritative["qualified"] is not True:
            require(not result.get("bundle_zip") and not authoritative.get("bundle_zip"),
                    "unqualified export exposed a bundle")
            return {"qualified": False, "verified_audio_members": 0}
        cred = disk.render_manifests["export"]
        generation = cred["generation_id"]
        prefix = "export/" + generation + "/"
        rel = authoritative["bundle_zip"]
        require(GENERATION.fullmatch(generation) and cred["generation_dir"] + "/" == prefix
                and cred["source_revision"] == project["revision"]
                and cred["active_variant"] == project["active_variant"]
                and cred["blueprint_hash"] == project["render_manifests"]["audio"]["blueprint_hash"]
                and cred["release_qualified"] is True and cred["qa_passed"] is True
                and rel == cred["bundle_zip_rel"] and rel.startswith(prefix)
                and rel[len(prefix):].endswith(".zip") and "/" not in rel[len(prefix):]
                and "\\" not in rel[len(prefix):], "formal export receipt not pinned to final performance edit")
        release_qa = result["qa_report"]
        gates = release_qa["gates"]
        require(release_qa["passed"] is True and set(gates) == GATES
                and all(v.get("passed") is True for v in gates.values()),
                "formal export did not qualify through five acoustic gates")
        gate_hash = stable_sha256(gates)
        wet, pcm = {}, {}
        members = {name: "stems/" + name + ".wav" for name in names}
        members["master"] = "master.wav"
        with directory.directory(("export", generation)) as bundle, open_session_file(
                bundle, rel[len(prefix):], max_bytes=512 << 20) as stream, zipfile.ZipFile(stream) as archive:
            infos = archive.infolist()
            by_name = {item.filename: item for item in infos}
            require(len(by_name) == len(infos) <= 128
                    and set(members.values()) <= by_name.keys()
                    and {"render_manifest.json", "qa_report.json"} <= by_name.keys()
                    and not any("dry" in k.split("/") or k.endswith("/index.json") or k == "index.json"
                                for k in by_name), "formal archive is incomplete or leaks private dry data")
            for entry in ("render_manifest.json", "qa_report.json", "beat_grid_storyboard.json"):
                if entry in by_name:
                    require(by_name[entry].file_size <= 1 << 20
                            and public_json_safe(json.loads(archive.read(entry))),
                            "formal archive JSON leaks internal owner metadata")
            archived_qa = json.loads(archive.read("qa_report.json"))
            require(archived_qa["passed"] is True and stable_sha256(archived_qa["gates"]) == gate_hash,
                    "formal bundle gate evidence does not match release response")
            for name, entry in members.items():
                raw_digest, raw = pinned_bytes(bundle, entry, 32 << 20)
                require(by_name[entry].file_size == len(raw) <= 32 << 20
                        and sha(archive.read(entry)) == raw_digest
                        and canonical_pcm16_info(raw[:44]) == (SAMPLE_RATE, len(raw) - 44),
                        "formal archive member did not match the physical exported WAV")
                wet[name], pcm[name] = raw_digest, sha(memoryview(raw)[44:])
    require(wet == expected["wet_wav_sha256"] and pcm == expected["wet_pcm16_sha256"],
            "formal export differed from the last measured committed wet outputs")
    return {"qualified": True, "verified_audio_members": len(members),
            "wet_sha256": stable_sha256(wet), "pcm16_sha256": stable_sha256(pcm), "five_gates_sha256": gate_hash}


def protocol(out, reply):
    line = json.dumps({"ok": True, **reply}, allow_nan=False, separators=(",", ":"))
    require(len(line.encode()) < WIRE, "witness output exceeded limit")
    print(line, file=out, flush=True)


def read_command(expected, number=None):
    raw = sys.stdin.buffer.readline(WIRE + 1)
    require(raw and len(raw) <= WIRE, "invalid worker command length")
    body = json.loads(raw)
    require(isinstance(body, dict) and body.get("op") == expected, "unexpected worker command")
    if number is not None:
        require(type(body.get("n")) is int and body["n"] == number, "invalid worker edit sequence")
    return body


def read_payload(fixture, n, expected_sha):
    require(isinstance(expected_sha, str) and DIGEST.fullmatch(expected_sha), "invalid fixture receipt")
    with directory_session(fixture) as session:
        body = checked_file(session, f"punch-{n:02d}.wav", MAX_INPUT)
    require(sha(body) == expected_sha, "paired upload bytes did not match")
    return body


def plan_summary(data, phase, elapsed_ns, plan):
    return {"phase": phase, "elapsed_ns": elapsed_ns, "plan": stable_sha256(plan),
            "wet_wav": data["wet_wav_sha256"], "wet_pcm": data["wet_pcm16_sha256"],
            "dry_raw": data["dry_vocal_wav_sha256"], "dry_pcm": data["dry_vocal_float32_sha256"],
            "dry_peak_only_sha": data["dry_peak_only_sha"],
            "dry_owner_schema": data["dry_owner_schema"], "dry_borrowed_tracks": data["dry_borrowed_tracks"],
            "dry_borrowed_clips": data["dry_borrowed_clips"],
            "physical_dry_tree_sha256": stable_sha256([data["dry_manifest_hashes"], data["dry_take_hashes"]]),
            "five_gates": data["five_gates_sha256"], "gates_passed": data["five_gates_passed"],
            "failed_gate_codes": data["failed_gate_codes"]}


def runtime():
    return {"system": platform.system(), "architecture": platform.machine(),
            "python": platform.python_version(), "libsndfile": sf.__libsndfile_version__,
            "packages": {p: version(p) for p in ("numpy", "scipy", "soundfile", "uvicorn", "pypinyin")},
            "runner": os.environ.get("ImageOS"), "runner_image": os.environ.get("ImageVersion"),
            "seed": os.environ.get("PYTHONHASHSEED"), "native_dsp": bool(mix_math._library())}


def read_edit_or_finish(n):
    raw = sys.stdin.buffer.readline(WIRE + 1)
    require(raw and len(raw) <= WIRE, "invalid edit command length")
    body = json.loads(raw)
    require(isinstance(body, dict) and (body.get("op") == "finish"
            or (body.get("op") in ("prepare_punch", "edit") and type(body.get("n")) is int and body["n"] == n)),
            "invalid edit ordinal or command")
    return body


def drive(out, app, peer, mode, role, fixture_dir, store):
    read_command("init")
    app_store = app.state.store
    with loopback(app, peer) as request:
        created, _ = request("POST", "/api/wish", WISH_FIXTURE)
        first = created["project"]
        bp = WishBlueprint.from_dict(first["blueprint"])
        names = {t.name for t in bp.tracks_mix}
        require((len(names), bp.duration_seconds(), bp.time_sig, SAMPLE_RATE) == FIXTURE
                and all(TRACK.fullmatch(n) for n in names) and "vocal" in names
                and PROJECT.fullmatch(first["project_id"]), "synthetic plan changed")
        path = "/api/projects/" + first["project_id"]
        baseline, elapsed = request("POST", path + "/render", {
            "engine_mode": "symbolic_whitebox", "sample_rate": SAMPLE_RATE,
            "run_qa": True, "prefer_edge_tts": False,
        })
        project = baseline["project"]
        cold, voice = read_evidence(app_store, project, baseline["qa_report"], names)
        info, _ = request("GET", path + "/vocal-pitch")
        require(info["revision"] == project["revision"], "pitch metadata revision changed")
        unlocked = {s.id for s in bp.sections if not s.locked}
        blob = next((z for z in info["blobs"] if z["section"] in unlocked
                     and 25 <= round(z["center"]) <= 99), None)
        require(blob is not None, "no deterministic unlocked vocal selection")
        section = blob["section"]
        start, end = live.window(bp, section, SAMPLE_RATE, len(voice))
        original = voice[start:end].copy()
        require(len(original) > SAMPLE_RATE // 2, "invalid source interval")
        static = [mode, sorted(names), compute_blueprint_hash(bp), section, int(start), int(end),
                  blob["id"], round(blob["center"]), list(FIXTURE)]
        protocol(out, {**plan_summary(cold, -1, elapsed, static), "runtime": runtime()})
        before, finished = cold, False
        for n in range(26):
            cmd = read_edit_or_finish(n)
            if cmd["op"] == "finish":
                require(0 < n <= 25 and type(cmd.get("formal")) is bool, "no observed edit or invalid finish")
                run_formal = cmd["formal"]
                finished = True
                break
            require(n < 25, "too many measured edits")
            if cmd["op"] == "prepare_punch":
                require(mode == "punch" and role in ("control", "candidate"), "not an upload trial")
                gain = np.float32(.92 + .005 * n)
                body = live.wav(np.ascontiguousarray(original * gain), SAMPLE_RATE)
                require(0 < len(body) <= MAX_INPUT, "synthetic upload exceeded limit")
                with (fixture_dir / f"punch-{n:02d}.wav").open("xb") as f:
                    f.write(body)
                protocol(out, {"input_sha": sha(body)})
                cmd = read_command("edit", n)
            rev = project["revision"]
            if mode == "punch":
                body = read_payload(fixture_dir, n, cmd.get("input_sha"))
                query = urlencode(dict(revision=rev, track="vocal", section=section, take=0,
                                       offset=0, auto="false", gate=-80))
                dynamic = [rev, n, sha(body), "vocal", section, 0, 0, False, -80]
                reply, elapsed = request("POST", path + "/takes?" + query, wav=body)
            else:
                tune = {"revision": rev, "section": section, "blob": blob["id"],
                        "target": round(blob["center"]) + (-1 if n % 2 else 1),
                        "strength": .45 + .02 * n}
                require(cmd.get("input_sha") is None, "unexpected tune upload")
                dynamic = [n, tune]
                reply, elapsed = request("POST", path + "/vocal-tune", tune)
            old_generation = project["render_manifests"]["audio"]["generation_id"]
            project = reply["project"]
            require(project["project_id"] == first["project_id"] and project["revision"] == rev + 1
                    and project["render_manifests"]["audio"]["generation_id"] != old_generation,
                    "edit did not publish exactly once")
            observed, voice = read_evidence(app_store, project, reply["qa_report"], names, previous=before)
            require(observed["wet_pcm16_sha256"]["master"] != before["wet_pcm16_sha256"]["master"]
                    and observed["dry_vocal_float32_sha256"] != before["dry_vocal_float32_sha256"],
                    "edit did not change actual PCM")
            require(all(observed["dry_manifest_hashes"][name] == cold["dry_manifest_hashes"][name]
                        for name in names - {"vocal"}), "unrelated dry track changed")
            before = observed
            protocol(out, plan_summary(observed, n, elapsed, [static, dynamic]))
        require(finished, "worker did not receive bounded finish")

        # Fresh independent final gate replay, after the last timed request. It does not
        # alter tested production dispatch or gate thresholds during the measured edits.
        generation = project["render_manifests"]["audio"]["generation_id"]
        with directory_session(store) as root, root.directory((project["project_id"], "audio", generation)) as bundle:
            data = checked_file(bundle, "master.wav", 32 << 20)
        require(sha(data) == before["wet_wav_sha256"]["master"], "final wet master changed")
        # Reopen the already authenticated master in the isolated application-only path.
        master = store / project["project_id"] / "audio" / generation / "master.wav"
        old = os.environ.get("MUSEWISH_PORTABLE_DSP")
        try:
            os.environ["MUSEWISH_PORTABLE_DSP"] = "1"
            mix_math._library.cache_clear()
            qa = run_audio_qa_gate(bp, master, sample_rate=SAMPLE_RATE, dry_vocal=voice,
                                   engine_mode="symbolic_whitebox")
        finally:
            if old is None:
                os.environ.pop("MUSEWISH_PORTABLE_DSP", None)
            else:
                os.environ["MUSEWISH_PORTABLE_DSP"] = old
            mix_math._library.cache_clear()
        require(stable_sha256(qa.gates) == before["five_gates_sha256"],
                "independent five-gate final replay mismatch")
        formal = prove_formal_export(request, path, app_store, project, before, names) if run_formal else None
    protocol(out, {"portable_gates_match": True, "model_formal_release": formal})


def main():
    out, sys.stdout = sys.stdout, sys.stderr
    try:
        mode, role, source, fixtures, store = paths()
        peer = []
        network_guard(peer)
        sys.path.insert(0, str(source))
        global np, sf, uvicorn, live, mix_math, canonical_pcm16_info
        global WishBlueprint, compute_blueprint_hash, run_audio_qa_gate, directory_session, open_session_file
        global read_project, evaluate_release_qualification
        import numpy as np
        import soundfile as sf
        import uvicorn
        mounted = importlib.import_module("backend.app")
        from backend._project_transactions import read_project
        from backend.project_store import evaluate_release_qualification
        from studio_core.audio import live_recorder as live, mix_math
        from studio_core.audio.offline_synth import canonical_pcm16_info
        from studio_core.audio_qa_gate import run_audio_qa_gate
        from studio_core.models import WishBlueprint, compute_blueprint_hash
        from studio_core.safe_fs import directory_session, open_session_file
        require(Path(mounted.__file__).resolve().is_relative_to(source)
                and Path(live.__file__).resolve().is_relative_to(source)
                and Path(mounted.app.state.store.projects_dir).resolve() == store,
                "isolated worker import or data root did not bind")
        drive(out, mounted.app, peer, mode, role, fixtures, store)
        return 0
    except Exception:
        # Child protocol never exports exception text, paths, prompts, or PCM.
        print('{"ok":false}', file=out, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
