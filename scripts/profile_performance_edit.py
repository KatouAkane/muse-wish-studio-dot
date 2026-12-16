"""Diagnostic only: real Phase-D request after cold and primer, never a timing gate."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
import importlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
from time import monotonic, perf_counter_ns, thread_time_ns
from unittest.mock import patch
from urllib.parse import urlsplit

BASE = "69472658da00d91a46d46499b456dfe7ff64dd47"
REF = "refs/heads/dot/g6-phase-d-profile"
SELF = "scripts/profile_performance_edit.py"
WORKFLOW = ".github/workflows/dot-gate.yml"


def load(path, name):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def size(raw):
    return len(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else None


class Observer:
    def __init__(self):
        self.epoch = None
        self.lock = threading.Lock()
        self.local = threading.local()
        self.rows = defaultdict(list)
        self.overflow = False

    def put(self, tag, epoch, start, end, cpu, nbytes, ok):
        with self.lock:
            if len(self.rows[tag]) < 90:
                self.rows[tag].append([start - epoch, end - epoch, cpu, nbytes, ok])
            else:
                self.overflow = True

    def call(self, tag, action, byte_count=None):
        epoch = self.epoch
        if epoch is None:
            return action()
        start, cpu = perf_counter_ns(), thread_time_ns()
        value, ok = None, False
        try:
            value = action()
            ok = True
            return value
        finally:
            end, used = perf_counter_ns(), thread_time_ns() - cpu
            nbytes = byte_count(value) if ok and byte_count else None
            self.put(tag, epoch, start, end, used, nbytes, ok)

    def wrap(self, fn, tag, nbytes=None):
        @wraps(fn)
        def watched(*a, **k):
            return self.call(tag, lambda: fn(*a, **k), nbytes)
        return watched

    def context(self, fn, tag):
        @wraps(fn)
        def watched(*a, **k):
            original = fn(*a, **k)
            if self.epoch is None:
                return original
            probe = self

            class Entry:
                def __enter__(self):
                    return probe.call(tag + "_enter", original.__enter__)

                def __exit__(self, *exc):
                    return probe.call(tag + "_exit", lambda: original.__exit__(*exc))
            return Entry()
        return watched

    def writer(self, fn, kind):
        @wraps(fn)
        def watched(*a, **k):
            if self.epoch is None:
                return fn(*a, **k)
            old = getattr(self.local, "writer", None)
            self.local.writer = kind
            try:
                return self.call(kind + "_write", lambda: fn(*a, **k))
            finally:
                self.local.writer = old
        return watched

    def fsync(self, fn):
        @wraps(fn)
        def watched(fd):
            tag = getattr(self.local, "writer", None)
            if self.epoch is None or tag is None:
                return fn(fd)
            try:
                nbytes = os.fstat(fd).st_size
            except OSError:
                nbytes = None
            return self.call(tag + "_fsync", lambda: fn(fd), lambda _: nbytes)
        return watched

    def cast_event(self, frame, event, fn):
        # Enabled only for the one diagnostic POST. Read function identity, never audio.
        if (event not in ("c_call", "c_return", "c_exception") or self.epoch is None
                or frame.f_code.co_name not in ("mix_channel", "_restore_pinned")
                or getattr(fn, "__name__", None) != "astype"):
            return
        filename = frame.f_code.co_filename.replace("\\", "/")
        if filename.endswith("/studio_core/audio/offline_synth.py") and frame.f_code.co_name == "mix_channel":
            tag = "raw_mix_float_cast"
        elif filename.endswith("/studio_core/audio/remix.py") and frame.f_code.co_name == "_restore_pinned":
            tag = "verified_vocal_float_cast"
        else:
            return
        if event == "c_call":
            self.local.cast = (self.epoch, perf_counter_ns(), thread_time_ns())
        else:
            state = getattr(self.local, "cast", None)
            if state:
                self.local.cast = None
                epoch, start, cpu = state
                self.put(tag, epoch, start, perf_counter_ns(), thread_time_ns() - cpu, None, event == "c_return")


@contextmanager
def hooks(probe):
    mod = importlib.import_module
    app = mod("backend.app")
    phase = mod("backend.phase_d")
    routes = mod("backend._routes_projects")
    store = mod("backend.project_store").ProjectStore
    supervisor = mod("backend._commit_supervisor")
    live = mod("studio_core.audio.live_recorder")
    pitch = mod("studio_core.audio.pitch_tuner")
    remix = mod("studio_core.audio.remix")
    own = mod("studio_core.audio._dry_owner_edit")
    leaves = mod("studio_core.dry_ownership")
    synth = mod("studio_core.audio.offline_synth")
    fx = mod("studio_core.audio.studio_fx")
    qa = mod("studio_core.audio_qa_gate")
    exp = mod("studio_core.export.export_suite")
    fs = mod("studio_core.safe_fs")
    sf = mod("soundfile")
    response = mod("starlette.responses").JSONResponse
    groups = (
        (live, {"capture_symbolic_edit": "capture_verified_dry", "decode": "punch_decode", "align": "punch_align", "punch": "punch_join"}),
        (pitch, {"analyze": "pitch_analyze", "tune": "pitch_tune", "formant_lock": "pitch_formant"}),
        (remix.DryCache, {"_restore_pinned": "restore_inside_pin", "channel": "pre_fader_channel"}),
        (synth, {"render_blueprint_to_files": "render_and_stage_wet", "render_blueprint_stems_and_master": "restore_plus_mix", "normalize_and_limit_master": "master_normalize", "true_peak_4x": "limiter_true_peak_float"}),
        (fx, {"process_strip": "channel_fx", "envelope": "pocket_detector", "glue": "master_glue"}),
        (app, {"run_audio_qa_gate": "independent_qa_five", "build_render_credential": "independent_stage_receipt"}),
        (qa, {"_load_audio_stereo": "qa_master_decode", "true_peak_4x": "qa_true_peak_pcm16", "evaluate_g2_loudness_dynamics": "qa_loudness", "evaluate_g5": "qa_acoustic", "measure_vocal_clarity": "qa_vocal_clarity"}),
        (exp, {"_wav_digest": "stage_sha_and_header"}),
        (own.DryOwnerRun, {"write_edit": "owned_index_and_take"}),
        (store, {"commit_artifacts": "commit_artifacts"}),
        (routes, {"_project_view_payload": "response_revision_view"}),
    )
    with ExitStack() as stack:
        def replace(obj, name, wrapper):
            stack.enter_context(patch.object(obj, name, wrapper(getattr(obj, name))))
        for obj, labels in groups:
            for name, tag in labels.items():
                replace(obj, name, lambda fn, t=tag: probe.wrap(fn, t))
        for obj, name, tag in ((store, "prepared_stage", "stage_lease"),
                               (store, "stable_audio_snapshot", "stable_project_pin"),
                               (remix, "open_leaves", "restore_leaf_pins"),
                               (own.DryOwnerRun, "verified_source", "owned_source_pin")):
            replace(obj, name, lambda fn, t=tag: probe.context(fn, t))
        for obj, name, tag in ((leaves, "_read_verified", "owned_leaf_read_and_sha"),
                               (remix, "_read", "source_stage_read"),
                               (exp, "read_for_digest", "stage_physical_read"),
                               (phase, "safe_read_bytes", "upload_readback"),
                               (synth, "encode_stereo_wav", "wet_pcm16_encode"),
                               (response, "render", "http_response_json")):
            replace(obj, name, lambda fn, t=tag: probe.wrap(fn, t, size))
        for obj, name, tag in ((phase, "safe_write_bytes_atomic", "upload"),
                               (remix, "write_session_file", "edited_dry_track"),
                               (own, "write_session_file", "owned_manifest_or_clip"),
                               (synth, "write_session_file", "wet_pcm16"),
                               (exp, "write_session_file", "render_receipt")):
            replace(obj, name, lambda fn, t=tag: probe.writer(fn, t))

        real_rpc = supervisor.run_commit
        def rpc(req):
            tag = {"prepare": "worker_prepare_rpc", "artifact": "worker_publish_rpc"}.get(req.get("op"), "worker_other_rpc")
            return probe.call(tag, lambda: real_rpc(req))
        stack.enter_context(patch.object(supervisor, "run_commit", rpc))

        real_read = sf.read
        def soundfile_read(*a, **k):
            tag = "libsndfile_float32" if k.get("dtype") == "float32" else "libsndfile_other_decode"
            return probe.call(tag, lambda: real_read(*a, **k), lambda value: int(value[0].nbytes))
        stack.enter_context(patch.object(sf, "read", soundfile_read))

        real_safe_read = fs.safe_read_bytes
        def qa_reads(*a, **k):
            rel = a[1] if len(a) > 1 else k.get("rel_path")
            if isinstance(rel, str) and rel.startswith("stems/"):
                return probe.call("qa_wet_physical_read", lambda: real_safe_read(*a, **k), size)
            return real_safe_read(*a, **k)
        stack.enter_context(patch.object(fs, "safe_read_bytes", qa_reads))

        real_progress = synth.report
        def progress(value, *a, **k):
            if value == .74:
                return probe.call("ordered_bus_begin_marker", lambda: real_progress(value, *a, **k))
            return real_progress(value, *a, **k)
        stack.enter_context(patch.object(synth, "report", progress))
        stack.enter_context(patch.object(os, "fsync", probe.fsync(os.fsync)))
        yield


def observe_child():
    witness = load(Path(__file__).with_name("_performance_edit_witness.py"), "g6_exact_witness")
    original_drive, original_loopback, original_protocol = witness.drive, witness.loopback, witness.protocol
    probe, observations = Observer(), []
    mode = sys.argv[1]
    endpoint = "/takes" if mode == "punch" else "/vocal-tune"

    @contextmanager
    def wrapped_loopback(app, peer):
        with original_loopback(app, peer) as request:
            def recorded(method, path, payload=None, *, wav=None):
                pathname = urlsplit(path).path
                if method != "POST" or not pathname.endswith(("/render", endpoint)):
                    return request(method, path, payload, wav=wav)
                capture = len(observations) == 2
                if capture:
                    witness.require(sys.getprofile() is None and threading.getprofile() is None,
                                    "unexpected profiler already running")
                    probe.epoch = perf_counter_ns()
                    threading.setprofile_all_threads(probe.cast_event)
                try:
                    result, elapsed = request(method, path, payload, wav=wav)
                finally:
                    if capture:
                        threading.setprofile_all_threads(None)
                        probe.epoch = None
                metrics = {g: {k: v for k, v in values.items()
                               if (type(v) is bool or (type(v) in (int, float) and math.isfinite(v)))}
                           for g, values in result["qa_report"]["gates"].items() if g in witness.GATES}
                observations.append({"elapsed_ns": elapsed, "gates": metrics})
                return result, elapsed
            yield recorded

    def report(out, row):
        if row.get("phase") == 1:
            witness.require(len(observations) == 3 and not probe.overflow, "incomplete profile capture")
            required = ("limiter_true_peak_float", "qa_true_peak_pcm16", "independent_qa_five",
                        "independent_stage_receipt", "worker_prepare_rpc", "worker_publish_rpc",
                        "owned_leaf_read_and_sha", "http_response_json")
            witness.require(all(probe.rows[tag] and all(r[4] for r in probe.rows[tag]) for tag in required)
                            and len(probe.rows["wet_pcm16_fsync"]) == 10
                            and all(r[3] and r[4] for r in probe.rows["wet_pcm16_fsync"]),
                            "one or more required verified stages were not observed")
            row = {**row, "diagnostic": {"observation": observations,
                   "intervals": {k: sorted(v) for k, v in sorted(probe.rows.items())}}}
        return original_protocol(out, row)

    def drive(*a, **k):
        with hooks(probe):
            return original_drive(*a, **k)
    witness.drive, witness.loopback, witness.protocol = drive, wrapped_loopback, report
    return witness.main()


def controller():
    if not sys.flags.isolated or os.environ.get("GITHUB_ACTIONS") != "true":
        return 1
    judge = load(Path(__file__).with_name("benchmark_performance_edit.py"), "g6_exact_judge")
    judge.BRANCH = REF  # Local module instance only; keep the tracked formal judge unchanged.
    with tempfile.TemporaryDirectory(prefix="muse-g6-profile-") as tmp:
        work = Path(tmp).resolve()
        env = judge.private_env(work / "provenance")
        head = judge.source_id(env, False)
        judge.git(env, "merge-base", "--is-ancestor", BASE, head)
        changed = set(judge.git(env, "diff", "--name-only", BASE, head).decode().splitlines())
        judge.require(changed == {SELF, WORKFLOW}, "unexpected profiler branch delta")
        judge.snapshot(env, work, BASE, "candidate")
        directory = work / "driver"
        directory.mkdir()
        driver = directory / Path(SELF).name
        for name, ref in ((SELF, head), (judge.WITNESS, BASE)):
            (directory / Path(name).name).write_bytes(judge.git(env, "show", ref + ":" + name))
        deadline = monotonic() + 150
        for mode in judge.MODES:
            (work / ("fixture-" + mode)).mkdir()
            with judge.worker(driver, work, mode, "candidate", deadline) as child:
                cold = child.call("init")
                rows = []
                for n in range(2):
                    digest = child.call("prepare_punch", n=n)["input_sha"] if mode == "punch" else None
                    rows.append(child.call("edit", n=n, input_sha=digest))
                final = child.finish()
            judge.require(cold["dry_owner_schema"] is None and all(r["dry_owner_schema"] == 1
                          and r["dry_borrowed_tracks"] == 8 for r in rows)
                          and final["portable_gates_match"] is True, "owned instrumented replay did not verify")
            hot = rows[1]
            output = {"schema": "musewish/g6-phase-d-profile/1", "scored": False, "mode": mode,
                      "product_sha": BASE, "diagnostic_sha": head, "runtime": cold["runtime"],
                      "phases": ["cold", "primer", "observed"],
                      "fixture": {"tracks": 9, "seconds": 54.68, "sample_rate": 44100, "meter": "6/8"},
                      "verified_published_phase_sha256": [judge.stable({k: r[k] for k in
                          ("wet_wav", "wet_pcm", "dry_pcm", "five_gates", "plan")}) for r in (cold, *rows)],
                      "columns": ["start_ns", "end_ns", "own_thread_cpu_ns", "logical_bytes", "ok"],
                      "note": "Nested spans overlap; cast tracing perturbs diagnostic timing. Supervisor is parent RPC, not worker CPU/fsync.",
                      **hot["diagnostic"]}
            print("MUSEWISH_G6_PROFILE " + json.dumps(output, sort_keys=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(observe_child() if len(sys.argv) == 3 else controller())
    except Exception as exc:
        print("MUSEWISH_G6_PROFILE_ERROR " + type(exc).__name__, flush=True)
        raise SystemExit(1)
