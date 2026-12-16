"""Same-runner referee for MuseWish ratchet R2 (CI only; no production changes)."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from decimal import Decimal
from pathlib import Path
from queue import Empty, Queue
from random import Random
from statistics import median
from threading import Thread
import hashlib
import json
import math
import os
import re
import runpy
import subprocess
import sys
import tarfile
import tempfile

REPO = "KatouAkane/muse-wish-studio-dot"
ACCEPTED = "ffbbe7c55e1f0405f012408ea27c6a99dcc0e8ce"
G1 = "273b6ec3a3ffbcf853f665abe277986f0f1fbb1f"
BRANCHES = {"dot/g3-ratchet-r2-native", "dot/g3-ratchet-r2-qa", "dot/g3-ratchet-r2-io"}
MODES = ("fader", "volume_pan")
COUNT = 24
SEED = 42031
TAG = "MUSEWISH_RATCHET_PROTOCOL "
REFEREE = Path(__file__).resolve()
SHA = re.compile(r"[0-9a-f]{40}\Z")


class RefereeReject(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise RefereeReject(message)


def frozen_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha_json(obj):
    return hashlib.sha256(frozen_json(obj).encode("utf-8")).hexdigest()


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                            timeout=120, check=False, shell=False,
                            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    require(result.returncode == 0, "Unable to validate or archive authorized commit")
    return result.stdout.strip()


def verified_checkout(candidate):
    require(bool(SHA.fullmatch(candidate)) and os.environ.get("GITHUB_ACTIONS") == "true",
            "Referee runs only on exact GitHub Actions candidate commits")
    require(os.environ.get("GITHUB_SERVER_URL") == "https://github.com"
            and os.environ.get("GITHUB_REPOSITORY", "").casefold() == REPO.casefold()
            and os.environ.get("GITHUB_WORKFLOW") == "Dot Gate (muse-wish-studio)",
            "Unauthorized repository or workflow")
    workspace = Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    remote = git(workspace, "remote", "get-url", "--all", "origin").splitlines()
    require(len(remote) == 1 and remote[0].casefold() in
            {f"https://github.com/{REPO}{suffix}".casefold() for suffix in ("", ".git")},
            "Unauthorized GitHub origin")
    branch = os.environ.get("GITHUB_REF_NAME")
    require(os.environ.get("GITHUB_EVENT_NAME") == "push" and os.environ.get("GITHUB_SHA") == candidate
            and branch in BRANCHES and git(workspace, "rev-parse", "HEAD") == candidate,
            "Only an unchanged exact experimental push is allowed; no synthetic PR merges")
    for pin in (G1, ACCEPTED, candidate):
        require(git(workspace, "rev-parse", "--verify", f"{pin}^{{commit}}") == pin,
                "Immutable pinned object unavailable from same-repo checkout")
    git(workspace, "merge-base", "--is-ancestor", ACCEPTED, candidate)
    return workspace, branch


def make_tree(workspace, temp, label, commit):
    target = temp / label
    target.mkdir()
    tarpath = temp / f"{label}.tar"
    git(workspace, "archive", "--format=tar", f"--output={tarpath}", commit)
    with tarfile.open(tarpath) as archive:
        items = archive.getmembers()
        require(all(i.isfile() or i.isdir() for i in items), "Unsafe archive member")
        archive.extractall(target, members=items, filter="data")
    return target


def emit(kind, **fields):
    print(TAG + frozen_json({"kind": kind, **fields}), flush=True)


def await_control(kind, trial):
    emit(kind, trial=trial)
    line = sys.stdin.readline()
    require(bool(line) and json.loads(line) == {"kind": kind, "trial": trial},
            "Missing or out-of-sequence referee command")


def work(harness_path, mode, do_profile):
    with tempfile.TemporaryDirectory(prefix="mw_ab_work_") as temp:
        root = Path(temp)
        store = root / "data" / "projects"
        os.environ.update(MUSEWISH_DATA_ROOT=str(store.parent), MUSEWISH_PROJECTS_DIR=str(store),
                          MUSEWISH_CONTROL_DIR=str(root / "control"))
        bench = runpy.run_path(harness_path)["benchmark"]
        state = bench.__globals__
        real_loopback, real_check = state["loopback"], state["check_files"]
        trace, hot_ms = [], []
        project = None
        rendered, edited, extra = 0, 0, 0
        final_ok = False

        @contextmanager
        def gated_loopback(app):
            nonlocal project, rendered, edited, extra
            with real_loopback(app) as local:
                def request(method, target, body):
                    nonlocal project, rendered, edited, extra
                    if project is None:
                        require((method, target) == ("POST", "/api/wish") and not trace, "Unexpected wish traffic")
                        trace.append((method, target, sha_json(body)))
                        result, elapsed = local(method, target, body)
                        project = result["project"]["project_id"]
                        return result, elapsed
                    prefix = "/api/projects/" + project
                    require(target.startswith(prefix + "/"), "Cross-project or non-loopback traffic denied")
                    endpoint = target[len(prefix):]
                    expected_edit = ("PATCH", "/tracks/chords") if mode == "fader" else ("PUT", "/blueprint")
                    if final_ok:
                        require(do_profile and (method, endpoint) ==
                                ((("PATCH", "/tracks/chords"), ("POST", "/render"))[extra] if extra < 2 else None),
                                "Unexpected diagnostic traffic; measurements already ended")
                        extra += 1
                        return local(method, target, body)
                    trace.append((method, endpoint, sha_json(body)))
                    if (method, endpoint) == expected_edit:
                        require(1 <= rendered <= COUNT and edited == rendered - 1, "Unexpected hot edit")
                        await_control("ready", rendered)
                        edited += 1
                        return local(method, target, body)
                    require((method, endpoint) == ("POST", "/render") and rendered <= COUNT and edited == rendered,
                            "Unexpected render traffic or missing edit")
                    if not rendered:
                        await_control("ready", 0)
                    result, elapsed = local(method, target, body)
                    if rendered:
                        hot_ms.append(elapsed * 1000)
                    rendered += 1
                    return result, elapsed
                request.base_url = local.base_url
                yield request

        def gated_check(render, credential):
            nonlocal final_ok
            if rendered == COUNT + 1 and not final_ok:
                require(len(hot_ms) == COUNT and len(trace) == 2 + 2 * COUNT, "Incomplete full render sequence")
                await_control("finish", COUNT)
                final_ok = True
            return real_check(render, credential)

        state.update(loopback=gated_loopback, check_files=gated_check)
        evidence = bench(store, COUNT, automation=(mode == "volume_pan"), profile=do_profile)
        require(final_ok and extra == (2 if do_profile else 0), "No final proof or incomplete profile")
        require(evidence["hot_render_ms"] == [round(x, 3) for x in hot_ms], "Timing boundary differs from pinned benchmark")
        emit("result", metrics=evidence, raw_ms=hot_ms, request_sequence_sha256=sha_json(trace))


ENV_KEYS = (
    "PATH", "LANG", "LC_ALL", "TZ", "ImageOS", "ImageVersion", "RUNNER_OS", "RUNNER_ARCH",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "MUSEWISH_PORTABLE_DSP",
)
FLAGS = {key: os.environ[key] for key in ENV_KEYS if key in os.environ}
FLAGS.update(PYTHONHASHSEED="42", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")


class Arm:
    def __init__(self, directory, scratch, mode, profile=False, opt_in_native=False):
        self.queue, self.diag, self.profile = Queue(), [], profile
        env = {**FLAGS, "HOME": str(scratch), "TMPDIR": str(scratch)}
        if opt_in_native:
            env["MUSEWISH_NATIVE_DSP"] = "1"
        self.child = subprocess.Popen(
            [sys.executable, "-B", str(REFEREE), "_worker",
             str(directory / "scripts" / "benchmark_remix.py"), mode, str(int(profile))],
            cwd=directory, env=env, shell=False,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.child.stdout:
                if line.startswith(TAG):
                    self.queue.put(json.loads(line.removeprefix(TAG)))
                elif line.startswith(("MUSEWISH_G3_DIAGNOSTIC ", "MUSEWISH_G3_SPAN ")):
                    label, payload = line.split(" ", 1)
                    self.diag.append([label, json.loads(payload)])
        except (ValueError, TypeError):
            self.queue.put({"kind": "invalid_protocol"})
        finally:
            self.queue.put({"kind": "closed"})

    def expect(self, kind, trial=None):
        try:
            got = self.queue.get(timeout=310)
        except Empty as e:
            raise RuntimeError(f"Timeout waiting for full render evidence: {kind}/{trial}") from e
        observed = got.get("kind")
        public_kind = observed if observed in ("ready", "finish", "result", "worker_failure", "invalid_protocol", "closed") else "unknown"
        require(observed == kind and (trial is None or got.get("trial") == trial),
                f"Invalid worker evidence; expected {kind}/{trial}, observed {public_kind}")
        return got

    def send(self, kind, trial):
        self.child.stdin.write(frozen_json({"kind": kind, "trial": trial}) + "\n")
        self.child.stdin.flush()

    def complete(self):
        self.send("finish", COUNT)
        data = self.expect("result")
        require(self.child.wait(timeout=30) == 0, "Worker failed after reporting evidence")
        require(not self.profile or any(name == "MUSEWISH_G3_DIAGNOSTIC" for name, _ in self.diag),
                "Fader profile requested but no diagnostic completed (not a timed sample)")
        return data, self.diag

    def close(self):
        if self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=5)
        self.child.stdin.close()
        self.child.stdout.close()


def open_arm(stack, directory, scratch, mode, profile=False, opt_in_native=False):
    scratch.mkdir()
    arm = Arm(directory, scratch, mode, profile, opt_in_native)
    stack.callback(arm.close)
    arm.expect("ready", 0)
    return arm


def one_trial(arm, i):
    arm.send("ready", i)
    arm.expect("finish", COUNT) if i == COUNT else arm.expect("ready", i + 1)


PARITY = ("fixture", "warmup_cold_renders", "hot_runs", "cold", "final", "all_trials_sha256",
          "master_sequence_sha256", "stem_sequences_sha256", "acoustic_sequence_sha256")


def check_parity(g1, a, b, mode, native_expected):
    controls = [x["metrics"] for x in (g1, a, b)]
    expected_native = [False, False, native_expected]
    for ev, expected in zip(controls, expected_native, strict=True):
        require(ev["fixture"]["mode"] == mode and ev["hot_runs"] == COUNT and ev["warmup_cold_renders"] == 1,
                f"Unexpected run count or fixture in {mode}")
        require(ev["comparison_target_g1"] == G1 and ev["runtime"]["native_dsp"] is expected,
                f"Wrong G1 pin or wrong actual kernel mode in {mode}")
    hashes = {x["request_sequence_sha256"] for x in (g1, a, b)}
    require(len(hashes) == 1, f"Different normalized HTTP requests in {mode}")
    same_runner = [{k: v for k, v in ev["runtime"].items() if k != "native_dsp"} for ev in controls]
    require(same_runner[0] == same_runner[1] == same_runner[2], f"Runner or dependency mismatch in {mode}")
    for field in PARITY:
        require(controls[0][field] == controls[1][field] == controls[2][field],
                f"Exact G1/c9/candidate evidence differs: {mode}/{field}")
    for result in (g1, a, b):
        raw = result["raw_ms"]
        require(len(raw) == COUNT and all(math.isfinite(v) and v > 0 for v in raw), "Invalid measured time")
        require(len(result["metrics"]["stem_sequences_sha256"]) == 9, "Incomplete stem evidence")


PROFILE_STAGES = {
    "verify_source_dry_and_stems", "hot_master", "mix_bus", "normalize_limit", "limiter_true_peak",
    "qa_true_peak", "qa_loudness", "qa_g5", "vocal_clarity", "glue", "fsync_and_write_hot_wav",
    "readback_sha256", "qa_all_five", "commit_artifacts",
}
DISPLAY_TOKEN = re.compile(r"[A-Za-z0-9 ._()+:@,-]{1,160}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def public_number(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, "Invalid public numeric evidence")
    return value


def public_token(value):
    require(value is None or (isinstance(value, str) and DISPLAY_TOKEN.fullmatch(value)), "Unsafe runner label")
    return value


def public_digest(value):
    require(isinstance(value, str) and DIGEST.fullmatch(value), "Invalid public digest")
    return value


def public_digests(values):
    # Only synthetic audio hashes, never raw filenames, labels, or paths.
    return {sha_json(name): public_digest(digest) for name, digest in values.items()}


def public_runtime(runtime):
    kept = {key: public_token(runtime[key]) for key in (
        "platform", "architecture", "cpu_model", "python", "runner", "runner_image", "libsndfile", "pythonhashseed",
    )}
    kept.update({key: public_number(runtime[key]) for key in ("logical_cpus", "available_cpus")})
    kept["packages"] = {key: public_token(runtime["packages"][key]) for key in (
        "numpy", "scipy", "soundfile", "uvicorn", "pypinyin",
    )}
    return kept


def public_phases(events):
    public = []
    for label, data in events:
        if label == "MUSEWISH_G3_DIAGNOSTIC":
            public.append({"stage": "untimed_profile_total", "http_ms": public_number(data["http_ms"]),
                           "dsp_qa_ms": public_number(data["dsp_qa_ms"]),
                           "speculative_mix_accepted": data["speculative_mix_accepted"] is True})
        else:
            require(label == "MUSEWISH_G3_SPAN" and data["stage"] in PROFILE_STAGES, "Unapproved profiler label")
            public.append({"stage": data["stage"], **{k: public_number(data[k]) for k in (
                "calls", "first_ms", "last_ms", "max_wall_ms", "thread_cpu_ms",
            )}})
    return public


def summary(x):
    raw = x["raw_ms"]
    return {"median_ms": median(raw), "p95_ms": sorted(raw)[math.ceil(.95 * COUNT) - 1],
            "min_ms": min(raw), "max_ms": max(raw), "under_180_ms": sum(v < 180 for v in raw),
            "under_500_ms": sum(v < 500 for v in raw),
            "edit_plus_render_median_ms": public_number(x["metrics"]["edit_plus_render_median_ms"]),
            "dsp_qa_median_ms": public_number(x["metrics"]["dsp_qa_median_ms"]), "raw_ms": raw}


def compare_mode(temp, modes, mode, index, native_expected):
    group = temp / mode
    group.mkdir()
    orders = [0] * (COUNT // 2) + [1] * (COUNT // 2)
    Random(SEED + index).shuffle(orders)
    with ExitStack() as stack:
        a = open_arm(stack, modes["accepted"], group / "A", mode, profile=mode == "fader")
        b = open_arm(stack, modes["candidate"], group / "B", mode, profile=mode == "fader",
                     opt_in_native=native_expected)
        ps = [a, b]
        for i, first in enumerate([index, *orders]):
            one_trial(ps[first], i)
            one_trial(ps[1-first], i)
        aa, phase_a = a.complete()
        bb, phase_b = b.complete()
    with ExitStack() as stack:
        g1 = open_arm(stack, modes["g1"], group / "G1", mode)
        for i in range(COUNT + 1):
            one_trial(g1, i)
        ref, _ = g1.complete()
    check_parity(ref, aa, bb, mode, native_expected)
    ab, bb_stats = summary(aa), summary(bb)
    ratio = Decimal(str(bb_stats["median_ms"])) / Decimal(str(ab["median_ms"]))
    return {"mode": mode, "accepted": ab, "candidate": bb_stats, "paired_order": orders,
            "median_ratio": float(ratio), "median_target_met": ratio <= Decimal(".95"),
            "p95_ratio": bb_stats["p95_ms"] / ab["p95_ms"], "accepted_diagnostics": public_phases(phase_a),
            "candidate_diagnostics": public_phases(phase_b), "baseline_g1_exact": True,
            "runtime": public_runtime(aa["metrics"]["runtime"]), "candidate_native": bb["metrics"]["runtime"]["native_dsp"],
            "synthetic_fixture_sha256": sha_json(aa["metrics"]["fixture"]),
            "synthetic_dimensions": {k: public_number(aa["metrics"]["fixture"][k])
                                     for k in ("track_count", "duration_s", "sample_rate")},
            "trial_chain": public_digest(bb["metrics"]["all_trials_sha256"]),
            "acoustic_chain": public_digest(bb["metrics"]["acoustic_sequence_sha256"]),
            "stem_sequences": public_digests(bb["metrics"]["stem_sequences_sha256"]),
            "request_chain": public_digest(bb["request_sequence_sha256"]),
            "pcm16_endpoints": [public_digests(bb["metrics"][side]["pcm16_sha256"]) for side in ("cold", "final")]}


def run():
    args = ArgumentParser()
    args.add_argument("--candidate", required=True)
    opt = args.parse_args()
    workspace, branch = verified_checkout(opt.candidate)
    require(FLAGS.get("MUSEWISH_PORTABLE_DSP") not in ("1", "true", "yes"),
            "Production hot measurements must not force portable rendering")
    with tempfile.TemporaryDirectory(prefix="mw_ratchet_r2_") as name:
        temp = Path(name)
        modes = {label: make_tree(workspace, temp, label, commit)
                 for label, commit in (("g1", G1), ("accepted", ACCEPTED), ("candidate", opt.candidate))}
        location = "scripts/benchmark_remix.py"
        frozen_harness = (modes["accepted"] / location).read_bytes()
        for label in ("g1", "candidate"):
            (modes[label] / location).write_bytes(frozen_harness)
        results = [compare_mode(temp, modes, mode, i, branch.endswith("-native")) for i, mode in enumerate(MODES)]
    result = {"schema": "musewish/full-http-ratchet/1", "accepted_sha": ACCEPTED,
              "g1_sha": G1, "candidate_sha": opt.candidate, "branch": branch,
              "harness_sha256": hashlib.sha256(frozen_harness).hexdigest(),
              "paired_seed": SEED, "candidate_native_opt_in": branch.endswith("-native"), "modes": results,
              "flags": {k: int(v) for k, v in FLAGS.items()
                        if (k.endswith("_THREADS") or k == "PYTHONHASHSEED") and re.fullmatch(r"[0-9]{1,6}", v)}}
    print("MUSEWISH_RATCHET_EVIDENCE " + frozen_json(result), flush=True)
    require(all(case["median_target_met"] for case in results), "Both full HTTP medians must improve by at least 5%")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_worker":
        try:
            work(sys.argv[2], sys.argv[3], sys.argv[4] == "1")
        except Exception as error:
            emit("worker_failure", category=type(error).__name__)
            raise SystemExit(2)
    else:
        try:
            run()
        except RefereeReject as error:
            print("MUSEWISH_RATCHET_REJECTED " + str(error), flush=True)
            raise SystemExit(1)
        except Exception as error:
            print("MUSEWISH_RATCHET_FAILED " + type(error).__name__, flush=True)
            raise SystemExit(1)
