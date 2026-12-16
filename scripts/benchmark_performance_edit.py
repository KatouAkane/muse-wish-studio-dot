"""Isolated G6 judge. Use python -I -B scripts/benchmark_performance_edit.py.

No network fetch; the exact G3 Git object must already be in the trusted checkout.
"""
from __future__ import annotations

import sys

if __name__ == "__main__" and not sys.flags.isolated:
    raise SystemExit("Invoke this judge with python -I -B to isolate launcher imports")

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from queue import Empty, Queue
import re
import shutil
import statistics
import subprocess
import tarfile
import tempfile
from threading import Thread
from time import monotonic

REPO = "KatouAkane/muse-wish-studio-dot"
BRANCH = "refs/heads/dot/g6-r3-chord-prefix"
G3 = "70f01c1a884e394350507ec8b4e9b57b7815ef1e"
SOURCE = Path(__file__).resolve().parents[1]
THIS = "scripts/benchmark_performance_edit.py"
WITNESS = "scripts/_performance_edit_witness.py"
TREES = frozenset(("backend", "studio_core", "packs"))
LIMIT = 64 << 20
WIRE = 64 << 10
TARGET_NS = 380_000_000
MODES = ("punch", "vocal-tune")
SHA = re.compile(r"[0-9a-f]{40}")
ILLEGAL_SUFFIXES = {".dll", ".so", ".dylib", ".exe", ".pyd", ".pyc", ".env", ".key", ".pem", ".p12", ".pfx"}


class JudgeError(RuntimeError):
    pass


def require(ok, label):
    if not ok:
        raise JudgeError(label)


def stable(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def private_env(root, *, child=False):
    def make(rel):
        folder = root / rel
        folder.mkdir(parents=True, exist_ok=False)
        return str(folder)

    home, temp = make("home"), make("tmp")
    env = {
        "HOME": home, "USERPROFILE": home, "TMPDIR": temp, "TEMP": temp, "TMP": temp,
        "APPDATA": make("appdata"), "LOCALAPPDATA": make("localappdata"),
        "XDG_CONFIG_HOME": make("xdg/config"), "XDG_DATA_HOME": make("xdg/data"),
        "XDG_CACHE_HOME": make("xdg/cache"), "PYTHONHASHSEED": "42",
        "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PATH": os.defpath,
        "TZ": "UTC", "NO_PROXY": "127.0.0.1",
    }
    if os.name == "nt":
        for key in ("SYSTEMROOT", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    if child:
        env.update({
            "MUSEWISH_G6_WORKER_ROOT": str(root),
            "MUSEWISH_DATA_ROOT": make("data"), "MUSEWISH_PROJECTS_DIR": make("data/projects"),
            "MUSEWISH_CONTROL_DIR": make("control"), "MUSEWISH_MODELS_DIR": make("models"),
            "MUSEWISH_GPU_EXCHANGE_DIR": make("exchange"),
            "MUSEWISH_LOCAL_GPU_URL": "http://127.0.0.1:1",
        })
    else:
        env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
                   GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
                   GIT_LITERAL_PATHSPECS="1", GIT_OPTIONAL_LOCKS="0")
    return env


def git_exe():
    if os.name == "nt":
        for root in (Path("C:/Program Files"), Path("C:/Program Files (x86)")):
            exe = root / "Git/cmd/git.exe"
            if exe.is_file():
                return str(exe)
    return shutil.which("git", path=os.defpath)


def git(env, *args):
    exe = git_exe()
    require(exe and Path(exe).is_absolute(), "approved Git binary unavailable")
    cmd = [exe, "-C", str(SOURCE), "-c", "credential.helper=", "-c", "http.extraheader=",
           "-c", "http.https://github.com/.extraheader=", "-c", "core.hooksPath=" + os.devnull,
           "--no-pager", *args]
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         shell=False, timeout=30, check=False)
    require(res.returncode == 0 and len(res.stdout) <= WIRE, "immutable source read failed")
    return res.stdout


def source_id(env, paired):
    resolved = Path(os.fsdecode(git(env, "rev-parse", "--show-toplevel").strip())).resolve()
    require(resolved == SOURCE, "repository root mismatch")
    allowed = (f"https://github.com/{REPO}", f"https://github.com/{REPO}.git")
    for argv in (("config", "--local", "--get-all", "remote.origin.url"),
                 ("remote", "get-url", "--all", "origin")):
        urls = git(env, *argv).decode().splitlines()
        require(len(urls) == 1 and urls[0] in allowed, "unapproved origin")
    head = git(env, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
    require(SHA.fullmatch(head), "unresolved exact HEAD")
    same_text = (SOURCE / THIS).read_bytes().replace(b"\r\n", b"\n") == git(env, "show", head + ":" + THIS)
    require(same_text, "controller is not the tracked exact source")
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    if actions:
        require(os.environ.get("GITHUB_SERVER_URL") == "https://github.com"
                and os.environ.get("GITHUB_REPOSITORY") == REPO
                and os.environ.get("GITHUB_WORKFLOW") == "Dot Gate (muse-wish-studio)"
                and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
                and os.environ.get("GITHUB_REF") == BRANCH
                and os.environ.get("GITHUB_SHA") == head
                and Path(os.environ.get("GITHUB_WORKSPACE", "")).resolve() == SOURCE,
                "judge is outside the authorized manual workflow ref")
    else:
        require(git(env, "symbolic-ref", "--quiet", "HEAD").decode().strip() == BRANCH,
                "local judge requires the trusted G6 branch checkout")
    if paired:
        exact = git(env, "rev-parse", "--verify", G3 + "^{commit}").decode().strip()
        require(exact == G3, "local exact G3 object unavailable")
        if not actions:
            git(env, "merge-base", "--is-ancestor", G3, head)
        # Detached depth-1 objects are not an ancestry witness. Actions pins both
        # immutable sources, and the branch ancestry is verified separately.
    return head


def unpack(archive, target):
    require(0 < archive.stat().st_size <= LIMIT, "source archive exceeds budget")
    target.mkdir()
    used, total = set(), 0
    with tarfile.open(archive, mode="r:") as tar:
        for item in tar:
            p = PurePosixPath(item.name)
            lower = p.as_posix().lower()
            require(len(used) < 600 and p.parts and p.parts[0] in TREES
                    and p.as_posix() == item.name.rstrip("/")
                    and ".." not in p.parts and not any(c in item.name for c in ("\\", ":", "\x00"))
                    and lower not in used and (item.isdir() or item.type in (tarfile.REGTYPE, tarfile.AREGTYPE))
                    and not p.name.lower().startswith((".env", "id_rsa", "id_ed25519"))
                    and p.suffix.lower() not in ILLEGAL_SUFFIXES,
                    "unexpected tracked source entry")
            used.add(lower)
            out = target.joinpath(*p.parts)
            if item.isdir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            require(item.size >= 0 and total + item.size <= LIMIT, "source member exceeds budget")
            total += item.size
            out.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as data, out.open("xb") as product:
                shutil.copyfileobj(data, product, length=64 << 10)
            require(out.stat().st_size == item.size, "short tracked source copy")
    require(all((target / p).is_dir() for p in TREES), "snapshot lacks required project trees")


def snapshot(env, work, sha, role):
    require(SHA.fullmatch(sha) and role in ("control", "candidate"), "invalid immutable snapshot id")
    archive = work / ("source-" + role + ".tar")
    git(env, "archive", "--format=tar", "--output=" + str(archive), sha, "--", *sorted(TREES))
    target = work / ("source-" + role)
    unpack(archive, target)
    archive.unlink()


class Child:
    def __init__(self, driver, work, mode, role, deadline):
        self.deadline = deadline
        self.label = f"{mode}/{role}"
        location = work / (mode + "-" + role)
        location.mkdir()
        cwd = location / "cwd"
        cwd.mkdir()
        child_env = private_env(location, child=True)
        for key in ("ImageOS", "ImageVersion"):
            val = os.environ.get(key, "")
            if re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", val):
                child_env[key] = val
        self.runner = subprocess.Popen(
            [sys.executable, "-B", "-s", "-P", str(driver), mode, role],
            env=child_env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, shell=False,
        )
        self.messages = Queue()
        self.stdout_reader = Thread(target=self.read_witness, daemon=True)
        self.stdout_reader.start()

    def read_witness(self):
        try:
            for _ in range(53):
                line = self.runner.stdout.readline(WIRE + 1)
                if not line or len(line) > WIRE:
                    break
                self.messages.put(json.loads(line))
        except (OSError, ValueError):
            pass
        finally:
            self.messages.put(None)

    def call(self, operation, **args):
        remaining = self.deadline - monotonic()
        require(remaining > 0, "whole judge witness deadline")
        position = f"{self.label}/{operation}/{args.get('n', '-') }"
        self.runner.stdin.write(json.dumps({"op": operation, **args}, allow_nan=False).encode() + b"\n")
        self.runner.stdin.flush()
        try:
            obj = self.messages.get(timeout=min(120, remaining))
        except Empty:
            raise JudgeError("isolated witness response timeout " + position) from None
        require(isinstance(obj, dict) and obj.get("ok") is True,
                "isolated witness integrity failure " + position)
        return obj

    def close(self):
        p = self.runner
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=10)
        p.stdin.close()
        p.stdout.close()
        self.stdout_reader.join(timeout=2)

    def finish(self, *, formal=False):
        value = self.call("finish", formal=formal)
        require(self.runner.wait(timeout=30) == 0, "isolated witness shutdown failure")
        return value


@contextmanager
def worker(driver, work, mode, role, deadline):
    child = Child(driver, work, mode, role, deadline)
    try:
        yield child
    finally:
        child.close()


def elapsed_report(rows):
    ns = [row["elapsed_ns"] for row in rows]
    require(ns and all(type(x) is int and x > 0 for x in ns), "invalid timing")
    ordered = sorted(ns)
    m = len(ordered) // 2
    # Compare median without floating-point or display rounding.
    mid_sum = ordered[m] * 2 if len(ordered) % 2 else ordered[m - 1] + ordered[m]
    p95 = ordered[(95 * len(ordered) + 99) // 100 - 1]
    return {"samples": len(ns), "median_ns_x2": mid_sum, "median_ms": round(mid_sum / 2e6, 3),
            "p95_ns": p95, "p95_ms": round(p95 / 1e6, 3),
            "max_ns": ordered[-1], "max_ms": round(ordered[-1] / 1e6, 3),
            "strict_under_380ms": sum(x < TARGET_NS for x in ns),
            "median_target_met": mid_sum < 2 * TARGET_NS}


def gain_ge_five(control, candidate):
    return 100 * candidate["median_ns_x2"] <= 95 * control["median_ns_x2"]


def compare_pair(control, candidate):
    require(control["phase"] == candidate["phase"] and control["plan"] == candidate["plan"],
            "paired fixture, input or sequence changed")
    for key in ("wet_wav", "wet_pcm", "five_gates", "gates_passed"):
        require(control[key] == candidate[key], "user hard paired " + key + " mismatch")
    codes = control.get("failed_gate_codes")
    require(isinstance(codes, list) and len(codes) <= 5
            and all(isinstance(code, str) and code in ("G1", "G2", "G3", "G4", "G5") for code in codes)
            and codes == sorted(set(codes)) and control["gates_passed"] is (not codes)
            and codes == candidate.get("failed_gate_codes"), "paired fixed gate codes disagree")
    require(control["dry_pcm"] == candidate["dry_pcm"], "affected internal dry PCM mismatch")
    if control["dry_raw"] == candidate["dry_raw"]:
        return "raw_exact"
    if (control["dry_peak_only_sha"] is not None
            and control["dry_peak_only_sha"] == candidate["dry_peak_only_sha"]):
        return "verified_peaktime_only"
    return "other_internal_container_difference"


def pair_mode(driver, work, mode, deadline):
    with (worker(driver, work, mode, "control", deadline) as a,
          worker(driver, work, mode, "candidate", deadline) as b):
        cold_a, cold_b = a.call("init"), b.call("init")
        require(cold_a["runtime"] == cold_b["runtime"], "paired dependency or platform mismatch")
        require(cold_a["dry_owner_schema"] is None and cold_b["dry_owner_schema"] is None,
                "cold baseline must remain a flat legacy generation")
        raw = [compare_pair(cold_a, cold_b)]
        gate_ordinals = [(-1, cold_a["failed_gate_codes"])]
        ca, cb = [], []
        control_dry, candidate_dry = [cold_a["physical_dry_tree_sha256"]], [cold_b["physical_dry_tree_sha256"]]
        all_gates_passed = cold_a["gates_passed"]
        for n in range(25):
            punch = a.call("prepare_punch", n=n)["input_sha"] if mode == "punch" else None
            first, second = (a, b) if (n + MODES.index(mode)) % 2 == 0 else (b, a)
            x = first.call("edit", n=n, input_sha=punch)
            y = second.call("edit", n=n, input_sha=punch)
            c, d = (x, y) if first is a else (y, x)
            require(c["dry_owner_schema"] is None and c["dry_borrowed_tracks"] == 0
                    and type(d["dry_owner_schema"]) is int and d["dry_owner_schema"] == 1
                    and d["dry_borrowed_tracks"] == 8,
                    "control was not flat or active candidate did not borrow eight verified tracks")
            raw.append(compare_pair(c, d))
            gate_ordinals.append((n, c["failed_gate_codes"]))
            control_dry.append(c["physical_dry_tree_sha256"])
            candidate_dry.append(d["physical_dry_tree_sha256"])
            all_gates_passed &= c["gates_passed"]
            if n:
                ca.append(c)
                cb.append(d)
        exit_a, exit_b = a.finish(formal=True), b.finish(formal=True)
        require(exit_a["portable_gates_match"] and exit_b["portable_gates_match"],
                "independent portable five-gate final mismatch")
        fa, fb = exit_a["model_formal_release"], exit_b["model_formal_release"]

    ac, bc = elapsed_report(ca), elapsed_report(cb)
    wet_chain = [{"phase": row["phase"], "wet_wav": row["wet_wav"], "wet_pcm": row["wet_pcm"],
                  "five_gates": row["five_gates"]} for row in ca]
    formal_ok = (fa["qualified"] is True and fb["qualified"] is True and fa == fb
                 and fa["verified_audio_members"] == 10)
    unexplained = raw.count("other_internal_container_difference")
    evidence_ok = all_gates_passed and formal_ok and unexplained == 0
    gain = (1 - bc["median_ns_x2"] / ac["median_ns_x2"]) * 100
    relative_ok = gain_ge_five(ac, bc)
    return {"mode": mode, "control": ac, "candidate": bc, "runtime": cold_a["runtime"],
            "all_five_gates_passed_cold_primer_and_measured": all_gates_passed,
            "matched_gate_nonpass": [
                {"phase": "cold" if n == -1 else ("primer" if n == 0 else "timed"),
                 "ordinal": None if n == -1 else n, "failed_gate_codes": codes}
                for n, codes in gate_ordinals if codes],
            "user_hard_committed_audio": {"samples_per_arm": 24, "wet_pcm16_wav_files": 10,
                "raw_wav_byte_identity": True, "decoded_pcm16_byte_identity": True, "five_gate_values_identity": True,
                "sha256": stable(wet_chain)},
            "internal_dry_witness": {"affected_float_pcm_bytes_equal": True,
                "control_physical_raw_tree_chain_sha256": stable(control_dry),
                "candidate_physical_raw_tree_chain_sha256": stable(candidate_dry),
                "candidate_verified_borrowed_tracks_each_edit": 8,
                "candidate_verified_borrowed_takes_total": sum(r["dry_borrowed_clips"] for r in cb),
                "raw_float_wav_exact_samples": raw.count("raw_exact"),
                "validated_peak_timestamp_only_samples": raw.count("verified_peaktime_only"),
                "unexplained_raw_container_samples": unexplained,
                "raw_float_wav_match_all": raw.count("raw_exact") == len(raw),
                "coverage": "cold + primer + 24 timed"},
            "formal_model_release_witness": {"scope": "last timed revision only; synthetic local export",
                "control": fa, "candidate": fb, "ten_actual_exported_wav_pcm_and_five_gate_identity": formal_ok},
            "median_paired_delta_ns": statistics.median(
                d["elapsed_ns"] - c["elapsed_ns"] for c, d in zip(ca, cb, strict=True)),
            "median_gain_percent": round(gain, 4), "median_gain_ge_five_percent": relative_ok,
            "ratchet_eligible_for_this_mode": evidence_ok and relative_ok,
            "scoped_performance_acceptance_met": evidence_ok and relative_ok and bc["median_target_met"]}


def preflight(driver, work, mode, runs, deadline):
    with worker(driver, work, mode, "candidate", deadline) as w:
        cold = w.call("init")
        rows = []
        for n in range(runs + 1):
            p = w.call("prepare_punch", n=n)["input_sha"] if mode == "punch" else None
            result = w.call("edit", n=n, input_sha=p)
            if n:
                rows.append(result)
            else:
                primer = result
        require(w.finish()["portable_gates_match"], "independent final gates mismatch")
    return {"schema": "musewish/g6-performance-preflight/1", "operation": mode,
            "preflight_only": True, "comparison_base": G3, "runtime": cold["runtime"],
            "fixture": {"tracks": 9, "song_seconds": 54.68, "meter": "6/8", "sample_rate": 44100},
            "cold_render_ms": round(cold["elapsed_ns"] / 1e6, 3),
            "unscored_primer_ms": round(primer["elapsed_ns"] / 1e6, 3),
            "hot_ms": [round(item["elapsed_ns"] / 1e6, 3) for item in rows],
            "all_five_gates_passed": all(row["gates_passed"] for row in (cold, primer, *rows)),
            **elapsed_report(rows)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--mode", choices=MODES)
    group.add_argument("--paired", action="store_true")
    ap.add_argument("--runs", type=int)
    opts = ap.parse_args(argv)
    runs = opts.runs if opts.runs is not None else (24 if opts.paired else 2)
    if (opts.paired and runs != 24) or (not opts.paired and runs not in (1, 2, 3)):
        ap.error("paired needs exactly 24; preflight needs 1–3")
    try:
        with tempfile.TemporaryDirectory(prefix="muse-g6-judge-") as tmp:
            work = Path(tmp).resolve()
            env_root = work / "provenance"
            env_root.mkdir()
            env = private_env(env_root)
            head = source_id(env, opts.paired)
            snapshot(env, work, head, "candidate")
            if opts.paired:
                snapshot(env, work, G3, "control")
            driver = work / "driver" / Path(WITNESS).name
            driver.parent.mkdir()
            witness_bytes = git(env, "show", head + ":" + WITNESS)
            with driver.open("xb") as output:
                output.write(witness_bytes)
            deadline = monotonic() + (510 if opts.paired else 180)
            for mode in (MODES if opts.paired else (opts.mode,)):
                (work / ("fixture-" + mode)).mkdir()
            if opts.paired:
                results = [pair_mode(driver, work, m, deadline) for m in MODES]
                data = {"schema": "musewish/g6-paired-judge/1", "control_sha": G3, "candidate_sha": head,
                        "witness_sha256": hashlib.sha256(witness_bytes).hexdigest(), "one_runner": True,
                        "actions_manual": os.environ.get("GITHUB_ACTIONS") == "true", "results": results,
                        "ratchet_eligible_both_modes": all(r["ratchet_eligible_for_this_mode"] for r in results),
                        "absolute_and_relative_targets_met_both_modes": all(
                            r["scoped_performance_acceptance_met"] for r in results)}
                print("MUSEWISH_G6_PAIRED " + json.dumps(data, sort_keys=True, allow_nan=False), flush=True)
            else:
                data = preflight(driver, work, opts.mode, runs, deadline)
                print("MUSEWISH_G6_PREFLIGHT " + json.dumps(data, sort_keys=True, allow_nan=False), flush=True)
    except JudgeError as error:
        print("MUSEWISH_G6_JUDGE_ERROR " + str(error), flush=True)
        return 1
    except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as error:
        print("MUSEWISH_G6_JUDGE_ERROR " + type(error).__name__, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
