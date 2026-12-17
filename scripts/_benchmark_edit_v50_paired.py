"""Opt-in same-runner G11 trial; the v5.0 observer and old G6 judge stay unchanged."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
SELF = "scripts/_benchmark_edit_v50_paired.py"
DRIVER = ROOT / SELF
OBSERVER = "scripts/benchmark_edit_v50.py"
IS_MEASURED = sys.argv[1:2] == ["--paired-worker"] and len(sys.argv) == 5
IS_LARGE = sys.argv[1:2] == ["--paired-large"] and len(sys.argv) == 4
SOURCE = Path(sys.argv[-1]) if IS_MEASURED or IS_LARGE else ROOT
if (not SOURCE.is_absolute() or SOURCE.resolve(strict=True) != SOURCE or not SOURCE.is_dir()
        or (SOURCE/OBSERVER).resolve(strict=True) != SOURCE/OBSERVER):
    raise RuntimeError("invalid isolated benchmark source root")
# Under -I this is explicit: arm app and observer import from the selected checkout,
# never automatically from the directory containing the shared helper.
sys.path.insert(0, str(SOURCE))
from scripts import benchmark_edit_v50 as observer
from scripts.benchmark_edit_v50 import (
    BOUND, RATE, RUNS, SURFACES, EvidenceError, canonical, evidence_source, fresh_environment,
    g5_values, loopback, payload, phrase_window, require, sha, summarize,
)
require(Path(observer.__file__).resolve() == SOURCE / OBSERVER, "observer did not import from the selected arm")

HEX_SHA = re.compile(r"[0-9a-f]{40}")
WIRE = 64 << 10
R3_PATHS = {
    "studio_core/audio/_dry_owner_edit.py", "studio_core/audio/remix.py",
    "studio_core/audio/offline_synth.py", "studio_core/audio/studio_fx.py",
    "tests/test_g6_chord_prefix.py",
}
FROZEN_BLOBS = {
    "scripts/benchmark_edit_v50.py": "120070ca506f37348e26f56920e0c5ea7d6a03a1",
    "tests/test_benchmark_edit_v50.py": "4b1886abe7e921fff0cca415f6e8ca37c85f3b65",
    "scripts/_performance_edit_witness.py": "a3d472a2e85c69e9b12163c5795c655792da1a3a",
    "scripts/benchmark_performance_edit.py": "01383690109d175a423cfa591b76a3777176c2b5",
    "studio_core/audio/pitch_tuner.py": "fa22a618b74799a86721603d5fb1797d04b12fce",
}
EXPECTED_BASE = "3d8e6e658578426fc0cc32f81b0a1026970c94c1"
WORKFLOW = ".github/workflows/dot-gate.yml"
WORKFLOW_PREFIX_BLOB = "aa6ad06a3199983cb5d3d484d8a51e1c9ee72e81"
WORKFLOW_APPEND_SHA256 = "9efc51e3e98a6975de0f96b537ecceda3330c161936db5927736e0c54ce804e8"
GATES = {"G1_true_peak", "G2_loudness_dynamics", "G3_harmonic_alignment",
         "G4_prosody_and_cliche", "G5_acoustic_clarity"}


def paired_body(w, shared, phase, ordinal, body, mime):
    """Return identical real punch WAV bytes, not identical wall-clock metadata."""
    if shared is None or mime != "audio/wav":
        return body
    require(0 < len(body) <= BOUND, "punch fixture request body exceeds limit")
    file = shared / (phase + "-" + str(ordinal) + ".wav")
    try:
        with file.open("xb") as out:
            out.write(body)
        return body
    except FileExistsError:
        with file.open("rb") as inp:
            matched = inp.read(BOUND+1)
        require(0 < len(matched) <= BOUND, "shared punch WAV exceeds limit")
        if matched != body:
            digest = w.peak_timestamp_excluded_sha(body)
            require(digest is not None and digest == w.peak_timestamp_excluded_sha(matched),
                    "independent punch fixture changed beyond the recorded PEAK timestamp")
        return matched


def physical_evidence(row):
    return {"wet_wav": row["wet_wav_sha256"], "wet_pcm16": row["wet_pcm16_sha256"],
            "dry_pcm": row["dry_vocal_float32_sha256"], "dry_raw": row["dry_vocal_wav_sha256"],
            "dry_peak_only": row["dry_peak_only_sha"], "gates": row["five_gates_sha256"],
            "qa_passed": row["five_gates_passed"]}


def pair_work(mode, root, exchange, shared):
    app, w, store, uvicorn, peer, live, np, storyboard, encode = evidence_source(root)
    with loopback(app, uvicorn, peer) as request:
        created, _, _ = request("POST", "/api/wish", canonical(w.WISH_FIXTURE))
        first = created["project"]
        bp = w.WishBlueprint.from_dict(first["blueprint"])
        names = {t.name for t in bp.tracks_mix}
        require((len(names), bp.duration_seconds(), bp.time_sig, RATE)==w.FIXTURE
                and "vocal" in names, "synthetic cold-load fixture changed")
        path = "/api/projects/" + first["project_id"]
        rendered, _, _ = request("POST", path+"/render", canonical(dict(
            engine_mode="symbolic_whitebox", sample_rate=RATE, run_qa=True, prefer_edge_tts=False)))
        project = rendered["project"]
        cold, voice = w.read_evidence(store, project, rendered["qa_report"], names)
        before = project["render_manifests"]["audio"]
        revision = project["revision"]
        pitch, _, _ = request("GET", path+"/vocal-pitch")
        require(pitch["revision"]==revision, "pitch analysis is stale")
        unlocked = {s.id for s in bp.sections if not s.locked}
        blob = next((b for b in pitch["blobs"] if b["section"] in unlocked and
                     type(b.get("line")) is int and 25<=round(b["center"])<=99), None)
        require(blob is not None, "no eligible authored phrase in the fixture")
        section = blob["section"]
        start, end = live.window(bp, section, RATE, len(voice))
        original = voice[start:end].copy()
        require(RATE//2 < len(original) <= 30*RATE, "fixture recording section not bounded")
        lo, hi = phrase_window(storyboard(bp)["words"], section, blob, start, end)
        previews, commits = [], []
        last = None
        exchange("ready", 0, fixture_sha=sha(canonical([
            w.FIXTURE, w.compute_blueprint_hash(bp), section, blob, start, end, lo, hi, revision])),
            runtime=w.runtime(), source=str(SOURCE), physical=physical_evidence(cold),
            g5=g5_values(rendered["qa_report"]))

        # Separate response surface from transaction. No writes during the whole audition series.
        for n in range(RUNS+1):
            route, body, mime = payload(mode, n, revision, section, blob, original, live, np, True)
            body = paired_body(w, shared, "phrase", n, body, mime)
            raw, headers, elapsed = request("POST", path+route, body, mime, binary=True)
            require(headers.get("Content-Type")=="audio/wav" and headers.get("Cache-Control")=="no-store"
                    and headers.get("X-Revision")==str(revision)
                    and headers.get("X-Start-Frame")==str(lo) and headers.get("X-End-Frame")==str(hi)
                    and w.canonical_pcm16_info(raw[:44])==(RATE, 4*(hi-lo))
                    and len(raw)==44+4*(hi-lo), "preview response did not match pinned phrase")
            current = store.load_project(project["project_id"])
            require(current.revision==revision and current.render_manifests["audio"]==before
                    and current.qa_report.get("gates")==rendered["qa_report"]["gates"],
                    "read-only preview changed the project")
            if n:
                previews.append(elapsed)
            if n==RUNS:
                last = raw
            exchange("phrase", n, input_sha=sha(canonical([route, mime, sha(body)])), wave_sha=sha(raw),
                     frames=[lo, hi], elapsed_ns=elapsed)

        # Use the unscored transaction primer to prove that the *last* measured
        # audition and the real commit produce exactly the same dry PCM16 window.
        # Both start from the same immutable opening revision and use ordinal 24.
        require(last is not None, "missing canonical audition evidence")
        previous = cold
        for ordinal in range(RUNS+1):
            n = ordinal or RUNS
            revision = project["revision"]
            route, body, mime = payload(mode, n, revision, section, blob, original, live, np)
            body = paired_body(w, shared, "transaction", ordinal, body, mime)
            reply, _, elapsed = request("POST", path+route, body, mime)
            updated = reply["project"]
            require(updated["revision"]==revision+1 and
                    updated["render_manifests"]["audio"]["generation_id"] != project["render_manifests"]["audio"]["generation_id"],
                    "whole-song transaction did not publish exactly once")
            physical, samples = w.read_evidence(store, updated, reply["qa_report"], names, previous=previous)
            require(physical["wet_pcm16_sha256"]["master"] != previous["wet_pcm16_sha256"]["master"]
                    and physical["dry_vocal_float32_sha256"] != previous["dry_vocal_float32_sha256"]
                    and all(physical["dry_manifest_hashes"][k]==cold["dry_manifest_hashes"][k]
                            for k in names-{"vocal"}), "whole-song edit did not affect exactly the expected dry input")
            qa = reply["qa_report"]
            if ordinal:
                commits.append(elapsed)
            else:
                require(encode(samples[lo:hi], RATE)==last, "last audition differs from real primer commit")
            project, previous = updated, physical
            exchange("transaction", ordinal, input_sha=sha(canonical([route, mime, sha(body)])),
                     physical=physical_evidence(physical), g5=g5_values(qa), elapsed_ns=elapsed)
        # Both arrays exclude the existing unscored primer; preserve original timing estimator.
        summarize(previews, True)
        summarize(commits, False)
        return True


def pinned_git(root, *args):
    return subprocess.run(("git", *args), cwd=root, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=30).stdout.decode().strip()


def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def check_pair(control, base, candidate):
    require(HEX_SHA.fullmatch(base) and HEX_SHA.fullmatch(candidate) and base != candidate
            and base == EXPECTED_BASE, "pair does not match the exact qualified control SHA")
    require(control != ROOT and control.resolve(strict=True) == control, "control checkout is not isolated")
    for path, expected in ((control, base), (ROOT, candidate)):
        require(Path(pinned_git(path, "rev-parse", "--show-toplevel")).resolve() == path and
                pinned_git(path, "rev-parse", "HEAD") == expected and
                pinned_git(path, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD" and
                not pinned_git(path, "status", "--porcelain", "--untracked-files=all"),
                "pair checkout is dirty, attached or at the wrong SHA")
    require(pinned_git(ROOT, "rev-list", "--parents", "-n", "1", candidate).split() == [candidate, base],
            "candidate is not the exact single child of the quality-corrected control")
    paths = set(pinned_git(ROOT, "diff", "--name-only", "--no-renames", base, candidate, "--").splitlines())
    require(paths == R3_PATHS | {SELF, WORKFLOW}, "candidate delta is not the isolated R3 trial")
    prefix = (control/WORKFLOW).read_bytes()
    workflow = (ROOT/WORKFLOW).read_bytes()
    require(pinned_git(control, "rev-parse", base+":"+WORKFLOW) == WORKFLOW_PREFIX_BLOB
            and blob(prefix) == WORKFLOW_PREFIX_BLOB and workflow.startswith(prefix+b"\n")
            and sha(workflow[len(prefix)+1:]) == WORKFLOW_APPEND_SHA256
            and blob(workflow) == pinned_git(ROOT, "rev-parse", candidate+":"+WORKFLOW),
            "trial workflow is not the exact approved append-only job")
    require(not (control/SELF).exists() and DRIVER.resolve(strict=True) == DRIVER
            and blob(DRIVER.read_bytes()) == pinned_git(ROOT, "rev-parse", candidate+":"+SELF),
            "shared trial executable is not the exact candidate driver")
    for path, expected in FROZEN_BLOBS.items():
        require(pinned_git(control, "rev-parse", base+":"+path) == expected and
                pinned_git(ROOT, "rev-parse", candidate+":"+path) == expected and
                blob((control/path).read_bytes()) == blob((ROOT/path).read_bytes()) == expected,
                "frozen observation, diagnostics, test or G6 witness changed")


class PairWorker:
    def __init__(self, stack, checkout, scratch, shared, mode):
        scratch.mkdir()
        self.proc = subprocess.Popen(
            (sys.executable, "-I", "-B", str(DRIVER),
             "--paired-worker", mode, str(shared), str(checkout)), cwd=scratch, env=fresh_environment(scratch),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None)
        stack.callback(self.close)
        self.rows = Queue(2)

        def read():
            try:
                while True:
                    line = self.proc.stdout.readline(WIRE+1)
                    self.rows.put(line, timeout=180)
                    if not line or len(line) > WIRE:
                        return
            except (OSError, ValueError):
                return

        Thread(target=read, daemon=True).start()

    def row(self, phase, n, advance=False):
        if advance:
            self.proc.stdin.write(b"next\n")
            self.proc.stdin.flush()
        try:
            raw = self.rows.get(timeout=150)
        except Empty as exc:
            raise EvidenceError("paired worker deadline exceeded") from exc
        require(0 < len(raw) <= WIRE, "paired worker exited or response exceeded limit")
        row = json.loads(raw)
        require(type(row) is dict and row.get("phase") == phase and row.get("ordinal") == n,
                "paired worker protocol or ordinal mismatch")
        return row

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc.stdin.close()
        self.proc.stdout.close()


def compare_physical(a, b):
    for key in ("wet_wav", "wet_pcm16", "dry_pcm", "gates", "qa_passed"):
        require(a[key] == b[key], "paired physical " + key + " differs")
    require(a["qa_passed"] is True and b["qa_passed"] is True, "failed five-gate result")
    if a["dry_raw"] == b["dry_raw"]:
        return "raw_exact"
    require(a["dry_peak_only"] is not None and a["dry_peak_only"] == b["dry_peak_only"],
            "unexplained internal dry FLOAT WAV difference")
    return "verified_peak_timestamp_only"


def gain_ge_five(a, b):
    return 100*b["median_ns_x2"] <= 95*a["median_ns_x2"]


def paired_mode(tmp, control, mode):
    shared = tmp/"common"
    shared.mkdir()
    dry, evidence, control_ns, candidate_ns = [], [], {}, {}
    with ExitStack() as stack:
        # Start/cold-check sequentially too: the other arm waits at its barrier.
        a = PairWorker(stack, control, tmp/"control", shared, mode)
        x = a.row("ready", 0)
        b = PairWorker(stack, ROOT, tmp/"candidate", shared, mode)
        y = b.row("ready", 0)
        require(x["source"] == str(control) and y["source"] == str(ROOT)
                and (x["fixture_sha"], x["runtime"]) == (y["fixture_sha"], y["runtime"]),
                "source root, paired fixture or runtime differs")
        print("MUSEWISH_EDIT_V50_PAIR_QA " + canonical(dict(mode=mode, phase="cold",
              control=x["g5"], candidate=y["g5"])).decode(), flush=True)
        dry.append(compare_physical(x["physical"], y["physical"]))
        for phase in ("phrase", "transaction"):
            control_ns[phase], candidate_ns[phase] = [], []
            for n in range(RUNS+1):
                control_first = (n + SURFACES.index(mode)) % 2 == 1
                first, second = (a, b) if control_first else (b, a)
                p, q = first.row(phase, n, True), second.row(phase, n, True)
                x, y = (p, q) if control_first else (q, p)
                require(x["input_sha"] == y["input_sha"], "paired actual HTTP input bytes differ")
                if phase == "phrase":
                    require((x["wave_sha"], x["frames"]) == (y["wave_sha"], y["frames"]),
                            "paired readonly phrase WAV/frames differ")
                    evidence.append([phase, n, x["input_sha"], x["wave_sha"], x["frames"]])
                else:
                    print("MUSEWISH_EDIT_V50_PAIR_QA " + canonical(dict(mode=mode, phase=phase, ordinal=n,
                          control=x["g5"], candidate=y["g5"])).decode(), flush=True)
                    dry.append(compare_physical(x["physical"], y["physical"]))
                    evidence.append([phase, n, x["input_sha"], x["physical"]["wet_wav"],
                                     x["physical"]["wet_pcm16"], x["physical"]["dry_pcm"],
                                     x["physical"]["gates"]])
                if mode == "punch":
                    (shared / (phase + "-" + str(n) + ".wav")).unlink()
                if n:
                    control_ns[phase].append(x["elapsed_ns"])
                    candidate_ns[phase].append(y["elapsed_ns"])
        for child in (a, b):
            row = child.row("done", 0, True)
            require(row.get("last_preview_matches_primer") is True, "missing primer/phrase parity")
            require(child.proc.wait(timeout=15) == 0, "paired worker did not terminate cleanly")
    aa, bb = ({phase:summarize(samples, phase=="phrase") for phase, samples in arm.items()}
              for arm in (control_ns, candidate_ns))
    at, bt = aa["transaction"], bb["transaction"]
    return dict(control=aa, candidate=bb, timed_order=dict(AB=12, BA=12),
                gain_pct=round(100*(1-bt["median_ns_x2"]/at["median_ns_x2"]), 4),
                gain_ge_five=gain_ge_five(at, bt),
                phrase_target_met=bb["phrase"]["median_under_target"],
                published_wet_wav_pcm_and_five_gates_exact=True,
                readonly_phrase_wav_exact=True,
                published_wav_pcm_gate_sha256=sha(canonical(evidence)),
                dry_float_raw_exact=dry.count("raw_exact"),
                dry_float_peak_time_only=dry.count("verified_peak_timestamp_only"))


def validate_large_pitch(row, step):
    """Independently verify the frozen diagnostic's confidence, absolute F0 and interval."""
    def real(value):
        return type(value) in (int, float) and math.isfinite(value)

    def frequency(value):
        return real(value) and 68 <= value <= 1100

    target = row.get("target")
    require(type(target) is int and 24 <= target <= 100, "invalid large-shift requested target")
    desired = 440 * 2**((target-69)/12)
    verdict = row["independent_f0"]
    require(verdict.get("qualified") is True and verdict.get("target_hz") == round(desired, 2),
            "independent physical waveform pitch did not qualify")
    details = row["physical_before"], row["physical_after"]
    for detail in details:
        windows = detail["windows"]
        require(len(windows) == 5 and len({win["center_frame"] for win in windows}) == 5
                and all(type(win["center_frame"]) is int and win["center_frame"] >= 0 for win in windows),
                "waveform pitch windows are not pinned")
        require(sum(frequency(win["harmonic_hz"]) and real(win["harmonic_power_covered"])
                    and .70 <= win["harmonic_power_covered"] <= 1 for win in windows) >= 3
                and sum(frequency(win["period_hz"]) and real(win["period_error"])
                        and 0 <= win["period_error"] <= .22 for win in windows) >= 3,
                "fewer than three confident target-blind voiced windows")
        harmonic, period = detail["harmonic_hz"], detail["period_hz"]
        require(frequency(harmonic) and frequency(period) and abs(12*math.log2(harmonic/period)) <= 1,
                "target-blind estimators disagree by more than one semitone")

    require([win["center_frame"] for win in details[0]["windows"]] ==
            [win["center_frame"] for win in details[1]["windows"]], "before/after wave windows moved")
    for key in ("harmonic_hz", "period_hz"):
        old, new = (detail[key] for detail in details)
        cents = round(1200*math.log2(new/desired), 1)
        interval = round(12*math.log2(new/old), 3)
        require(cents == verdict["cents_from_target"][key] and interval == verdict["actual_semitones"][key]
                and abs(cents) <= 100 and abs(interval-step) <= 1,
                "waveform did not physically achieve the selected target and interval")

    # The app meter is a distinct readback; it must remain finite and
    # unchanged between arms, but cannot override both physical estimators.
    before, after = row.get("before"), row.get("after")
    require(real(before) and real(after) and target == round(before)+step,
            "large-shift app meter or submitted fixture target is invalid")


def untimed_large_shift_check(tmp, control):
    """Reuse the frozen diagnostic's +/-7 real requests without scoring them."""
    tmp.mkdir()
    result = {}
    for option, step in (("--large-up", 7), ("--large-down", -7)):
        arms = []
        for root, name in ((control, "control"), (ROOT, "candidate")):
            place = tmp / (name + option)
            place.mkdir()
            worker = subprocess.run(
                (sys.executable, "-I", "-B", str(DRIVER), "--paired-large", option, str(root)),
                cwd=place, env=fresh_environment(place), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, timeout=150, check=True)
            require(0 < len(worker.stdout) <= WIRE, "invalid large-shift diagnostic record")
            row = json.loads(worker.stdout)
            require(row.pop("source", None) == str(root), "large-shift worker read the wrong source")
            print("MUSEWISH_EDIT_V50_PAIR_LARGE_G5 " + canonical(dict(arm=name, **row)).decode(), flush=True)
            require(row["semitones"] == step and row["preview_matches"] is True and set(row["gates"]) == GATES
                    and all(p is True for p in row["gates"].values()) and row["g5"]["passed"] is True,
                    "unscored large-shift QA rejected")
            validate_large_pitch(row, step)
            arms.append(row)
        keys = ("preview_sha256", "g5", "gates", "target", "before", "after", "physical_before",
                "physical_after", "independent_f0")
        require(all(arms[0][key] == arms[1][key] for key in keys),
                "large-shift G5, waveform probe or preview evidence differs")
        result[str(step)] = dict(g5_passed=True, preview_sha256=arms[0]["preview_sha256"],
                                 independent_f0=arms[0]["independent_f0"],
                                 app_meter_midi=dict(before=arms[0]["before"], after=arms[0]["after"],
                                                     target=arms[0]["target"]))
    return result


def pair_main(control, base, candidate):
    check_pair(control, base, candidate)
    summary = dict(schema="musewish/edit-v50-paired/1", control_sha=base, candidate_sha=candidate,
                   arms_per_runner=2, samples_per_arm_panel=RUNS, modes={},
                   driver_sha256=sha(DRIVER.read_bytes()), eligible_for_promotion=False, phrase_target_met=False)
    try:
        with TemporaryDirectory(prefix="muse-v50-paired-") as directory:
            summary["diagnostics_large_shift"] = untimed_large_shift_check(Path(directory)/"g5", control)
            for mode in SURFACES:
                place = Path(directory)/mode
                place.mkdir()
                summary["modes"][mode] = paired_mode(place, control, mode)
    except (EvidenceError, OSError, ValueError, subprocess.SubprocessError) as exc:
        summary["hard_gate"] = False
        summary["reason"] = str(exc) if type(exc) is EvidenceError else type(exc).__name__
        print("MUSEWISH_EDIT_V50_PAIR " + canonical(summary).decode(), flush=True)
        return 2
    check_pair(control, base, candidate)
    vals = summary["modes"].values()
    summary.update(hard_gate=True, phrase_target_met=all(r["phrase_target_met"] for r in vals),
                   ratchet_relative_met=all(r["gain_ge_five"] for r in vals))
    summary["eligible_for_promotion"] = (summary["phrase_target_met"] and summary["ratchet_relative_met"])
    print("MUSEWISH_EDIT_V50_PAIR " + canonical(summary).decode(), flush=True)
    return 0


def main():
    if len(sys.argv)==5 and sys.argv[1]=="--pair":
        return pair_main(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    if IS_LARGE:
        step = {"--large-up": 7, "--large-down": -7}.get(sys.argv[2])
        require(step is not None, "unknown untimed pitch-shift probe")
        out, sys.stdout = sys.stdout, sys.stderr
        result = observer.work("vocal-tune", Path.cwd().resolve(), large_shift=step)
        print(canonical(dict(source=str(SOURCE), **result)).decode(), file=out, flush=True)
        return 0
    require(IS_MEASURED and sys.argv[2] in SURFACES, "usage: --pair ABSOLUTE_CONTROL_DIR SHA_A SHA_B")
    root, shared = Path.cwd().resolve(), Path(sys.argv[3]).resolve(strict=True)
    require(shared.is_dir() and shared == root.parent/"common", "invalid pair fixture scratch")
    out, sys.stdout = sys.stdout, sys.stderr

    def exchange(phase, ordinal, **row):
        print(canonical(dict(phase=phase, ordinal=ordinal, **row)).decode(), file=out, flush=True)
        require(sys.stdin.buffer.readline(6) == b"next\n", "paired worker lost barrier")

    try:
        result = pair_work(sys.argv[2], root, exchange, shared)
        print(canonical(dict(phase="done", ordinal=0, last_preview_matches_primer=result)).decode(),
              file=out, flush=True)
    except EvidenceError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
