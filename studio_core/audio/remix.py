"""Generation-local dry stems. Only the committed manifest can authorize a reuse."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import io
import json
import math
import re
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf

from ..dry_ownership import (
    DryLeaf, DryOwnershipVersionError, active_owner_version, open_leaves, read_active_index,
    read_owned_take, require_legacy_index,
)
from ..job_progress import report
from ..safe_fs import directory_session, open_session_file, sha256_bytes as _hash, write_session_file, read_for_digest
from ._dry_owner_edit import _ChordProjectIdentity
from .mix_math import _library, sum_channels
from .studio_fx import _ChordPrefix, _ChordPrefixLookup

_source = ContextVar("remix_source", default=None)
_ownership = ContextVar("remix_dry_ownership", default=None)
_fx = OrderedDict()
_fx_lock = Lock()
_MAX_FX_BYTES = 448 * 1024 * 1024
_MAX_CHORD_PREFIX_BYTES = 80 * 1024 * 1024
_files = ThreadPoolExecutor(max_workers=10, thread_name_prefix="mix-file")
_MIX = {"gain_db", "pan", "solo", "mute", "eq_low_db", "eq_mid_db",
        "eq_high_db", "reverb_send", "sidechain_duck", "comp_amount",
        "deesser_amount", "reverb_predelay_ms", "vocal_pocket_duck"}


@contextmanager
def file_batch(limit):
    """Join every file operation before unpinning directories, even on failure."""
    if limit < 10:
        # Oversized files need a stricter per-request memory limit.
        with ThreadPoolExecutor(max_workers=limit, thread_name_prefix="mix-large") as pool:
            yield pool.submit
        return
    pending = []

    def submit(fn, *args):
        job = _files.submit(fn, *args)
        pending.append(job)
        return job

    try:
        yield submit
    finally:
        wait(pending)


@dataclass
class MixCandidate:
    specs: dict
    frames: int
    master: Future
    inputs: Future
    checks: Future
    changed: dict[str, Future]
    expected_stems: dict[str, str]
    accepted: bool = False


def _plan(pool, root, cred, bp, rate, qa, owner_run=None):
    """Speculate only after the request has supplied a complete project snapshot.

    Only the input reader opens committed files. Nothing writes to disk
    until the stage lease, input digests and full dry key are confirmed.
    """
    from .offline_synth import _channel_gains, normalize_and_limit_master, encode_stereo_wav
    if (bp is None or bp.game_loop_mode or not root or not cred.get("dry_digest")
            or cred.get("engine_mode") not in ("symbolic_whitebox","openvoice_v2","cosyvoice_2","ace_step_1_5",
                                               "remote_gpu","remote_cosyvoice_2","remote_openvoice_v2")
            or cred.get("sample_rate") != rate
            or cred.get("generation_id") != root.name
            or not re.fullmatch(r"gen_\d{8}_\d{6}_[0-9a-f]{8}", root.name)):
        return None
    # Only the trusted publisher below may carry a versioned index alias.
    if active_owner_version(cred) is not None and owner_run is None:
        return None
    digest = cred["dry_digest"]
    by_name = {spec.name: spec for spec in bp.tracks_mix}
    names = dict.fromkeys(("vocal", "chords", "bass", "drums", "arp", *by_name))
    if (len(names) != len(by_name) or len(names) != len(bp.tracks_mix) or len(names) > 24
            or names.keys() != cred.get("stems", {}).keys()):
        return None
    specs = {name: by_name[name] for name in names}
    seconds = bp.total_bars() * bp.beats_per_bar() * (60.0 / max(48, bp.bpm))
    frames = max(256, int(round(seconds * rate))) + int(rate * .35)
    with _fx_lock:
        try:
            bed = _fx[(digest, "ambience")]
            _fx.move_to_end((digest, "ambience"))
            channels = {}
            for n, spec in specs.items():
                key = (digest, n, *_effects(spec,bp))
                channels[n] = _fx.get(key)
                if channels[n] is not None:
                    _fx.move_to_end(key)
        except KeyError:
            return None
    missing = {name for name, data in channels.items() if data is None}
    if len(missing)>3 or any(x.shape != (frames,2) or x.dtype != np.float64
                             for x in [bed,*channels.values()] if x is not None):
        return None
    solo = any(s.solo for s in specs.values())
    inputs = pool.submit(_verify_inputs, root, cred, specs, frames, missing, owner_run)
    from .mix_math import automate_fader
    from .automation import master_bus
    # Share post-FX automation between WAV stem encoding and ordered bus summation.
    jobs = {n:pool.submit(automate_fader,channels[n],rate,bp,n)
            for n in specs if n not in missing and
            any(bp.automation_lanes.get(n,{}).get(k) for k in ("volume","pan"))}
    def scaled(n):
        return jobs[n].result() if n in jobs else automate_fader(channels[n],rate,bp,n)
    def gains(n):
        if bp.automation_lanes.get(n,{}).get("pan"):
            return (10**(specs[n].gain_db/20),)*2
        return _channel_gains(specs[n])
    def compute():
        if missing:
            from .studio_fx import envelope, process_strip
            _, _, _, dry, edits, kicks = inputs.result()
            pocket = envelope(dry,rate) if bp.vocal_gender != "instrumental" and any(
                specs[n].role in ("chords","rhythm","arp") for n in missing) else None
            for name in missing:
                spec = specs[name]
                raw = dry if name == "vocal" else edits[name]
                key = (digest,name,*_effects(spec,bp))
                channel = process_strip(raw,rate,spec,kicks,pocket,bp)
                channel.flags.writeable = False
                channels[name] = channel
                _remember(key,channel)
        active = [(scaled(n), *gains(n)) for n, s in specs.items() if (s.solo if solo else not s.mute)]
        bus = master_bus(sum_channels(bed, active),rate,bp)
        master = normalize_and_limit_master(bus, rate, reuse_input=True, preset=bp.master_preset)
        delta = round(float(np.max(np.abs(master[0] - master[-1]))), 6)
        return encode_stereo_wav(master, rate), delta, bus

    def evaluate():
        # The gate sees the exact quantized samples about to be published.
        # Its digest must match the independent post-fsync read of master.wav.
        raw, _, scratch = result.result()
        ints = np.frombuffer(raw, dtype="<i2", offset=44).reshape(frames, 2)
        pcm = np.multiply(ints, 1.0 / 32768, dtype=np.float64, out=scratch)
        digest_task = _files.submit(_hash,raw)
        report = qa(blueprint=bp, audio_or_wav_path=pcm, sample_rate=rate,
                    vocal_analysis=voice, engine_mode=str(cred.get("engine_mode") or "symbolic_whitebox"))
        return digest_task.result(),report

    def evaluate_voice():
        from ..audio_qa_gate import measure_vocal_clarity
        _, _, files, dry, _, _ = inputs.result()
        tracks = {n: np.frombuffer(changed[n].result()[0] if n in changed else data,
                                  dtype="<i2",offset=44).reshape(-1,2) for n,data in files.items()}
        return measure_vocal_clarity(bp, rate, dry, tracks, engine_mode=str(cred.get("engine_mode") or "symbolic_whitebox"))

    def encode_changed(name):
        # No in-place edits. Clipped stems must never feed the master bus.
        if name in missing:
            result.result()
        raw = encode_stereo_wav(scaled(name), rate, stem_gain=gains(name))
        return raw, _hash(raw)

    result = pool.submit(compute)
    old = cred.get("mix_signatures", {})
    changed = {n: pool.submit(encode_changed, n)
               for n, signature in mix_signatures(bp).items() if old.get(n) != signature}
    voice = pool.submit(evaluate_voice)
    checks = pool.submit(evaluate)
    return MixCandidate(specs, frames, result, inputs, checks, changed, {})


@contextmanager
def remix_source(root: Path | None, credential: dict | None, *, blueprint=None, rate=0, qa=None,
                 owner_run=None, allow_plan=True):
    with ThreadPoolExecutor(max_workers=6, thread_name_prefix="mix-plan") as pool:
        from .live_recorder import pending
        plan = (_plan(pool, root, credential or {}, blueprint, rate, qa, owner_run)
                if allow_plan and qa and not pending.get() else None)
        token = _source.set((root, credential or {}, plan))
        ownership_token = _ownership.set(owner_run)
        try:
            yield plan
        finally:
            _ownership.reset(ownership_token)
            _source.reset(token)


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()


WIDE_CHORD_POCKET_SIGNATURE = "wide-vocal-pocket/1"


def mix_signatures(blueprint, *, wide_chord_pocket=False):
    # M/S only changes the sum. Stems contain the post-gain, post-pan channel.
    signatures = {track.name: _hash(_encode([track.gain_db, track.pan, blueprint.automation_lanes.get(track.name), *_effects(track,blueprint)]))
                  for track in blueprint.tracks_mix}
    if wide_chord_pocket:
        # Only this wet receipt changes domain. The next ordinary fast mix
        # must re-encode chords even when its only UI edit was another fader.
        signatures["chords"] = _hash(_encode([WIDE_CHORD_POCKET_SIGNATURE, signatures["chords"]]))
    return signatures


def _effects(spec, bp):
    lanes = bp.automation_lanes.get(spec.name,{})
    automation = tuple(tuple((p["beat"],p["value"]) for p in lanes.get(k,()))
                       for k in ("filter_cutoff","reverb_send"))
    return (spec.eq_low_db, spec.eq_mid_db, spec.eq_high_db, spec.reverb_send, spec.sidechain_duck,
            spec.comp_amount, spec.deesser_amount, spec.reverb_predelay_ms, spec.vocal_pocket_duck, automation)


def _read(directory, name, cap):
    with open_session_file(directory, name, max_bytes=cap) as fh:
        return fh.read(cap + 1)


@contextmanager
def _source_handles(root, credential):
    # The dry owner is always a direct sibling, never a chain of relative
    # paths. Only the controlled commit service retains this generation.
    with ExitStack() as paths:
        parent = paths.enter_context(directory_session(root.parent))
        source = paths.enter_context(parent.directory((root.name,)))
        owner = credential.get("dry_generation") or root.name
        origin = source
        if owner != root.name:
            if not re.fullmatch(r"gen_\d{8}_\d{6}_[0-9a-f]{8}", owner):
                raise ValueError("Invalid dry generation")
            origin = paths.enter_context(parent.directory((owner,)))
        dry = paths.enter_context(origin.directory(("dry",)))
        wet = paths.enter_context(source.directory(("stems",)))
        yield dry, wet, owner


@contextmanager
def _dry_inputs(root, cred, names=None, owner_run=None):
    """Pin the wet generation and one same-project audio directory for a read."""
    if owner_run is not None:
        if root.name != cred.get("generation_id") or root.parent.name != "audio":
            raise ValueError("Dry ownership source is not in the selected project")
        with owner_run.verified_source(cred, names) as (audio, index):
            with audio.directory((root.name, "stems")) as wet:
                yield None, wet, index.generation, index, audio
        return
    if active_owner_version(cred) is None:
        with _source_handles(root, cred) as (dry, wet, owner):
            yield dry, wet, owner, None, None
        return
    if root.name != cred.get("generation_id") or root.parent.name != "audio":
        raise ValueError("Active dry owner isn't in the selected audio project")
    with directory_session(root.parent) as audio:
        index = read_active_index(audio, cred, expected_tracks=names)
        with audio.directory((root.name, "stems")) as wet:
            yield None, wet, index.generation, index, audio


def _verify_inputs(root, cred, specs, frames, missing=(), owner_run=None):
    """Read the immutable input generation while the commit worker checks the lease."""
    with _dry_inputs(root, cred, specs, owner_run) as (dry, wet, owner, index, audio), ExitStack() as reads:
        if index is None:
            data = _read(dry, "index.json", 1024 * 1024)
            if _hash(data) != cred["dry_digest"]:
                raise ValueError("Dry index changed")
            meta = json.loads(data)
            require_legacy_index(meta)
            if set(meta["files"]) != set(specs):
                raise ValueError("Dry track list changed")
        else:
            meta = index.mutable_metadata()
            read_owned = reads.enter_context(open_leaves(audio, index, index.tracks.values()))

        def check_dry(n):
            if index is not None:
                raw = read_owned(index.tracks[n], frames * 8 + 4096)
            else:
                with open_session_file(dry, n + ".wav") as f:
                    raw = read_for_digest(f, limit=frames * 8 + 4096)
                if _hash(raw) != meta["files"][n]:
                    raise ValueError("Dry SHA-256 mismatch")
            if n == "vocal" or n in missing:
                dtype = "float64" if n in missing else "float32"
                samples, sr = sf.read(io.BytesIO(raw), dtype=dtype, always_2d=True)
                if index is not None and (samples.shape != (frames, 2) or sr != cred.get("sample_rate")):
                    raise ValueError("Mismatched owned dry stem PCM")
                return samples

        def read_stem(n):
            raw = _read(wet, n + ".wav", frames * 4 + 4096)
            if _hash(raw) != cred["stems"][n]["sha256"]:
                raise ValueError("Stem SHA-256 mismatch")
            return raw

        workers = max(2, (260 << 20) // (frames * 8))
        with file_batch(workers) as submit:
            # Overlap the larger dry reads with the shorter wet files.
            dry_checks = [submit(check_dry,n) for n in specs]
            files = {n: submit(read_stem,n) for n in specs}
            for task in dry_checks:
                task.result()
            edits = {n: task.result() for n,task in zip(specs,dry_checks) if n in missing}
            return (meta["key"], owner, {n: job.result() for n, job in files.items()},
                    dry_checks[0].result(), edits, meta["kicks"])


@dataclass(frozen=True, slots=True)
class _OwnedChordInput:
    project: _ChordProjectIdentity
    leaf: DryLeaf
    rate: int
    frames: int


@dataclass(frozen=True, slots=True)
class _ChordPrefixKey:
    source: _OwnedChordInput
    eq_comp_pocket: tuple[str, str, str, str, str]
    math_mode: str = "portable-scipy-v1"


_chord_prefix: tuple[_ChordPrefixKey, _ChordPrefix] | None = None


def _chord_headroom_locked() -> int:
    # Existing digest aliases reuse the exact same retained ndarray.
    # Keep the original key-based LRU unchanged; charge physical bytes here.
    resident = {id(value): value.nbytes for value in _fx.values()}
    return min(_MAX_CHORD_PREFIX_BYTES, _MAX_FX_BYTES - sum(resident.values()))


def _prune_fx_locked():
    global _chord_prefix
    while sum(x.nbytes for x in _fx.values()) > _MAX_FX_BYTES:
        _fx.popitem(last=False)
    if _chord_prefix is not None:
        key, saved = _chord_prefix
        room = _chord_headroom_locked()
        if saved.nbytes > room:
            # Keep preprocessed samples if they alone fit; rebuild the full
            # zero-state SOS normally. Never displace an ordinary FX entry.
            if saved.channel is not None and saved.channel.nbytes <= room:
                _chord_prefix = (key, _ChordPrefix(saved.channel, None))
            else:
                _chord_prefix = None


def _use_chord_prefix(key, source, build) -> _ChordPrefix:
    global _chord_prefix
    with _fx_lock:
        if _chord_prefix is not None and _chord_prefix[0] == key:
            return _chord_prefix[1]
    made = build()
    with _fx_lock:
        if _chord_prefix is not None and _chord_prefix[0] == key:
            return _chord_prefix[1]
        room = _chord_headroom_locked()

        def fits(value):
            return (value is not None and value is not source and value.nbytes <= room
                    and value.dtype == np.float64 and value.shape == source.shape
                    and (value.flags.c_contiguous or value.flags.f_contiguous))

        if not (fits(made.channel) or fits(made.band)):
            return made
        # Drop the previous optional owner before allocating replacement copies.
        _chord_prefix = None

        def retain(value):
            nonlocal room
            if not fits(value):
                return None
            private = value.copy(order="K")
            private.flags.writeable = False
            room -= private.nbytes
            return private
        ch = retain(made.channel)
        band = retain(made.band)
        if ch is not None or band is not None:
            _chord_prefix = (key, _ChordPrefix(ch, band))
    return made


def _remember(key, retained):
    with _fx_lock:
        _fx[key] = retained
        _prune_fx_locked()


class DryCache:
    def __init__(self, directory, bp, rate, swing, tts):
        self.replacement = None
        self._owned_chord: _OwnedChordInput | None = None
        self.dir = directory
        self.bp = bp
        self.rate = rate
        self.digest = None
        self.dry_generation = None
        self.rejected = False
        self.hit = False
        self.key = None
        if _source.get() is None:
            return
        matrix = bp.to_dict(copy_notes=False)
        matrix.pop("master_preset", None)
        matrix.pop("automation_lanes", None)
        for track in matrix["tracks_mix"]:
            for key in _MIX:
                track.pop(key, None)
        self.key = _hash(_encode(["dry-v3", matrix, rate, swing, tts]))

    def restore(self, names, frames):
        self._owned_chord = None
        if self.replacement:
            return self.replacement
        if not self.key or self.rejected:
            return None
        root, credential, _ = _source.get()
        expected = credential.get("dry_digest")
        if not root or not expected:
            return None
        owner_run = _ownership.get()
        try:
            with _dry_inputs(root, credential, names, owner_run) as (dry, wet, _, index, audio), ExitStack() as reads:
                read_owned = (reads.enter_context(open_leaves(audio, index, index.tracks.values()))
                              if index is not None else None)
                return self._restore_pinned(dry, wet, credential, expected, names, frames,
                                            index=index, audio=audio, read_owned=read_owned, owner_run=owner_run)
        except DryOwnershipVersionError:
            raise
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            from .live_recorder import pending
            if pending.get() or credential.get("performance") or "dry_owner_schema" in credential:
                raise ValueError("实录来源校验失败，已保留原工程") from None
            return None

    def _restore_pinned(self, dry, stems, credential, expected, names, frames, *,
                        index=None, audio=None, read_owned=None, owner_run=None):
        if index is None:
            data = _read(dry, "index.json", 1024 * 1024)
            if _hash(data) != expected:
                return None
            meta = json.loads(data)
            require_legacy_index(meta)
        else:
            meta = index.mutable_metadata()
            if owner_run is None:
                # A materializer must describe its actual local files, never
                # publish an unmarked alias to the protected owner index.
                for key in ("owner_schema", "track_owners", "take_owners"):
                    meta.pop(key, None)
                data = _encode(meta)
                expected = _hash(data)
        if meta["key"] != self.key or set(meta["files"]) != set(names):
            if index is not None:
                raise ValueError("Versioned dry source changed")
            return None
        from .live_recorder import pending, copy_takes, update_take_metadata, wav as encode
        edit = pending.get()
        clip = clip_digest = None
        if owner_run is None:
            resolve_take = (lambda digest: read_owned_take(audio, index, digest)) if index is not None else None
            if resolve_take is None:
                copy_takes(dry, self.dir, meta, edit)
            else:
                copy_takes(dry, self.dir, meta, edit, read_verified_take=resolve_take)
        elif edit:
            if owner_run.edit is None or owner_run.edit.track != edit["track"]:
                raise ValueError("Dry edit does not match the staged proof")
            _, clip, clip_digest = update_take_metadata(meta, edit)

        def restore_one(name):
            wet = _read(stems, f"{name}.wav", frames * 4 + 4096)
            if _hash(wet) != credential["stems"][name]["sha256"]:
                raise ValueError("Stale wet stem")
            if index is not None:
                wav = read_owned(index.tracks[name], frames * 8 + 4096)
            else:
                wav = _read(dry, f"{name}.wav", frames * 8 + 4096)
                if _hash(wav) != meta["files"][name]:
                    raise ValueError("Stale dry stem")
            samples, sr = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
            if samples.shape != (frames, 2) or sr != self.rate:
                raise ValueError("Mismatched dry stem format")
            if edit and name == edit["track"]:
                samples = edit["samples"]
                if samples.shape != (frames,2) or not np.isfinite(samples).all():
                    raise ValueError("Invalid dry edit")
                wav = encode(samples,self.rate)
                meta["files"][name] = _hash(wav)
            if owner_run is None or edit and name == edit["track"]:
                write_session_file(self.dir, f"dry/{name}.wav", lambda f: f.write(wav))
            return samples

        restored = {}
        workers = min(4, max(1, (384 << 20) // max(1, frames * 20)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="remix") as pool:
            for i, (name, samples) in enumerate(zip(names, pool.map(restore_one, names))):
                report(.05 + .3 * i / len(names), f"校验干声 {i+1}/{len(names)}")
                restored[name] = samples
        if owner_run is not None:
            vocal = restored["vocal"].astype(np.float64)
            vocal.flags.writeable = False
            if edit:
                expected = owner_run.write_edit(self.dir, index, meta, edit["track"], clip, clip_digest, vocal)
                project = getattr(owner_run, "_chord_cache_project", None)
                leaf = index.tracks.get("chords")
                if edit["track"] == "vocal" and project is not None and leaf is not None:
                    # All original read_owned digests and exact format checks passed above.
                    self._owned_chord = _OwnedChordInput(project, leaf, self.rate, frames)
            else:
                owner_run.accept_alias(credential, index.generation, vocal)
            self.dry_generation = owner_run.owner
        elif edit:
            data = _encode(meta)
            expected = _hash(data)
        if edit:
            edit["takes"] = {k:len(v) for k,v in meta.get("takes",{}).items()}
            # Reuse only channels independent of the changed input.
            with _fx_lock:
                for key, samples in list(_fx.items()):
                    if key[0] != credential["dry_digest"] or key[1] == edit["track"]:
                        continue
                    if edit["track"] == "vocal" and any(
                        t.name == key[1] and t.role in ("chords","arp","rhythm") for t in self.bp.tracks_mix):
                        continue
                    _fx[(expected,*key[1:])] = samples
                _prune_fx_locked()
        if owner_run is None:
            write_session_file(self.dir, "dry/index.json", lambda f: f.write(data))
        self.digest, self.hit = expected, True
        return restored, meta["kicks"]

    def hot_master(self, stems):
        """Authorize the speculative mix only after both source SHA-256 sets pass."""
        if not self.key:
            return None
        _, cred, plan = _source.get()
        if plan is None:
            return None
        report(.08, "校验干声与分轨 SHA-256")
        owner_run = _ownership.get()
        try:
            key, owner, sources, *_ = plan.inputs.result()
        except (OSError, ValueError, KeyError, TypeError):
            if owner_run is not None:
                raise ValueError("干声来源校验失败，已保留原工程") from None
            self.rejected = True
            return None
        if key != self.key:
            if owner_run is not None:
                raise ValueError("编曲已改变，请先渲染完整母带")
            self.rejected = True
            return None

        def publish_stem(n):
            if n in plan.changed:
                raw, expected = plan.changed[n].result()
            else:
                raw, expected = sources[n], cred["stems"][n]["sha256"]
            write_session_file(stems, n + ".wav", lambda f: f.write(raw))
            return expected

        report(.52, "混合声道与限制真峰值")
        with file_batch(10) as submit:
            writes = {n: submit(publish_stem, n) for n in plan.specs}
            raw = plan.master.result()[0]
            write_session_file(self.dir, "master.wav", lambda f: f.write(raw))
            plan.expected_stems = {n: task.result() for n, task in writes.items()}
        self.digest, self.dry_generation, self.hit = cred["dry_digest"], owner, True
        if owner_run is not None:
            owner_run.accept_alias(cred, owner)
        plan.accepted = True
        return plan

    def save(self, buffers, kicks):
        if not self.key or self.hit:
            return
        files = {}
        for i, (name, samples) in enumerate(buffers.items()):
            report(.49 + .06 * i / len(buffers), f"写入干声 {i+1}/{len(buffers)}")
            buf = io.BytesIO()
            sf.write(buf, samples, self.rate, format="WAV", subtype="FLOAT")
            data = buf.getvalue()
            files[name] = _hash(data)
            write_session_file(self.dir, f"dry/{name}.wav", lambda f: f.write(data))
        data = _encode(dict(key=self.key, kicks=kicks, files=files))
        self.digest = _hash(data)
        write_session_file(self.dir, "dry/index.json", lambda f: f.write(data))

    def _chord_prefix_for(self, raw, spec, pocket) -> _ChordPrefixLookup | None:
        source = self._owned_chord
        if (source is None or spec.name != "chords" or spec.role != "chords"
                or self.bp.game_loop_mode or self.bp.vocal_gender == "instrumental"
                or not spec.vocal_pocket_duck or pocket is None
                or type(raw) is not np.ndarray or raw.shape != (source.frames, 2)
                or raw.dtype != np.float64 or not raw.flags.c_contiguous
                or raw.nbytes == 0 or raw.nbytes > _MAX_CHORD_PREFIX_BYTES
                or pocket.shape != (source.frames,) or pocket.dtype != np.float64
                or self.rate != source.rate or _library() is not None):
            return None
        settings = (spec.eq_low_db, spec.eq_mid_db, spec.eq_high_db,
                    spec.comp_amount, spec.vocal_pocket_duck)
        if not all(math.isfinite(value) for value in settings):
            return None
        low, mid, high, comp, depth = (float(value).hex() for value in settings)
        key = _ChordPrefixKey(source, (low, mid, high, comp, depth))
        return lambda build: _use_chord_prefix(key, raw, build)

    def channel(self, spec, render):
        """Retain pre-fader DSP only for verified dry data with identical effect settings."""
        return self._cached((self.digest, spec.name, *_effects(spec,self.bp)), render)

    def ambience(self, render):
        return self._cached((self.digest, "ambience"), render)

    def _cached(self, key, render):
        if not self.digest:
            return render()
        with _fx_lock:
            existing = _fx.get(key)
            if existing is not None:
                _fx.move_to_end(key)
        if existing is not None:
            return existing.copy()
        samples = render()
        if samples.nbytes <= _MAX_FX_BYTES:
            retained = np.ascontiguousarray(samples).copy()
            retained.flags.writeable = False
            _remember(key,retained)
        return samples

