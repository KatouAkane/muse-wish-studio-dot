"""Multi-Format Deliverable Export Suite (A4 Printable Lead Sheet, Rotating Vinyl Card & Stem ZIP).

100% Offline Self-Contained & MIT Clean-Room:
1. `lead_sheet.html`: A4 print-ready numbered Jianpu (`MusePattern`) + chord grid + trilingual phonetic
   alignment + monochrome/color-compatible engraving CSS.
2. `lyric_card.html`: Obsidian-Aurora interactive rotating 33⅓ RPM vinyl lyric card synced to `<audio>`
   or standalone beat-clock timer, with zero external CDN dependencies.
3. `export_project_bundle`: Packages `master.wav`, dynamic `stems/*.wav` (plus `game_layers/*.wav`),
   `song.mid`, `lead_sheet.html`, `lyric_card.html`, `prompt_tags.txt`, `blueprint.json`,
   `score.musicxml`, `lyrics.lrc`, `qa_report.json` and provenance into a verified release bundle.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import sys
import uuid
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

import soundfile as sf

from ..audio.engine_router import AudioEngineRouter
from ..audio.offline_synth import DEFAULT_SAMPLE_RATE, canonical_pcm16_info
from ..audio.remix import file_batch
from ..audio_qa_gate import compute_blueprint_hash, run_audio_qa_gate
from ..models import QAReport, SectionSpec, WishBlueprint, quarter_beats_per_bar, utc_now_iso
from ..job_progress import report
from .score import lyrics_lrc, musicxml
from ..safe_fs import (
    assert_safe_descendant,
    assert_safe_root_dir,
    directory_session,
    open_session_file,
    sha256_bytes, read_for_digest,
    replace_session_entry,
    is_reparse_or_symlink,
    write_session_file,
    safe_read_bytes,
    safe_read_text,
    safe_write_text_atomic,
    safe_write_via_callback_atomic,
)
from ..wish_composer import notes_to_musepattern
from .midi_writer import build_blueprint_midi_bytes

REQUIRED_STEM_NAMES: tuple[str, ...] = ("vocal", "chords", "bass", "drums", "arp")
REQUIRED_GAME_LAYER_NAMES: tuple[str, ...] = ("calm", "tension", "combat")
_SAFE_TRACK_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")


def expected_stem_names_for_blueprint(blueprint: WishBlueprint) -> tuple[str, ...]:
    """Returns canonical 5 stems plus any explicitly declared valid tracks in `blueprint.tracks_mix` (no blind rglob)."""
    names = list(REQUIRED_STEM_NAMES)
    seen = set(names)
    for tr in blueprint.tracks_mix or []:
        tname = str(tr.name or "").strip()
        if tname and tname not in seen and _SAFE_TRACK_NAME_RE.match(tname):
            seen.add(tname)
            names.append(tname)
    return tuple(names[:24])


class QAEvaluationError(RuntimeError):
    """Raised when deterministic 4-Gate QA fails with an unexpected I/O or runtime exception."""


def _inspect_wav_digest(
    root_dir: Path, rel_path: str, *, directory=None, stream_canonical: bool = False,
) -> dict[str, Any]:
    """Reads WAV header metadata and SHA-256 digest through a single verified handle."""
    if directory is None:
        raw = safe_read_bytes(root_dir, rel_path)
    else:
        with open_session_file(directory, rel_path) as stream:
            if stream_canonical:
                return _read_staged_wav_digest(stream, rel_path, True)
            raw = read_for_digest(stream)
    return _wav_digest(raw, rel_path)


def _wav_digest(raw, rel_path):
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Invalid WAV container at '{rel_path}'.")
    fmt = canonical_pcm16_info(raw[:44])
    if fmt and fmt[1] == len(raw) - 44:
        rate, frames, channels = fmt[0], fmt[1] // 4, 2
    else:
        info = sf.info(io.BytesIO(raw))
        rate, frames, channels = int(info.samplerate), int(info.frames), int(info.channels)
    return _wav_digest_record(sha256_bytes(raw), len(raw), rate, frames, channels)


def _wav_digest_record(sha: str, size: int, rate: int, frames: int, channels: int) -> dict[str, Any]:
    return {
        "sha256": sha,
        "bytes": size,
        "sample_rate": rate,
        "frames": frames,
        "channels": channels,
        "duration_sec": round(float(frames) / max(1, rate), 4),
    }


def _read_staged_wav_digest(stream: BinaryIO, rel_path: str, stream_canonical: bool) -> dict[str, Any]:
    """Hash a pinned, fully staged canonical WAV from disk in bounded chunks."""
    if not stream_canonical:
        return _wav_digest(read_for_digest(stream), rel_path)
    size = os.fstat(stream.fileno()).st_size
    if size < 44:
        return _wav_digest(read_for_digest(stream), rel_path)
    header = stream.read(44)
    if len(header) != 44:
        raise ValueError("Audio file length changed")
    fmt = canonical_pcm16_info(header) if header[:4] == b"RIFF" and header[8:12] == b"WAVE" else None
    if fmt is None or fmt[1] != size - 44:
        # All other envelopes remain under the old WAV parser, using the same handle.
        stream.seek(0)
        raw = read_for_digest(stream)
        if len(raw) != size or raw[:44] != header:
            raise ValueError("Audio file length changed")
        return _wav_digest(raw, rel_path)

    rate, payload = fmt
    sha = hashlib.sha256(header)
    block = memoryview(bytearray(min(256 << 10, payload)))
    left = payload
    while left:
        chunk = block[:min(len(block), left)]
        if stream.readinto(chunk) != len(chunk):
            raise ValueError("Audio file length changed")
        sha.update(chunk)
        left -= len(chunk)
    if stream.read(1) or os.fstat(stream.fileno()).st_size != size:
        raise ValueError("Audio file length changed")
    return _wav_digest_record(sha.hexdigest(), size, rate, payload // 4, 2)


def build_render_credential(
    blueprint: WishBlueprint,
    audio_dir: str | Path,
    *,
    engine_mode: str = "symbolic_whitebox",
    requested_engine: str | None = None,
    sample_rate: int | None = None,
    scope: str = "audio",
    generation_id: str = "",
    active_variant: str = "A",
    provenance: dict[str, Any] | None = None,
    stream_canonical_wavs: bool = False,
) -> dict[str, Any]:
    """Builds a verifiable render credential binding blueprint, engine, sample rate, and WAV SHA-256 digests."""
    stream_canonical = stream_canonical_wavs and sys.platform == "linux"
    root = Path(os.path.abspath(audio_dir))
    # One validated handle tree, including the manifest write. No per-track
    # absolute path probes or second opens after checking a directory entry.
    with directory_session(root) as directory:
        # Keep all parent handles pinned until the last read completes. The
        # master and stems are independent, including their SHA-256 passes.
        with ExitStack() as stack:
            def folder_handle(folder):
                try:
                    return stack.enter_context(directory.directory((folder,)))
                except FileNotFoundError:
                    return None

            stream = stack.enter_context(open_session_file(directory, "master.wav"))
            stems_dir, layers_dir = folder_handle("stems"), folder_handle("game_layers")
            size = max(1, os.fstat(stream.fileno()).st_size)
            workers = min(10, max(1, (128 << 20) // size))
            submit = stack.enter_context(file_batch(workers))
            master = submit(_read_staged_wav_digest, stream, "master.wav", stream_canonical)

            def inspect(parent, name):
                try:
                    return _inspect_wav_digest(
                        root, name + ".wav", directory=parent, stream_canonical=stream_canonical,
                    )
                except FileNotFoundError:
                    return None

            def collect(parent, names):
                if parent is None:
                    return {}
                return {n: submit(inspect, parent, n) for n in names}

            def records(folder, pending):
                return {n: {"rel": f"{folder}/{n}.wav", **meta}
                        for n, task in pending.items() if (meta := task.result()) is not None}

            stems = collect(stems_dir, expected_stem_names_for_blueprint(blueprint))
            layers = collect(layers_dir, REQUIRED_GAME_LAYER_NAMES)
            master_meta = master.result()
            actual_sr = int(master_meta["sample_rate"])
            if sample_rate is not None and actual_sr != int(sample_rate) and engine_mode == "symbolic_whitebox":
                raise ValueError(f"Rendered master sample rate {actual_sr} Hz does not match requested {sample_rate} Hz.")
            stems_meta = records("stems", stems)
            layers_meta = records("game_layers", layers)

        credential = {
            "schema_version": 2,
            "scope": scope,
            "generation_id": str(generation_id or ""),
            "active_variant": str(active_variant or "A"),
            "blueprint_hash": compute_blueprint_hash(blueprint),
            "engine_mode": str(engine_mode),
            "requested_engine": str(requested_engine or engine_mode),
            "sample_rate": actual_sr,
            "requested_sample_rate": int(sample_rate) if sample_rate is not None else actual_sr,
            "game_loop_mode": bool(blueprint.game_loop_mode),
            "master": {"rel": "master.wav", **master_meta},
            "stems": stems_meta,
            "game_layers": layers_meta,
            "rendered_at": utc_now_iso(),
        }
        for field in ("acoustic_sample_packs","neural_model_checkpoints"):
            credential[field] = (provenance or {}).get(field,[])
        encoded = json.dumps(credential, ensure_ascii=False, indent=2).encode("utf-8")
        write_session_file(directory, "render_manifest.json", lambda stream: stream.write(encoded))
        return credential


def verify_render_credential_detailed(
    audio_dir: str | Path,
    *,
    expected_blueprint_hash: str,
    expected_sample_rate: int,
    expected_engine_mode: str | None = None,
    credential: dict[str, Any] | None = None,
    require_game_layers: bool = False,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Verifies master, canonical 5-stem set, optional game layers, blueprint hash, engine, and SHA-256."""
    try:
        root = assert_safe_root_dir(audio_dir, allow_missing=False)
    except Exception:
        return False, "audio_dir_missing_or_unsafe", None

    cred = credential
    if cred is None:
        try:
            cred = json.loads(safe_read_text(root, "render_manifest.json", max_bytes=2 * 1024 * 1024))
        except FileNotFoundError:
            return False, "render_manifest_missing", None
        except Exception:
            return False, "render_manifest_corrupt", None

    if not isinstance(cred, dict):
        return False, "render_manifest_invalid", None
    if cred.get("blueprint_hash") != expected_blueprint_hash:
        return False, "blueprint_hash_mismatch", None
    if int(cred.get("sample_rate", -1)) != int(expected_sample_rate):
        return False, "sample_rate_mismatch", None
    if expected_engine_mode is not None:
        c_eng = str(cred.get("engine_mode", ""))
        c_req = str(cred.get("requested_engine", c_eng))
        if expected_engine_mode != c_eng and expected_engine_mode != c_req:
            return False, "engine_mode_mismatch", None

    try:
        with directory_session(root) as directory:
            return _verify_wavs(root, directory, cred, expected_sample_rate, require_game_layers)
    except (OSError, ValueError):
        return False, "audio_dir_missing_or_unsafe", None


def _verify_wavs(root, directory, cred, expected_sample_rate, require_game_layers):
    master_rec = cred.get("master") or {}
    master_rel = str(master_rec.get("rel", "master.wav"))
    if master_rel != "master.wav":
        return False, "master_rel_invalid", None
    try:
        actual_master = _inspect_wav_digest(root, master_rel, directory=directory)
    except FileNotFoundError:
        return False, "master_wav_missing", None
    except Exception:
        return False, "master_wav_unreadable", None

    if actual_master["sha256"] != master_rec.get("sha256"):
        return False, "master_sha256_mismatch", None
    if actual_master["sample_rate"] != int(expected_sample_rate):
        return False, "master_actual_sample_rate_mismatch", None
    if actual_master["frames"] != int(master_rec.get("frames", -1)):
        return False, "master_frames_mismatch", None

    stems_map = cred.get("stems") or {}
    if not isinstance(stems_map, dict) or not stems_map:
        return False, "stems_missing_in_credential", None
    missing_req = [s for s in REQUIRED_STEM_NAMES if s not in stems_map]
    if missing_req:
        return False, f"required_stems_missing:{','.join(missing_req)}", None
    for stem_name, stem_rec in stems_map.items():
        if not _SAFE_TRACK_NAME_RE.match(str(stem_name)):
            return False, f"stem_name_invalid:{stem_name}", None
        expected_rel = f"stems/{stem_name}.wav"
        srel = str((stem_rec or {}).get("rel", expected_rel))
        if srel != expected_rel:
            return False, f"stem_rel_invalid:{stem_name}", None
        try:
            actual_s = _inspect_wav_digest(root, srel, directory=directory)
        except FileNotFoundError:
            return False, f"stem_missing:{stem_name}", None
        except Exception:
            return False, f"stem_unreadable:{stem_name}", None
        if actual_s["sha256"] != stem_rec.get("sha256"):
            return False, f"stem_sha256_mismatch:{stem_name}", None
        if actual_s["sample_rate"] != int(expected_sample_rate):
            return False, f"stem_sample_rate_mismatch:{stem_name}", None

    if require_game_layers:
        layers_map = cred.get("game_layers") or {}
        if not isinstance(layers_map, dict) or not layers_map:
            return False, "game_layers_missing", None
        missing_layers = [l for l in REQUIRED_GAME_LAYER_NAMES if l not in layers_map]
        if missing_layers:
            return False, f"required_game_layers_missing:{','.join(missing_layers)}", None
        for lname, lrec in layers_map.items():
            if not _SAFE_TRACK_NAME_RE.match(str(lname)):
                return False, f"game_layer_name_invalid:{lname}", None
            expected_lrel = f"game_layers/{lname}.wav"
            lrel = str((lrec or {}).get("rel", expected_lrel))
            if lrel != expected_lrel:
                return False, f"game_layer_rel_invalid:{lname}", None
            try:
                actual_l = _inspect_wav_digest(root, lrel, directory=directory)
            except FileNotFoundError:
                return False, f"game_layer_missing:{lname}", None
            except Exception:
                return False, f"game_layer_unreadable:{lname}", None
            if actual_l["sha256"] != lrec.get("sha256"):
                return False, f"game_layer_sha256_mismatch:{lname}", None

    return True, "verified", cred


def verify_render_credential(
    audio_dir: str | Path,
    *,
    expected_blueprint_hash: str,
    expected_sample_rate: int,
    expected_engine_mode: str | None = None,
    credential: dict[str, Any] | None = None,
    require_game_layers: bool = False,
) -> tuple[bool, str]:
    """Verifies that an audio directory's master & stems match exact blueprint, engine, sample rate, and SHA-256."""
    ok, reason, _ = verify_render_credential_detailed(
        audio_dir,
        expected_blueprint_hash=expected_blueprint_hash,
        expected_sample_rate=expected_sample_rate,
        expected_engine_mode=expected_engine_mode,
        credential=credential,
        require_game_layers=require_game_layers,
    )
    return ok, reason


def _slugify(title: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff-]+", "_", title.strip())
    return cleaned.strip("_")[:32] or "musewish_project"


from .lead_sheet import render_lead_sheet_html, render_lead_sheet_svg



def render_vinyl_lyric_card_html(
    blueprint: WishBlueprint,
    audio_filename: str = "master.wav",
    qa_report: QAReport | dict[str, Any] | None = None,
) -> str:
    """Generates an Obsidian-Aurora rotating vinyl interactive lyric card (`lyric_card.html`)."""
    qa_dict = qa_report.to_dict() if isinstance(qa_report, QAReport) else (qa_report or {})
    sec_per_beat = 60.0 / max(48, blueprint.bpm)
    beats_per_bar = blueprint.beats_per_bar()

    timed_lines: list[dict[str, Any]] = []
    beat_cursor = 0.0
    for sec in blueprint.sections:
        sec_beats = float(sec.bars * beats_per_bar)
        if sec.lyrics_lines:
            step_beats = sec_beats / max(1, len(sec.lyrics_lines))
            for idx, ln in enumerate(sec.lyrics_lines):
                t_start = round((beat_cursor + idx * step_beats) * sec_per_beat, 2)
                timed_lines.append(
                    {
                        "time": t_start,
                        "section": sec.label,
                        "text": ln,
                    }
                )
        else:
            timed_lines.append(
                {
                    "time": round(beat_cursor * sec_per_beat, 2),
                    "section": sec.label,
                    "text": f"♪ [{sec.label} · {sec.bars} 小节器乐律动]",
                }
            )
        beat_cursor += sec_beats

    lyric_rows_html = "".join(
        f'<div class="lyric-line" data-time="{item["time"]}" onclick="seekLine({item["time"]}, this)">'
        f'<span class="l-time">{int(item["time"] // 60):02d}:{item["time"] % 60:04.1f}</span>'
        f'<span class="l-text">{html.escape(item["text"])}</span>'
        f"</div>"
        for item in timed_lines
    )

    qa_score_txt = f"{qa_dict.get('overall_score', 100.0)} pts"
    colors = blueprint.provenance.get("character_profile",{}).get("colors",[])
    palette = [s for s in colors if re.fullmatch("#[a-fA-F0-9]{6}",s)] + ["#38bdf8","#a855f7"]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(blueprint.title)} — 黑胶动态歌词卡 (MuseWish Vinyl Card)</title>
<style>
  :root {{
    --bg-deep: #090b12;
    --panel: rgba(18, 23, 38, 0.86);
    --aurora-1: {palette[0]};
    --aurora-2: {palette[1]};
    --aurora-3: #2dd4bf;
    --text-main: #f1f5f9;
    --text-dim: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    min-height: 100vh;
    background:
      radial-gradient(circle at 18% 20%, rgba(56, 189, 248, 0.16), transparent 42%),
      radial-gradient(circle at 82% 78%, rgba(168, 85, 247, 0.18), transparent 45%),
      var(--bg-deep);
    color: var(--text-main);
    font-family: "PingFang SC", "Hiragino Sans", "Microsoft YaHei", system-ui, sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }}
  .card-shell {{
    width: min(960px, 100%);
    background: var(--panel);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 24px;
    padding: 32px;
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 32px;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.55);
  }}
  @media (max-width: 760px) {{
    .card-shell {{ grid-template-columns: 1fr; padding: 22px; }}
  }}
  .vinyl-stage {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 18px;
  }}
  .vinyl-disc {{
    width: 248px;
    height: 248px;
    border-radius: 50%;
    background:
      repeating-radial-gradient(circle at center, #11141d 0px, #11141d 3px, #1d2333 4px, #11141d 6px);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.65), inset 0 0 24px rgba(56, 189, 248, 0.18);
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    animation: spinDisc 8s linear infinite;
    animation-play-state: paused;
  }}
  .vinyl-disc.spinning {{ animation-play-state: running; }}
  @keyframes spinDisc {{
    from {{ transform: rotate(0deg); }}
    to {{ transform: rotate(360deg); }}
  }}
  .vinyl-label {{
    width: 92px;
    height: 92px;
    border-radius: 50%;
    background: linear-gradient(135deg, var(--aurora-1), var(--aurora-2));
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 8px;
    color: #090b12;
    font-weight: 800;
    font-size: 11px;
    box-shadow: 0 0 0 6px #0c0f18;
  }}
  .spindle-hole {{
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #090b12;
    margin-bottom: 4px;
  }}
  .spin-btn {{
    background: linear-gradient(135deg, var(--aurora-1), var(--aurora-3));
    color: #06101a;
    border: none;
    border-radius: 999px;
    padding: 9px 22px;
    font-weight: 700;
    cursor: pointer;
    font-size: 13px;
  }}
  audio {{ width: 100%; height: 36px; }}
  .meta-badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 16px 0; }}
  .badge {{
    font-size: 11.5px;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.30);
    color: #bae6fd;
  }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: 0.4px; }}
  .wish-quote {{ margin: 6px 0 0 0; font-size: 13px; color: var(--text-dim); }}
  .lyrics-scroll {{
    max-height: 310px;
    overflow-y: auto;
    padding-right: 8px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .lyric-line {{
    padding: 8px 12px;
    border-radius: 10px;
    cursor: pointer;
    transition: all 0.2s ease;
    color: var(--text-dim);
    display: flex;
    gap: 12px;
    align-items: baseline;
  }}
  .lyric-line:hover, .lyric-line.active {{
    background: rgba(45, 212, 191, 0.13);
    color: #ffffff;
    transform: translateX(4px);
  }}
  .l-time {{ font-family: monospace; font-size: 11.5px; opacity: 0.72; min-width: 44px; }}
  .l-text {{ font-size: 15px; font-weight: 500; }}
</style>
</head>
<body>
  <div class="card-shell">
    <div class="vinyl-stage">
      <div class="vinyl-disc" id="vinylDisc">
        <div class="vinyl-label">
          <div class="spindle-hole"></div>
          <span>{html.escape(blueprint.key_root)} {blueprint.bpm}</span>
          <span style="font-size:9px;opacity:0.8;">MUSEWISH</span>
        </div>
      </div>
      <button class="spin-btn" id="toggleBtn" onclick="toggleSpin()">▶ 播放 / 旋转黑胶</button>
      <audio id="player" controls preload="metadata" src="{html.escape(audio_filename)}"></audio>
    </div>
    <div>
      <h1>{html.escape(blueprint.title)}</h1>
      <p class="wish-quote">“{html.escape(blueprint.wish_text)}”</p>
      <div class="meta-badges">
        <span class="badge">{blueprint.bpm} BPM · {html.escape(blueprint.time_sig)}</span>
        <span class="badge">Key: {html.escape(blueprint.key_root)} {html.escape(blueprint.scale_mode)}</span>
        <span class="badge">Lang: {html.escape(blueprint.language_mode)}</span>
        <span class="badge">QA: {html.escape(qa_score_txt)}</span>
      </div>
      <div class="lyrics-scroll" id="lyricsBox">
        {lyric_rows_html}
      </div>
    </div>
  </div>
  <script>
    const disc = document.getElementById('vinylDisc');
    const player = document.getElementById('player');
    const lines = Array.from(document.querySelectorAll('.lyric-line'));
    let demoTimer = null;
    let demoSec = 0;

    function highlightAt(sec) {{
      let activeIdx = 0;
      for (let i = 0; i < lines.length; i++) {{
        if (sec >= parseFloat(lines[i].dataset.time || '0')) activeIdx = i;
      }}
      lines.forEach((el, idx) => el.classList.toggle('active', idx === activeIdx));
    }}

    player.addEventListener('play', () => {{
      if (demoTimer) {{ clearInterval(demoTimer); demoTimer = null; }}
      disc.classList.add('spinning');
    }});
    player.addEventListener('pause', () => disc.classList.remove('spinning'));
    player.addEventListener('ended', () => disc.classList.remove('spinning'));
    player.addEventListener('timeupdate', () => highlightAt(player.currentTime));

    function toggleSpin() {{
      if (player.readyState >= 2) {{
        if (player.paused) player.play(); else player.pause();
        return;
      }}
      const spinning = disc.classList.toggle('spinning');
      if (spinning) {{
        demoTimer = setInterval(() => {{
          demoSec = (demoSec + 0.25) % {max(4.0, blueprint.duration_seconds())};
          highlightAt(demoSec);
        }}, 250);
      }} else if (demoTimer) {{
        clearInterval(demoTimer);
        demoTimer = null;
      }}
    }}

    function seekLine(sec, el) {{
      demoSec = sec;
      highlightAt(sec);
      if (player.readyState >= 1) {{
        player.currentTime = sec;
        player.play().catch(() => {{}});
      }}
    }}
    highlightAt(0);
  </script>
</body>
</html>
"""


def _replace_directory_contents(parent, stage: str, target: str, stage_id, target_id) -> None:
    """Publish a verified staging directory, retaining the previous export for rollback."""
    backup = f".export_bak_{uuid.uuid4().hex}"
    replace_session_entry(parent, target, backup, directory=True, replace=False, expected=target_id)
    try:
        replace_session_entry(parent, stage, target, directory=True, replace=False, expected=stage_id)
    except Exception:
        replace_session_entry(parent, backup, target, directory=True, replace=False, expected=target_id)
        raise
    parent.remove(backup, expected=target_id, recursive=True)


def export_project_bundle(
    blueprint: WishBlueprint,
    export_dir: str | Path,
    source_audio_dir: str | Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    create_zip: bool = True,
    *,
    engine_mode: str = "symbolic_whitebox",
    source_render_credential: dict[str, Any] | None = None,
    audio_router: AudioEngineRouter | None = None,
    publish_in_place: bool = True,
    active_variant: str = "A",
    generation_id: str = "",
) -> dict[str, Any]:
    """Exports full multi-format commercial song package using manifest-verified staging and strict release gating.

    Guarantees:
    - Copies ONLY explicitly verified manifest files when reusing audio (never copies stray directory files).
    - Re-verifies staged WAVs, canonical stems, and SHA-256 digests before packing the release ZIP.
    - Blocks release ZIP if QA fails or the active variant has a collision or missing reference.
    - When `publish_in_place=False`, writes strictly inside the caller's private staging directory `export_dir`
      so the caller can promote the immutable generation atomically inside `ProjectStore.commit_artifacts`.
    """
    out_dir = Path(os.path.abspath(export_dir))
    slug = _slugify(blueprint.title)
    bp_hash = compute_blueprint_hash(blueprint)
    target_sr = int(sample_rate)

    paths = ExitStack()
    stage_pin = ExitStack()
    stage_id = None

    reused_audio = False
    reuse_reason = "no_source_audio_dir"
    actual_engine = engine_mode

    try:
        if publish_in_place:
            parent = paths.enter_context(directory_session(out_dir.parent, create=True))
            with parent.directory((out_dir.name,), create=True) as target:
                target_id = target.identity
            stage_dir = out_dir.parent / f".export_stage_{uuid.uuid4().hex}"
            stage_id = stage_pin.enter_context(parent.new_directory(stage_dir.name)).identity
        else:
            stage_dir = out_dir
            paths.enter_context(directory_session(out_dir, create=True))
        stage_master = stage_dir / "master.wav"

        report(.03, "核验发行音源")
        # 1. Verify source_audio_dir credential before reusing; copy ONLY verified manifest files one-by-one!
        if source_audio_dir is not None:
            with ExitStack() as source_scope:
                src_root = Path(os.path.abspath(source_audio_dir))
                try:
                    source_handle = source_scope.enter_context(directory_session(src_root))
                except (OSError, ValueError):
                    reuse_reason = "audio_dir_missing_or_unsafe"
                else:
                    ok, reason, verified_cred = verify_render_credential_detailed(
                        source_audio_dir,
                        expected_blueprint_hash=bp_hash,
                        expected_sample_rate=target_sr,
                        expected_engine_mode=engine_mode,
                        credential=source_render_credential,
                        require_game_layers=bool(blueprint.game_loop_mode),
                    )
                    reuse_reason = reason
                    if ok and verified_cred is not None:
                        target_handle = source_scope.enter_context(directory_session(stage_dir))

                        def transfer(rel, record):
                            report(.045, f"复用分轨 {rel}")
                            if not record:
                                raise ValueError(f"Missing required file '{rel}' in verified credential.")
                            with open_session_file(source_handle, rel) as fh:
                                data = fh.read()
                            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                                raise ValueError(f"SHA-256 mismatch while copying '{rel}'.")
                            write_session_file(target_handle, rel, lambda fh: fh.write(data))

                        transfer("master.wav", verified_cred["master"])
                        for stem in expected_stem_names_for_blueprint(blueprint):
                            transfer(f"stems/{stem}.wav", verified_cred["stems"].get(stem))
                        if blueprint.game_loop_mode:
                            for layer in REQUIRED_GAME_LAYER_NAMES:
                                transfer(f"game_layers/{layer}.wav", verified_cred["game_layers"].get(layer))
                        actual_engine = str(verified_cred.get("engine_mode") or engine_mode)
                        reused_audio = True

        if not reused_audio:
            router = audio_router or AudioEngineRouter()
            render_res = router.render_project_audio(
                blueprint=blueprint,
                output_dir=stage_dir,
                engine_mode=engine_mode,
                sample_rate=target_sr,
                fallback_to_whitebox=True,
            )
            actual_engine = str(render_res.get("engine", "symbolic_whitebox"))

        report(.84, "校验发行分轨")
        export_credential = build_render_credential(
            blueprint=blueprint,
            audio_dir=stage_dir,
            engine_mode=actual_engine,
            requested_engine=engine_mode,
            sample_rate=target_sr,
            scope="export",
            generation_id=generation_id,
            active_variant=active_variant,
            provenance=verified_cred if reused_audio else render_res,
        )
        actual_sr = int(export_credential["sample_rate"])

        # Re-verify staged master + required stems + optional game layers before QA & packaging
        stage_ok, stage_reason, _ = verify_render_credential_detailed(
            stage_dir,
            expected_blueprint_hash=bp_hash,
            expected_sample_rate=actual_sr,
            expected_engine_mode=actual_engine,
            credential=export_credential,
            require_game_layers=bool(blueprint.game_loop_mode),
        )
        if not stage_ok:
            raise RuntimeError(f"Staged export audio failed integrity verification: {stage_reason}")

        report(.86, "复核音频和三语咬合")
        # 2. Run 4-Gate deterministic QA audit against the freshly staged master.wav
        try:
            qa_report = run_audio_qa_gate(blueprint=blueprint, audio_or_wav_path=stage_master, sample_rate=actual_sr, engine_mode=actual_engine)
        except Exception as exc:
            raise QAEvaluationError(f"4-Gate QA evaluation raised an exception: {exc}") from exc

        safe_write_text_atomic(
            stage_dir,
            "qa_report.json",
            json.dumps(qa_report.to_dict(), ensure_ascii=False, indent=2),
        )

        # 3. Export SMF Format 1 multi-track MIDI via verified atomic write
        report(.89, "生成 MIDI、MusicXML 与逐词字幕")
        safe_write_text_atomic(stage_dir, "score.musicxml", musicxml(blueprint))
        safe_write_text_atomic(stage_dir, "lyrics.lrc", lyrics_lrc(blueprint))
        from .storyboard_grid import storyboard
        grid_cred = verified_cred if reused_audio else render_res
        grid_root = src_root if reused_audio else stage_dir
        owner = grid_cred.get("dry_generation")
        if owner:
            if not re.fullmatch(r"gen_\d{8}_\d{6}_[0-9a-f]{8}", owner):
                raise ValueError("Invalid dry generation")
            grid_root = grid_root.parent / owner
        grid = storyboard(blueprint, grid_root, grid_cred)
        if not grid_cred.get("dry_digest"):
            from .storyboard_grid import impacts
            from ..safe_fs import safe_read_bytes
            grid["impact_peaks_ms"] = sorted({p for n in ("drums","bass")
                for p in impacts(safe_read_bytes(stage_dir, f"stems/{n}.wav", max_bytes=256<<20))})
        safe_write_text_atomic(stage_dir,"beat_grid_storyboard.json",json.dumps(grid,ensure_ascii=False))
        midi_bytes = build_blueprint_midi_bytes(blueprint)
        safe_write_via_callback_atomic(stage_dir, "song.mid", lambda fh: fh.write(midi_bytes))

        # 4. Export Blueprint JSON & Prompt Tags TXT
        safe_write_text_atomic(
            stage_dir,
            "blueprint.json",
            json.dumps(blueprint.to_dict(), ensure_ascii=False, indent=2),
        )

        lyrics_dump = "\n".join(
            f"[{sec.kind}] " + " / ".join(sec.lyrics_lines)
            for sec in blueprint.sections
            if sec.lyrics_lines
        )
        safe_write_text_atomic(
            stage_dir,
            "prompt_tags.txt",
            f"Title: {blueprint.title}\nPrompt Tags: {blueprint.prompt_tags_export}\n\n{lyrics_dump}\n",
        )

        safe_write_text_atomic(stage_dir, "lead_sheet.svg", render_lead_sheet_svg(blueprint))
        safe_write_text_atomic(
            stage_dir,
            "lead_sheet.html",
            render_lead_sheet_html(blueprint, qa_report=qa_report),
        )
        safe_write_text_atomic(
            stage_dir,
            "lyric_card.html",
            render_vinyl_lyric_card_html(blueprint, audio_filename="master.wav", qa_report=qa_report),
        )

        # 6. Gate release qualification strictly on 4-Gate QA AND per-variant originality guard (P1-07)
        orig_guard = blueprint.provenance.get("originality_guard") or {}
        orig_status = str(orig_guard.get("status") or "not_applicable")
        originality_blocked = orig_status in ("collision", "review_required")

        zip_filename = ""
        release_zip_blocked = False
        release_block_reasons: list[str] = []
        if not qa_report.passed:
            release_block_reasons.extend(list(qa_report.warnings) or ["One or more 4-Gate QA checks failed."])
        if orig_status == "collision":
            release_block_reasons.append(
                f"[Originality Guard] Variant '{active_variant}' melody collided with reference StyleDNA "
                f"(overlap={orig_guard.get('overlap_ratio')}, max_run={orig_guard.get('max_consecutive_match')}); "
                "draft preserved, release ZIP withheld."
            )
        elif orig_status == "review_required":
            release_block_reasons.append(
                f"[Originality Guard] Variant '{active_variant}' could not load its reference StyleDNA. "
                "Review required before release."
            )

        release_qualified = bool(qa_report.passed and not originality_blocked)
        if create_zip:
            if release_qualified:
                zip_filename = f"{slug}_bundle.zip"
            else:
                release_zip_blocked = True

        export_credential["qa_passed"] = bool(qa_report.passed)
        export_credential["originality_status"] = orig_status
        export_credential["originality_blocked"] = originality_blocked
        export_credential["release_qualified"] = bool(release_qualified and (not create_zip or bool(zip_filename)))
        export_credential["release_block_reasons"] = list(release_block_reasons)
        export_credential["bundle_zip_rel"] = zip_filename
        safe_write_text_atomic(
            stage_dir,
            "render_manifest.json",
            json.dumps(export_credential, ensure_ascii=False, indent=2),
        )

        # 7. Build explicit verified allowlist of members (ZERO blind directory rglob!)
        allowed_rels: list[str] = [
            "blueprint.json",
            "lead_sheet.html", "lead_sheet.svg",
            "lyric_card.html",
            "master.wav",
            "prompt_tags.txt",
            "qa_report.json",
            "render_manifest.json",
            "song.mid", "score.musicxml", "lyrics.lrc", "beat_grid_storyboard.json",
        ]
        for stem_name in sorted((export_credential.get("stems") or {}).keys()):
            allowed_rels.append(f"stems/{stem_name}.wav")
        for layer_name in sorted((export_credential.get("game_layers") or {}).keys()):
            allowed_rels.append(f"game_layers/{layer_name}.wav")

        manifest_files: list[dict[str, Any]] = []
        verified_member_bytes: list[tuple[str, bytes]] = []
        digests = {}
        with directory_session(stage_dir) as stage_handle:
            for i, rel in enumerate(sorted(allowed_rels)):
                report(.90 + .03*i/len(allowed_rels), f"核验 {rel}")
                with open_session_file(stage_handle, rel) as fh:
                    data = fh.read()
                sha_full = hashlib.sha256(data).hexdigest()
                digests[rel] = sha_full
                manifest_files.append({"path": rel, "bytes": len(data), "sha256_16": sha_full[:16]})
                verified_member_bytes.append((rel, data))

        # Detached content digest. The subject excludes the certificate itself.
        report(.93, "生成商用溯源清单")
        certificate = {
            "schema": "MuseWish/1",
            "title": blueprint.title,
            "core_license": "MIT",
            "pack_id": blueprint.genre_pack_id,
            "variant": active_variant,
            "engine": actual_engine,
            "requested_engine": engine_mode,
            "sample_rate": actual_sr,
            "blueprint_hash": bp_hash,
            "style_dna_id": blueprint.style_dna_id,
            "originality_status": orig_status,
            "release_qualified": release_qualified,
            "qa_passed": qa_report.passed,
            "acoustic_sample_packs":export_credential["acoustic_sample_packs"],
            "neural_model_checkpoints":export_credential["neural_model_checkpoints"],
            "files_sha256": digests,
            "scope": "File integrity and render provenance only. Input and voice rights require separate authorization.",
        }
        canonical = json.dumps(certificate, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        certificate["signature_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        cert_name = "COMMERCIAL_PROVENANCE.json"
        cert_text = json.dumps(certificate, ensure_ascii=False, indent=2)
        safe_write_text_atomic(stage_dir, cert_name, cert_text)
        cert_data = cert_text.encode("utf-8")
        verified_member_bytes.append((cert_name, cert_data))
        manifest_files.append({"path": cert_name, "bytes": len(cert_data),
                               "sha256_16": hashlib.sha256(cert_data).hexdigest()[:16]})

        if create_zip and zip_filename:
            def _write_zip(fh: Any) -> None:
                with zipfile.ZipFile(fh, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
                    for i, (rel, data) in enumerate(verified_member_bytes):
                        report(.94 + .04*i/len(verified_member_bytes), f"打包 {rel}")
                        # PCM is already quantized. Store it directly and compress the score and text.
                        entry = zipfile.ZipInfo(rel) if rel.lower().endswith(".wav") else rel
                        with zf.open(entry, "w") as member:
                            for offset in range(0, len(data), 1024*1024):
                                report(.94 + .04*i/len(verified_member_bytes), f"打包 {rel}")
                                member.write(memoryview(data)[offset:offset+1024*1024])

            safe_write_via_callback_atomic(stage_dir, zip_filename, _write_zip)

        # 8. Publish staged files cleanly into `out_dir` ONLY in standalone in-place mode
        if publish_in_place:
            stage_pin.close()
            _replace_directory_contents(parent, stage_dir.name, out_dir.name, stage_id, target_id)
    finally:
        stage_pin.close()
        try:
            if stage_id is not None:
                parent.remove(stage_dir.name, expected=stage_id, recursive=True)
        except FileNotFoundError:
            pass
        finally:
            paths.close()

    final_zip_path = str(out_dir / zip_filename) if zip_filename else ""
    return {
        "export_dir": str(out_dir),
        "generation_id": str(generation_id or ""),
        "master_wav": str(out_dir / "master.wav"),
        "midi_path": str(out_dir / "song.mid"),
        "musicxml_path": str(out_dir / "score.musicxml"),
        "lrc_path": str(out_dir / "lyrics.lrc"),
        "provenance_json": str(out_dir / "COMMERCIAL_PROVENANCE.json"),
        "lead_sheet_html": str(out_dir / "lead_sheet.html"),
        "lead_sheet_svg": str(out_dir / "lead_sheet.svg"),
        "lyric_card_html": str(out_dir / "lyric_card.html"),
        "blueprint_json": str(out_dir / "blueprint.json"),
        "prompt_tags_txt": str(out_dir / "prompt_tags.txt"),
        "qa_report_json": str(out_dir / "qa_report.json"),
        "render_manifest_json": str(out_dir / "render_manifest.json"),
        "bundle_zip": final_zip_path,
        "release_qualified": bool(export_credential["release_qualified"]),
        "release_zip_blocked": release_zip_blocked,
        "release_block_reasons": release_block_reasons,
        "originality_status": orig_status,
        "originality_blocked": originality_blocked,
        "reused_verified_audio": reused_audio,
        "reuse_check_reason": reuse_reason,
        "render_credential": export_credential,
        "qa_report": qa_report.to_dict(),
        "manifest": manifest_files,
    }
