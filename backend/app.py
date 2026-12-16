"""MuseWish Studio FastAPI Workbench Service (127.0.0.1:8765, 100% MIT Clean-Room).

Exposes the complete white-box AI music workbench API consumed by the M4 Obsidian Aurora Web DAW,
the M5 Antigravity `muse-wish-studio` plugin, and `studio_cli.py`.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.formparsers import MultiPartException

from studio_core import __version__ as CORE_VERSION
from studio_core.audio import DEFAULT_SAMPLE_RATE, AudioEngineRouter, hum_to_blueprint
from studio_core.audio_qa_gate import compute_blueprint_hash, evaluate_g4_prosody_and_lyrics, run_audio_qa_gate
from studio_core.export import (
    QAEvaluationError,
    build_render_credential,
    export_project_bundle,
    verify_render_credential,
)
from studio_core.instrument_catalog import get_instrument_catalog_payload
from studio_core import job_progress
from studio_core.live_director import LiveCoPilotHub, apply_director_action
from studio_core.lyric_style_linter import lint_lyrics_lines
from studio_core.model_router import MultiModelRouter
from studio_core.models import (
    SectionSpec,
    SongProject,
    StyleDNA,
    TrackMixSpec,
    WishBlueprint,
)
from studio_core.pack_loader import PackRegistry
from studio_core.prosody_guard import auto_fix_section_prosody, evaluate_and_align_section
from studio_core.providers import PlusCoProducerBridge
from studio_core.safe_fs import (
    directory_session, open_session_file, safe_open_exclusive_write_binary,
    safe_read_bytes,
)
from studio_core.style_learner import (
    aggregate_artist_persona,
    check_melody_originality,
    extract_style_dna_from_midi,
    extract_style_dna_from_wav,
)
from studio_core.wish_composer import (
    apply_local_rewish,
    build_smooth_chord_voicing,
    compose_wish_blueprint,
    generate_wish_variants,
    musepattern_to_notes,
    notes_to_musepattern,
    reroll_single_track,
    transpose_note_name,
)

from ._jobs import JobQueue
from ._project_transactions import history_stack, read_checkpoint, read_project
from .project_store import (
    DEFAULT_WORKSPACE_ROOT,
    LockedSectionError,
    ProjectExistsError,
    ProjectStore,
    export_commit_updates,
    render_commit_updates,
    RevisionConflictError,
    evaluate_release_qualification,
    validate_section_locks_invariance,
)

# Keep the original request and helper names importable from backend.app.
from ._api_models import (
    WishRequest,
    LocalRewishRequest,
    RerollTrackRequest,
    ProsodyFixRequest,
    PatternSyncRequest,
    BlueprintUpdateRequest,
    PlusBridgeRequest,
    RenderRequest,
    ExportRequest,
    ProjectMeta,
    DuplicateRequest,
    TrackPatch,
    SectionPatch,
    GPUIdlePolicyUpdateRequest,
    UIFocusReportRequest,
    DirectorCommandRequest,
)
from ._api_helpers import (
    MAX_HUM_UPLOAD_BYTES,
    MAX_STYLE_FILE_BYTES,
    MAX_STYLE_TOTAL_BYTES,
    MAX_STYLE_FILE_COUNT,
    _artifact_url,
    _project_view_payload,
    _history_depths,
    _load_project_or_404,
    _assert_locked_sections_intact,
    _reset_repair_after_manual_edit,
    _refresh_variant_originality,
    _save_project_checked,
    _read_upload_bounded,
    _parse_artifact_range,
    _upload_staging_directory,
    _resolve_committed_source_dir,
    _rewrite_path_base,
)
from ._routes_catalog import register_catalog_routes, register_live_routes, register_sample_routes
from ._routes_composition import register_composition_routes
from ._routes_delivery import register_artifact_routes, register_delivery_routes
from ._routes_ingest import register_ingestion_routes
from ._routes_projects import register_project_routes

MAX_CONCURRENT_DSP_JOBS = 2
MAX_INFLIGHT_UPLOAD_JOBS = 4
MAX_INFLIGHT_UPLOAD_BYTES = 64 * 1024 * 1024  # 64 MiB total concurrent upload queue budget


class UploadBudgetGuard:
    """Accounts for in-flight upload bodies from receipt through analysis."""

    def __init__(self, max_jobs: int = MAX_INFLIGHT_UPLOAD_JOBS, max_bytes: int = MAX_INFLIGHT_UPLOAD_BYTES) -> None:
        self.max_jobs = max(1, int(max_jobs))
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()
        self._active_jobs = 0
        self._active_bytes = 0

    def try_acquire_job(self) -> bool:
        with self._lock:
            if self._active_jobs >= self.max_jobs:
                return False
            self._active_jobs += 1
            return True

    def release_job(self, reserved_bytes: int) -> None:
        with self._lock:
            self._active_jobs = max(0, self._active_jobs - 1)
            self._active_bytes = max(0, self._active_bytes - max(0, int(reserved_bytes)))

    def try_reserve_bytes(self, delta: int) -> bool:
        inc = max(0, int(delta))
        with self._lock:
            if self._active_bytes + inc > self.max_bytes:
                return False
            self._active_bytes += inc
            return True

    @contextmanager
    def upload_job(self) -> Iterator[Callable[[int], None]]:
        if not self.try_acquire_job():
            raise HTTPException(status_code=503, detail="Too many concurrent upload jobs; retry shortly.")

        reserved_bytes = 0

        def reserve_bytes(count: int) -> None:
            nonlocal reserved_bytes
            if not self.try_reserve_bytes(count):
                raise HTTPException(
                    status_code=503,
                    detail="Concurrent upload queue memory/staging budget reached; retry shortly.",
                )
            reserved_bytes += count

        try:
            yield reserve_bytes
        finally:
            self.release_job(reserved_bytes)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "active_jobs": self._active_jobs,
                "max_jobs": self.max_jobs,
                "active_bytes": self._active_bytes,
                "max_bytes": self.max_bytes,
            }



class BudgetedUploadRoute(APIRoute):
    """Admit the request before FastAPI reads its form, including chunked uploads."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def budgeted(request: Request):
            budget = request.app.state.upload_budget
            with budget.upload_job() as reserve:
                capacity_error = None

                async def receive():
                    nonlocal capacity_error
                    message = await request.receive()
                    if message["type"] == "http.request":
                        try:
                            reserve(len(message.get("body", b"")))
                        except HTTPException as exc:
                            capacity_error = exc
                            # Multipart parsing closes partially spooled files on this exception.
                            raise MultiPartException(exc.detail) from exc
                    return message

                try:
                    return await handle(Request(request.scope, receive=receive))
                except Exception:
                    if capacity_error is not None:
                        raise capacity_error
                    raise

        return budgeted


async def _stream_upload_to_file(
    upload: UploadFile,
    dest_path: Path,
    *,
    max_file_bytes: int,
    request_remaining_bytes: int | None = None,
    chunk_size: int = 65536,
) -> int:
    """Streams a multipart file under per-file, per-request, and staging byte caps."""
    total = 0
    with safe_open_exclusive_write_binary(dest_path.parent, dest_path.name) as fh:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            n = len(chunk)
            if total + n > max_file_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file '{upload.filename or 'upload'}' exceeds per-file byte limit ({max_file_bytes}).",
                )
            if request_remaining_bytes is not None and total + n > request_remaining_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="Total upload size for this request exceeds allowed byte limit.",
                )
            fh.write(chunk)
            total += n
    return total



def _render_and_attach(
    store: ProjectStore,
    audio_router: AudioEngineRouter,
    project: SongProject,
    engine_mode: str,
    sample_rate: int,
    prefer_edge_tts: bool,
    fallback_to_whitebox: bool,
    run_qa: bool,
    repaint_section_id: str = "",
    voice_id: str = "",
    auto_split_stems: bool = True,
    remix_revision: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], SongProject]:
    from studio_core.audio.remix import mix_signatures, remix_source

    job_progress.report(0.02, "正在核对工程版本")
    bp_snapshot = WishBlueprint.from_dict(project.blueprint.to_dict())
    bp_hash = compute_blueprint_hash(bp_snapshot)
    base_rev = int(project.revision)
    active_variant = project.active_variant or "A"

    credential = project.render_manifests.get("audio")
    # Canonical audio generations will be opened via pinned handles inside
    # prepared_stage. Avoid resolving the same root repeatedly beforehand.
    generation = (credential or {}).get("generation_id", "")
    source = None
    if remix_revision is not None:
        if (remix_revision != base_rev or not credential or not credential.get("dry_digest")
                or credential.get("active_variant") != active_variant or repaint_section_id or voice_id
                or engine_mode != credential.get("engine_mode")):
            raise HTTPException(409, "工程版本或干声已变更，请重新渲染")
    if repaint_section_id:
        source = _resolve_committed_source_dir(store, project, "audio")
    elif (isinstance(generation, str) and re.fullmatch(r"gen_\d{8}_\d{6}_[0-9a-f]{8}", generation)
          and credential.get("generation_dir") == f"audio/{generation}"):
        source = store.projects_dir / store.validate_project_id(project.project_id) / "audio" / generation
    elif credential and credential.get("dry_digest"):
        source = _resolve_committed_source_dir(store, project, "audio")
    options: dict[str, Any] = {}
    if repaint_section_id:
        if engine_mode != "ace_step_1_5":
            raise HTTPException(400, "局部重绘需要 ACE-Step 1.5")
        section = next((s for s in bp_snapshot.sections if s.id == repaint_section_id), None)
        if not section:
            raise HTTPException(404, "未找到重绘段落")
        if section.locked:
            raise HTTPException(409, "需先解锁该段落")
        if (not source or not credential or credential.get("active_variant", "A") != active_variant
                or not verify_render_credential(
                    source, expected_blueprint_hash=bp_hash, expected_sample_rate=sample_rate,
                    credential=credential, require_game_layers=bp_snapshot.game_loop_mode,
                )[0]):
            raise HTTPException(409, "请先用当前蓝图和采样率渲染完整母带")
        options.update(repaint_section_id=repaint_section_id, repaint_source=source / "master.wav")
    if voice_id:
        if engine_mode != "openvoice_v2":
            raise HTTPException(400, "自有歌手音色卡需要 OpenVoice V2")
        options["voice_id"] = voice_id
    if engine_mode in ("ace_step_1_5","remote_gpu") and not auto_split_stems:
        options["auto_split_stems"] = False
    reuse_gpu = bool(credential and credential.get("dry_digest") and not repaint_section_id and
                     credential.get("engine_mode") in ("openvoice_v2","cosyvoice_2","ace_step_1_5","remote_gpu","remote_cosyvoice_2","remote_openvoice_v2") and
                     engine_mode in (credential["engine_mode"], "symbolic_whitebox") and
                     (not voice_id or voice_id == credential.get("voice_id")) and
                     (credential.get("mix_signatures") != mix_signatures(bp_snapshot) or
                      credential.get("master_automation",{}) != bp_snapshot.automation_lanes.get("master",{}) or
                      credential.get("master_preset") != bp_snapshot.master_preset or
                      credential.get("switches") != [[t.mute,t.solo] for t in bp_snapshot.tracks_mix]))
    # A fresh Core 1 request must never inherit a previous neural generation.
    from studio_core.audio.live_recorder import pending
    edit = pending.get()
    if (credential or {}).get("performance") and not edit and not repaint_section_id:
        if engine_mode == credential["engine_mode"] and (not voice_id or voice_id == credential.get("voice_id")):
            reuse_gpu = True
            prefer_edge_tts = credential.get("prefer_edge_tts",False)
    remix_root = source if edit or reuse_gpu or (credential or {}).get("engine_mode") == "symbolic_whitebox" else None
    dsp_started = time.perf_counter()
    with remix_source(
        remix_root, credential, blueprint=bp_snapshot if engine_mode == "symbolic_whitebox" or reuse_gpu else None,
        rate=sample_rate, qa=run_audio_qa_gate,
    ) as plan, store.prepared_stage(project, "audio") as stage:
        stage_dir, final_gen_dir, gen_id = stage.path, stage.final, stage.generation
        gen_rel_dir = f"audio/{gen_id}"
        render_res = None
        if reuse_gpu or remix_revision is not None:
            from studio_core.audio.remix import DryCache
            from studio_core.audio.offline_synth import render_blueprint_to_files
            dry_key = DryCache(None,bp_snapshot,sample_rate,.04,prefer_edge_tts).key
            if remix_revision is not None and dry_key != credential.get("dry_key"):
                raise HTTPException(409, "编曲已改变，请先渲染完整母带")
            if dry_key == credential.get("dry_key"):
                render_res = render_blueprint_to_files(bp_snapshot,stage_dir,sample_rate,prefer_edge_tts)
                if not render_res["remixed"]:
                    raise HTTPException(409, "干声校验失败，请重新渲染")
                render_res.update(engine=credential["engine_mode"], stems_split=credential.get("stems_split",False))
            elif credential.get("performance"):
                raise HTTPException(409,"实录编曲或采样率已改变，请克隆工程后重建伴奏")
        render_res = render_res or audio_router.render_project_audio(
            blueprint=bp_snapshot,
            output_dir=stage_dir,
            engine_mode=engine_mode,
            sample_rate=sample_rate,
            prefer_edge_tts=prefer_edge_tts,
            fallback_to_whitebox=fallback_to_whitebox and not options,
            **options,
        )
        actual_engine = str(render_res.get("engine", engine_mode))
        if edit and edit.get("checkpoints") is not None:
            actual_engine = "remote_openvoice_v2" if edit["remote"] else "openvoice_v2"
            render_res["engine"] = actual_engine
            credential = {**credential, "voice_id":edit["voice_id"],
                          "neural_model_checkpoints":credential.get("neural_model_checkpoints",[])+edit["checkpoints"]}
        job_progress.report(0.89, "正在校验母带和分轨")
        # Fast mixes have an independent PCM gate in flight. Bind its results
        # to the staged file's read-back digest before entering publication.
        rendered_rate = int(render_res.get("sample_rate", sample_rate))
        remixed = bool(render_res.get("remixed"))
        qa_dict: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="remix-qa") as pool:
            checks = dict(blueprint=bp_snapshot, audio_or_wav_path=render_res["master_wav"],
                          sample_rate=rendered_rate, engine_mode=actual_engine)
            if actual_engine in ("ace_step_1_5","remote_gpu") and not render_res.get("stems_split"):
                checks["check_stems"] = False
            fast = plan is not None and plan.accepted and remixed
            qa_future = pool.submit(run_audio_qa_gate, **checks) if remixed and not fast else None
            audio_cred = build_render_credential(
                blueprint=bp_snapshot,
                audio_dir=stage_dir,
                engine_mode=actual_engine,
                requested_engine=engine_mode,
                sample_rate=rendered_rate,
                scope="audio",
                generation_id=gen_id,
                active_variant=active_variant,
                provenance=credential if remixed else render_res,
                stream_canonical_wavs=fast,
            )
            audio_cred["generation_dir"] = gen_rel_dir
            audio_cred["source_revision"] = base_rev
            audio_cred["dry_digest"] = render_res.get("dry_digest")
            if audio_cred["dry_digest"]:
                from studio_core.audio.remix import DryCache
                dry_key = render_res.get("dry_key") or DryCache(None,bp_snapshot,sample_rate,.04,prefer_edge_tts).key
                audio_cred.update(dry_key=dry_key,
                                  master_preset=bp_snapshot.master_preset, prefer_edge_tts=prefer_edge_tts,
                                  switches=[[t.mute,t.solo] for t in bp_snapshot.tracks_mix],
                                  voice_id=voice_id or ((credential or {}).get("voice_id","") if remixed else ""),
                                  stems_split=render_res.get("stems_split",False))
                audio_cred["dry_generation"] = render_res.get("dry_generation") or gen_id
                if remixed and (edit or credential.get("performance")):
                    audio_cred.update(performance=True, takes=edit["takes"] if edit else credential.get("takes",{}),
                                      live_vocal=bool(credential.get("live_vocal") or edit and edit["track"]=="vocal"))
                audio_cred["mix_signatures"] = mix_signatures(bp_snapshot)
                audio_cred["master_automation"] = bp_snapshot.automation_lanes.get("master",{})
            run_qa = run_qa or remixed
            if run_qa:
                job_progress.report(0.93, "正在执行音频门禁")
                checks["sample_rate"] = int(audio_cred["sample_rate"])
                if fast:
                    expected_digest, qa_report = plan.checks.result()
                    if expected_digest != audio_cred["master"]["sha256"]:
                        raise RuntimeError("Staged master differs from the PCM checked by QA")
                    if {n: rec["sha256"] for n, rec in audio_cred["stems"].items()} != plan.expected_stems:
                        raise RuntimeError("Staged stem SHA-256 differs from the verified mix")
                else:
                    qa_report = qa_future.result() if qa_future else run_audio_qa_gate(**checks)
                qa_dict = qa_report.to_dict()

        updates = render_commit_updates(render_res, audio_cred, gen_rel_dir, actual_engine, qa_dict if run_qa else None)
        if edit:
            updates["remove"].append("bundle_zip")
        if remixed and source and credential and source.name == credential.get("generation_id"):
            updates["artifacts"]["master_compare_wav"] = f"audio/{source.name}/master.wav"
        else:
            updates["remove"].append("master_compare_wav")
        render_res["dsp_qa_seconds"] = round(time.perf_counter() - dsp_started, 4)
        job_progress.begin_publication()
        try:
            committed_proj = store.commit_artifacts(project, expected_blueprint_hash=bp_hash, stage=stage, updates=updates)
        except RevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        audio_cred = committed_proj.render_manifests["audio"]

        # Rewrite returned absolute paths to point to the promoted immutable generation directory
        render_res["generation_id"] = gen_id
        render_res["master_wav"] = str(final_gen_dir / "master.wav")
        render_res["stem_wavs"] = {
            k: str(final_gen_dir / "stems" / f"{k}.wav") for k in render_res.get("stem_wavs", {}).keys()
        }
        render_res["game_layer_wavs"] = {
            k: str(final_gen_dir / "game_layers" / f"{k}.wav") for k in render_res.get("game_layer_wavs", {}).keys()
        }
        if render_res.get("whitebox_reference_wav"):
            render_res["whitebox_reference_wav"] = str(final_gen_dir / "master_whitebox.wav")
        render_res["render_credential"] = audio_cred
        return render_res, qa_dict, committed_proj


# ----------------------------------------------------------------------
# FastAPI Application Factory
# ----------------------------------------------------------------------


def create_app(
    workspace_root: str | Path | None = None,
    projects_dir: str | Path | None = None,
    packs_dir: str | Path | None = None,
    local_gpu_url: str | None = None,
    max_inflight_upload_jobs: int = MAX_INFLIGHT_UPLOAD_JOBS,
    max_inflight_upload_bytes: int = MAX_INFLIGHT_UPLOAD_BYTES,
) -> FastAPI:
    from studio_core.safe_fs import resolve_data_root

    ws_root = Path(workspace_root) if workspace_root else DEFAULT_WORKSPACE_ROOT
    data_root = Path(workspace_root) if workspace_root else resolve_data_root(ws_root)
    default_projects = Path(os.environ.get("MUSEWISH_PROJECTS_DIR") or (data_root / "projects"))
    store = ProjectStore(projects_dir or default_projects, bind_root=True)
    pack_reg = PackRegistry(packs_dir or (ws_root / "packs"))
    model_router = MultiModelRouter()
    audio_router = AudioEngineRouter(local_gpu_url=local_gpu_url, workspace_root=data_root)
    frontend_dir = ws_root / "frontend"

    jobs = JobQueue(MAX_CONCURRENT_DSP_JOBS)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal jobs, dsp_executor
        if jobs.closing:
            jobs = app.state.jobs = JobQueue(MAX_CONCURRENT_DSP_JOBS)
            dsp_executor = app.state.dsp_executor = ThreadPoolExecutor(
                max_workers=MAX_CONCURRENT_DSP_JOBS, thread_name_prefix="mw_dsp",
            )
        app.state.recovered_stages = await asyncio.to_thread(store.recover_orphan_stages)
        try:
            yield
        finally:
            await asyncio.to_thread(jobs.close)
            await asyncio.to_thread(dsp_executor.shutdown)

    app = FastAPI(
        title="MuseWish Studio API",
        version=CORE_VERSION,
        lifespan=lifespan,
        description="Local-first trilingual AI music creation & white-box DAW backend (100% MIT Clean-Room).",
    )

    # Register on this app's existing router; do not introduce a second listener or reorder routes.
    register_sample_routes(app.router, data_root)

    @app.exception_handler(TimeoutError)
    async def busy_project(_request: Request, exc: TimeoutError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(RevisionConflictError)
    async def stale_project(_request: Request, exc: RevisionConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8765",
            "http://localhost:8765",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "null",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose core service handles on app.state for programmatic inspection and tests
    app.state.workspace_root = ws_root
    app.state.store = store
    app.state.pack_registry = pack_reg
    app.state.model_router = model_router
    app.state.audio_router = audio_router
    dsp_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_DSP_JOBS, thread_name_prefix="mw_dsp")
    dsp_thread_sem = threading.Semaphore(MAX_CONCURRENT_DSP_JOBS)
    upload_budget = UploadBudgetGuard(max_jobs=max_inflight_upload_jobs, max_bytes=max_inflight_upload_bytes)
    copilot_hub = LiveCoPilotHub()
    app.state.dsp_executor = dsp_executor
    app.state.jobs = jobs
    app.state.upload_budget = upload_budget
    app.state.copilot_hub = copilot_hub

    def _resolve_active_project_id(raw_pid: str) -> str:
        clean = (raw_pid or "").strip()
        if clean and clean.lower() != "active":
            return clean
        focused = copilot_hub.get_ui_focus().get("project_id", "")
        if focused:
            try:
                _load_project_or_404(store, focused)
                return focused
            except HTTPException:
                pass
        listed = store.list_projects()
        if not listed:
            raise HTTPException(status_code=404, detail="No active or saved projects found; create a wish first.")
        return str(listed[0]["project_id"])

    local_settings = register_catalog_routes(app.router, store, pack_reg, model_router, audio_router, frontend_dir)
    register_live_routes(app.router, store, copilot_hub)
    get_project, _snapshot_for_edit = register_project_routes(app.router, store, model_router)
    register_composition_routes(
        app.router, store, pack_reg, model_router, audio_router, copilot_hub, dsp_thread_sem,
        _resolve_active_project_id, _snapshot_for_edit, _render_and_attach,
    )
    # Lifespan can replace these worker handles on a later start. Keep reads live.
    uploads = register_ingestion_routes(
        app.router, store, pack_reg, audio_router, dsp_thread_sem, lambda: dsp_executor,
        BudgetedUploadRoute, _stream_upload_to_file, _render_and_attach,
    )
    register_delivery_routes(
        app.router, store, model_router, audio_router, dsp_thread_sem, lambda: jobs,
        _render_and_attach, lambda *args, **kwargs: export_project_bundle(*args, **kwargs),
    )

    from .phase_d import register
    register(app, store, audio_router, _snapshot_for_edit, _render_and_attach,
             get_project, dsp_thread_sem, local_settings, _upload_staging_directory)

    register_artifact_routes(app.router, store)

    # ------------------------------------------------------------------
    # Static Frontend Mount (M4 Obsidian Aurora Web DAW when present)
    # ------------------------------------------------------------------

    class _NoCacheStaticFiles(StaticFiles):
        async def get_response(self, path: str, scope: Any) -> Any:
            response = await super().get_response(path, scope)
            response.headers["Cache-Control"] = "no-cache"
            return response

    app.include_router(uploads)
    if frontend_dir.is_dir() and (frontend_dir / "index.html").is_file():
        app.mount("/", _NoCacheStaticFiles(directory=str(frontend_dir), html=True), name="frontend")
    else:

        @app.get("/")
        def root_index() -> dict[str, Any]:
            return {
                "service": "MuseWish Studio Backend",
                "version": CORE_VERSION,
                "status": "ready",
                "frontend_mounted": False,
                "hint": "M4 Web DAW frontend (`frontend/index.html`) not yet built; REST API is live under `/api/*`.",
                "docs_url": "/docs",
            }

    return app


app = create_app()
