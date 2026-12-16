// Migrated from 273b6ec frontend/studio.js:2844–3167 and 3419–3651.
import type {StudioRuntime} from './runtime.js';
import type {WireRecord} from './types.js';
import {buildSandboxProject} from './music.js';
import {captureStillCurrent,validCapturedNotes,MAX_TRACK_NOTES,type CapturedNote,type CapturePin,type CaptureSaveResult} from './interactions/note-capture.js';
export function installActions(scope:StudioRuntime):Pick<StudioRuntime,'refreshBootstrap'|'refreshProjectsList'|'selectProject'|'deleteCurrentProject'|'submitWish'|'switchVariant'|'auditionVariant'|'toggleSectionLock'|'rewishSection'|'rerollTrack'|'runProsodyFix'|'syncPatternDsl'|'commitCapturedNotes'|'renderAudio'|'exportBundle'|'uploadStyleDnaFiles'|'submitHumWavBlob'> {
  const {global, synth, state} = scope;
  const emitChange:StudioRuntime['emitChange']=(...args)=>scope.emitChange(...args);
  const getBlueprint:StudioRuntime['getBlueprint']=(...args)=>scope.getBlueprint(...args);
  const setBusy:StudioRuntime['setBusy']=(...args)=>scope.setBusy(...args);
  const showToast:StudioRuntime['showToast']=(...args)=>scope.showToast(...args);
  const apiRequest:StudioRuntime['apiRequest']=(path,options)=>scope.apiRequest(path,options);
  const ensurePersistedProject:StudioRuntime['ensurePersistedProject']=(...args)=>scope.ensurePersistedProject(...args);
  const renderSaveStatusIndicator:StudioRuntime['renderSaveStatusIndicator']=(...args)=>scope.renderSaveStatusIndicator(...args);
  const discardPendingEdits:StudioRuntime['discardPendingEdits']=(...args)=>scope.discardPendingEdits(...args);
  const ensureSavedBeforeAction:StudioRuntime['ensureSavedBeforeAction']=(...args)=>scope.ensureSavedBeforeAction(...args);
  const scheduleBlueprintSave:StudioRuntime['scheduleBlueprintSave']=(...args)=>scope.scheduleBlueprintSave(...args);
  const applyProjectResponse:StudioRuntime['applyProjectResponse']=(...args)=>scope.applyProjectResponse(...args);
  const toggleWishDock:StudioRuntime['toggleWishDock']=(...args)=>scope.toggleWishDock(...args);
  const handleSequencerTick:StudioRuntime['handleSequencerTick']=(...args)=>scope.handleSequencerTick(...args);
  const stopPlayback:StudioRuntime['stopPlayback']=(...args)=>scope.stopPlayback(...args);
  const updateTransportUI:StudioRuntime['updateTransportUI']=(...args)=>scope.updateTransportUI(...args);
  const populatePacksSelect:StudioRuntime['populatePacksSelect']=(...args)=>scope.populatePacksSelect(...args);
  const populatePersonasSelect:StudioRuntime['populatePersonasSelect']=(...args)=>scope.populatePersonasSelect(...args);
  const populateProjectsSelect:StudioRuntime['populateProjectsSelect']=(...args)=>scope.populateProjectsSelect(...args);
  const renderEngineCapsule:StudioRuntime['renderEngineCapsule']=(...args)=>scope.renderEngineCapsule(...args);
  const renderSectionPills:StudioRuntime['renderSectionPills']=(...args)=>scope.renderSectionPills(...args);
  const renderStructureTab:StudioRuntime['renderStructureTab']=(...args)=>scope.renderStructureTab(...args);
  const renderAll:StudioRuntime['renderAll']=(...args)=>scope.renderAll(...args);
  const byId = ((id:string)=>scope.byId(id)) as StudioRuntime['byId'];
  const narrow:StudioRuntime['narrow']=(...args)=>scope.narrow(...args);
  const getActiveSection:StudioRuntime['getActiveSection']=(...args)=>scope.getActiveSection(...args);
  const getPendingSaveState:StudioRuntime['getPendingSaveState']=(...args)=>scope.getPendingSaveState(...args);
  const rollTrackName:StudioRuntime['rollTrackName']=(...args)=>scope.rollTrackName(...args);
  const rollEvents:StudioRuntime['rollEvents']=(...args)=>scope.rollEvents(...args);
  const renderStylePullSheet:StudioRuntime['renderStylePullSheet']=(...args)=>scope.renderStylePullSheet(...args);
  const renderHumMotifCard:StudioRuntime['renderHumMotifCard']=(...args)=>scope.renderHumMotifCard(...args);
  const openModal:StudioRuntime['openModal']=(...args)=>scope.openModal(...args);
  const renderExportModalContent:StudioRuntime['renderExportModalContent']=(...args)=>scope.renderExportModalContent(...args);
  const runJob:StudioRuntime['runJob']=(...args)=>scope.runJob(...args);
  async function refreshBootstrap() {
    setBusy(true);
    try {
      const [packsRes, projRes, engRes, perRes] = await Promise.all([
        apiRequest("/api/packs"),
        apiRequest("/api/projects"),
        apiRequest("/api/engines/status"),
        apiRequest("/api/style/personas"),
      ]);
      state.packs = packsRes.packs || [];
      state.projects = projRes.projects || [];
      state.enginesStatus = engRes;
      state.personas = perRes.personas || [];

      populatePacksSelect();
      populatePersonasSelect();
      populateProjectsSelect();
      renderEngineCapsule();

      if (state.projects.length > 0) {
        const requested = global.location?.search && new URLSearchParams(global.location.search).get("project");
        const initial = state.projects.find(p => p.project_id === requested) || state.projects[0];
        await selectProject(initial.project_id);
      } else {
        synth.setBlueprint(getBlueprint());
        renderAll();
      }
    } catch (err) {
      showToast(`Backend connection notice: ${err.message}`, "warn");
      synth.setBlueprint(getBlueprint());
      renderAll();
    } finally {
      setBusy(false);
    }
  }

  async function refreshProjectsList() {
    try {
      const projRes = await apiRequest("/api/projects");
      state.projects = projRes.projects || [];
      populateProjectsSelect();
    } catch (_e) {}
  }

  async function selectProject(projectId:string,opts:WireRecord = {}) {
    const savedOk = await ensureSavedBeforeAction("切换工程", opts);
    if (!savedOk) {
      populateProjectsSelect();
      return { aborted: true, reason: "save_failed" };
    }
    const myGen = ++scope._viewGen;
    if (!projectId || projectId === "__sandbox__") {
      scope._confirmedSnapshot = null;
      state.currentProject = buildSandboxProject();
      state.artifactUrls = {};
      synth.setBlueprint(getBlueprint());
      renderAll();
      renderSaveStatusIndicator();
      return;
    }
    stopPlayback();
    setBusy(true);
    try {
      const res = await apiRequest(`/api/projects/${encodeURIComponent(projectId)}`);
      if (myGen !== scope._viewGen) return;
      applyProjectResponse(res, true);
      populateProjectsSelect();
    } catch (err) {
      if (myGen === scope._viewGen) showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function deleteCurrentProject() {
    if (!state.currentProject || state.currentProject.isSandbox) {
      showToast("Sandbox preview cannot be deleted.", "warn");
      return;
    }
    discardPendingEdits();
    scope._confirmedSnapshot = null;
    ++scope._viewGen;
    const pid = state.currentProject.project_id;
    stopPlayback();
    setBusy(true);
    try {
      await apiRequest(`/api/projects/${encodeURIComponent(pid)}`, { method: "DELETE" });
      showToast(`Deleted project ${pid}`, "success");
      await refreshProjectsList();
      if (state.projects.length > 0) {
        await selectProject(state.projects[0].project_id, { forceDiscard: true });
      } else {
        state.currentProject = buildSandboxProject();
        state.artifactUrls = {};
        synth.setBlueprint(getBlueprint());
        renderAll();
        renderSaveStatusIndicator();
      }
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function submitWish(overrides:WireRecord = {}) {
    const savedOk = await ensureSavedBeforeAction("创建新工程", overrides);
    if (!savedOk) return { aborted: true, reason: "save_failed" };
    const myGen = ++scope._viewGen;
    stopPlayback();
    const wishInputEl = byId("wish-input");
    const wishText = (
      overrides.wish_text ??
      (wishInputEl ? wishInputEl.value : "") ??
      ""
    ).trim() || "夏夜末班电车昭和 City Pop，便利店冰块撞响塑料杯沿";

    const packVal = overrides.genre_pack_id ?? byId("wish-pack")?.value ?? "";
    const langVal = overrides.language_mode ?? byId("wish-lang")?.value ?? "zh";
    const vocalVal = overrides.vocal_gender ?? byId("wish-vocal")?.value ?? "female";
    const ambVal = overrides.ambience_texture ?? byId("wish-ambience")?.value ?? "vinyl_breeze";
    const formPresetVal = overrides.form_preset ?? byId("wish-form-preset")?.value ?? "standard_3m15s";
    const rawTargetDur = overrides.target_duration_seconds ?? byId("wish-target-duration")?.value ?? "";
    const parsedDur = rawTargetDur !== "" && rawTargetDur !== null ? Number(rawTargetDur) : NaN;
    const targetDurSec = Number.isFinite(parsedDur) && parsedDur >= 30
      ? Math.max(30, Math.min(600, parsedDur))
      : null;
    const autoRender = overrides.auto_render ?? Boolean(byId("wish-auto-render")?.checked);
    const personaVal = overrides.style_dna_id ?? byId("persona-select")?.value ?? "";

    const payload:WireRecord = {
      wish_text: wishText,
      character_profile: global.MusePerformance?.profile?.() ?? null,
      use_byok_playwright:Boolean(state.enginesStatus?.providers?.llm?.configured && byId("use-byok")?.checked),
      time_sig: overrides.time_sig ?? byId("wish-time-sig")?.value ?? "4/4",
      lyrics_draft: overrides.lyrics_draft ?? byId("lyrics-draft")?.value ?? "",
      genre_pack_id: packVal || null,
      language_mode: langVal,
      vocal_gender: vocalVal,
      mood_x: Number((overrides.mood_x ?? state.wishForm.mood_x).toFixed(2)),
      mood_y: Number((overrides.mood_y ?? state.wishForm.mood_y).toFixed(2)),
      game_loop_mode: Boolean(overrides.game_loop_mode ?? (formPresetVal === "game_loop_64b" ? true : (getBlueprint()?.game_loop_mode ?? false))),
      form_preset: formPresetVal || "standard_3m15s",
      target_duration_seconds: targetDurSec,
      style_dna_id: personaVal || null,
      generate_variants: true,
      auto_render: autoRender && typeof global.EventSource !== "function",
      engine_mode: state.currentProject?.engine_mode || "symbolic_whitebox",
    };

    setBusy(true);
    const btn = byId("btn-submit-wish");
    if (btn) btn.disabled = true;
    try {
      const res = await apiRequest("/api/wish", { method: "POST", body: payload });
      if (payload.character_profile) await global.MusePerformance?.attachCover?.(res.project_id);
      // Apply selected ambience texture if distinct from default
      if (ambVal && res.project?.blueprint?.ambience_texture !== ambVal) {
        const upd = await apiRequest(`/api/projects/${encodeURIComponent(res.project_id)}/blueprint`, {
          method: "PUT",
          body: { ambience_texture: ambVal },
        });
        res.project = upd.project;
      }
      if (myGen !== scope._viewGen) return res;
      applyProjectResponse(res, true);
      await refreshProjectsList();
      if (narrow()) toggleWishDock(true);
      if (autoRender && typeof global.EventSource === "function") await renderAudio();
      showToast(`${res.project.blueprint.title} (${res.project.blueprint.bpm} BPM · ${res.project.blueprint.key_root})`, "success");
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
      if (btn) btn.disabled = false;
    }
  }

  async function switchVariant(variantKey:string,opts:WireRecord = {}) {
    if (!["A", "B", "C"].includes(variantKey)) return;
    if (!state.currentProject?.variants?.[variantKey]) return;
    const savedOk = await ensureSavedBeforeAction("切换变体", opts);
    if (!savedOk) return { aborted: true, reason: "save_failed" };
    const myGen = ++scope._viewGen;
    stopPlayback();

    if (state.currentProject.isSandbox) {
      state.currentProject.active_variant = variantKey;
      state.currentProject.blueprint = JSON.parse(JSON.stringify(state.currentProject.variants[variantKey]));
      synth.setBlueprint(state.currentProject.blueprint);
      renderAll();
      emitChange("variant");
      return;
    }

    setBusy(true);
    try {
      const pid = state.currentProject.project_id;
      const body:WireRecord = { active_variant: variantKey };
      if (Number.isInteger(state.currentProject.revision)) {
        body.expected_revision = state.currentProject.revision;
      }
      const res = await apiRequest(`/api/projects/${encodeURIComponent(pid)}/blueprint`, {
        method: "PUT",
        body,
      });
      if (myGen !== scope._viewGen) return;
      applyProjectResponse(res, false);
      showToast(`Variant ${variantKey} activated`, "success");
    } catch (err) {
      if (myGen === scope._viewGen) showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  function auditionVariant(variantKey:string) {
    const vbp = state.currentProject?.variants?.[variantKey];
    if (!vbp) return;
    stopPlayback();
    const targetSec = vbp.sections.find((s) => s.kind === "Chorus") || vbp.sections[0];
    state.transport.playing = true;
    state.transport.playSource = "synth";
    updateTransportUI();
    synth.play(vbp, {
      sectionId: targetSec ? targetSec.id : null,
      loop: false,
      onTick: handleSequencerTick,
      onEnded: () => {
        state.transport.playing = false;
        updateTransportUI();
      },
    });
    showToast(`Auditioning Variant ${variantKey} (${vbp.bpm} BPM)`, "info", 2200);
  }

  async function toggleSectionLock(sectionId:string) {
    const bp = getBlueprint();
    if (!bp) return;
    const sec = bp.sections.find((s) => s.id === sectionId);
    if (!sec) return;
    sec.locked = !sec.locked;
    renderStructureTab();
    renderSectionPills();
    emitChange("lock");

    if (!state.currentProject.isSandbox) {
      scheduleBlueprintSave({ section_locks: { [sec.id]: sec.locked } });
    }
    showToast(`${sec.label}: ${sec.locked ? "Locked" : "Unlocked"}`, "info", 1800);
  }

  async function rewishSection(sectionId:string,instruction:string,opts:WireRecord = {}) {
    if (!(await ensureSavedBeforeAction("局部再许愿", opts))) return { aborted: true, reason: "save_failed" };
    if (!instruction || !instruction.trim()) {
      showToast("Please enter a re-wish instruction.", "warn");
      return null;
    }
    const pid = await ensurePersistedProject();
    const curSections = getBlueprint()?.sections || [];
    const resolvedSectionId = curSections.some((s) => s.id === sectionId)
      ? sectionId
      : (curSections.find((s) => !s.locked)?.id || curSections[0]?.id || sectionId);
    setBusy(true);
    try {
      const payload:WireRecord = {
        target_section_id: resolvedSectionId,
        rewish_instruction: instruction.trim(),
      };
      if (opts.energy_delta !== undefined && opts.energy_delta !== null && Number(opts.energy_delta) !== 0) {
        payload.energy_delta = Number(opts.energy_delta);
      }
      if (Array.isArray(opts.new_chord_symbols) && opts.new_chord_symbols.length) {
        payload.new_chord_symbols = opts.new_chord_symbols;
      }
      if (Array.isArray(opts.new_lyrics_lines) && opts.new_lyrics_lines.length) {
        payload.new_lyrics_lines = opts.new_lyrics_lines;
      }

      const res = await apiRequest(`/api/projects/${encodeURIComponent(pid)}/rewish`, {
        method: "POST",
        body: payload,
      });
      applyProjectResponse(res, false);
      const rep = res.rewish_report || {};
      if (rep.modified === false) {
        showToast(rep.reason || "Section is locked; unlock before re-wishing.", "warn");
      } else {
        showToast(`Re-wished ${sectionId} (energy ${Math.round((rep.new_energy || 0.6) * 100)}%)`, "success");
      }
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function rerollTrack(trackName:string,sectionId:string|null = null,opts:WireRecord = {}) {
    if (!(await ensureSavedBeforeAction("单轨重抽", opts))) return { aborted: true, reason: "save_failed" };
    const pid = await ensurePersistedProject();
    setBusy(true);
    try {
      const res = await apiRequest(`/api/projects/${encodeURIComponent(pid)}/reroll-track`, {
        method: "POST",
        body: {
          track_name: trackName,
          section_id: sectionId || null,
        },
      });
      applyProjectResponse(res, false);
      showToast(`Rerolled track: ${trackName}${sectionId ? ` (${sectionId})` : ""}`, "success");
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function runProsodyFix(sectionId:string|null = null, applyFix = true, lyricsLines:WireRecord[]|string[]|null = null,opts:WireRecord = {}) {
    if (!(await ensureSavedBeforeAction("词曲对齐体检", opts))) return { aborted: true, reason: "save_failed" };
    const pid = await ensurePersistedProject();
    const curSections = getBlueprint()?.sections || [];
    const resolvedSecId =
      sectionId && curSections.some((s) => s.id === sectionId)
        ? sectionId
        : sectionId
          ? (curSections.find((s) => s.lyrics_lines?.length)?.id || curSections[0]?.id || null)
          : null;
    setBusy(true);
    try {
      const payload:WireRecord = {
        section_id: resolvedSecId,
        expected_revision: state.currentProject?.revision,
        apply_fix: Boolean(applyFix),
      };
      if (Array.isArray(lyricsLines)) {
        payload.lyrics_lines = lyricsLines;
        if(opts.rhyme)payload.rhyme_edit=true;
      }
      const res = await apiRequest(`/api/projects/${encodeURIComponent(pid)}/prosody-fix`, {
        method: "POST",
        body: payload,
      });
      applyProjectResponse(res, false);
      const rep = sectionId ? res.section_reports?.[sectionId] : Object.values<WireRecord>(res.section_reports || {})[0];
      const pScore = rep ? rep.prosody_score : "—";
      const lScore = res.lyric_lint ? res.lyric_lint.score : "—";
      showToast(
        `${applyFix ? "Prosody aligned" : "Prosody audited"} · Score ${pScore} / Lint ${lScore}`,
        res.lyric_lint?.passed === false ? "warn" : "success"
      );
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function syncPatternDsl(sectionId:string,direction = "dsl_to_notes", payloadData:WireRecord = {}) {
    if (!(await ensureSavedBeforeAction("同步乐谱", payloadData))) return { aborted: true, reason: "save_failed" };
    const pid = await ensurePersistedProject();
    const curSections = getBlueprint()?.sections || [];
    const resolvedSecId = curSections.some((s) => s.id === sectionId)
      ? sectionId
      : (curSections.find((s) => !s.locked)?.id || curSections[0]?.id || sectionId);
    setBusy(true);
    try {
      const body:WireRecord = {
        section_id: resolvedSecId,
        expected_revision: state.currentProject?.revision,
        track_name: payloadData.track_name || rollTrackName(),
        direction,
      };
      if (direction === "dsl_to_notes") {
        body.pattern_dsl = payloadData.pattern_dsl ?? byId("musepattern-input")?.value ?? "";
      } else {
        body.melody_notes = payloadData.melody_notes ?? rollEvents(getActiveSection());
      }
      const res = await apiRequest(`/api/projects/${encodeURIComponent(pid)}/pattern-sync`, {
        method: "POST",
        body,
      });
      if (pid !== state.currentProject?.project_id) return res;
      applyProjectResponse(res, false);
      const dsl = byId("musepattern-input");
      if (dsl && state.activeSectionId === resolvedSecId && rollTrackName() === body.track_name) {
        dsl.value = res.pattern_dsl ?? body.pattern_dsl ?? dsl.value;
      }
      showToast(
        direction === "dsl_to_notes" ? "⇄ MusePattern → Piano Roll synced" : "⇄ Piano Roll → MusePattern synced",
        "success",
        2000
      );
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function commitCapturedNotes(pin:CapturePin, notes:ReadonlyArray<CapturedNote>):Promise<CaptureSaveResult> {
    // This path must not flush, materialize a sandbox, or substitute any section.
    if (!captureStillCurrent(scope,pin,true) || !validCapturedNotes(notes,pin.steps)) return 'stale';
    const prior=rollEvents(pin.section);
    if (prior.length+notes.length>MAX_TRACK_NOTES) return 'stale';
    const merged=[...prior,...notes].sort((a,b)=>a.beat-b.beat);
    if (pin.sandbox) {
      if (pin.field) pin.section[pin.field]=merged;
      else (pin.section.track_notes ??= {})[pin.track]=merged;
      synth.setBlueprint(getBlueprint());
      scope.drawPianoRoll();
      scope.renderPreviewTab();
      emitChange('note-capture');
      return 'sandbox';
    }
    try {
      const res=await apiRequest('/api/projects/'+encodeURIComponent(pin.projectId)+'/pattern-sync', {
        method:'POST',body:{section_id:pin.sectionId,expected_revision:pin.revision,
          track_name:pin.track,direction:'notes_to_dsl',melody_notes:merged},
      });
      const next=res?.project;
      if (res?.project_id!==pin.projectId || res.section_id!==pin.sectionId || res.track_name!==pin.track ||
          next?.project_id!==pin.projectId || next.active_variant!==pin.variant || next.revision!==pin.revision+1) return 'unchecked';
      if (!captureStillCurrent(scope,pin,true)) return 'saved-other-view';
      applyProjectResponse(res,false);
      return 'saved';
    } catch (error) {
      const code=(error as {status?:number})?.status;
      return code===409 || code===404 ? 'conflict' : 'unchecked';
    }
  }

  async function renderAudio(opts:WireRecord = {}) {
    if (!(await ensureSavedBeforeAction("离线渲染", opts))) return { aborted: true, reason: "save_failed" };
    const pid = await ensurePersistedProject();
    const myGen = scope._viewGen;
    const startRevision = state.currentProject?.revision;
    setBusy(true);
    try {
      const engineMode = opts.engine_mode || state.currentProject?.engine_mode || "symbolic_whitebox";
      const res = await runJob(pid, "render", {
        method: "POST",
        body: {
          engine_mode: engineMode,
          prefer_edge_tts: Boolean(opts.prefer_edge_tts ?? state.preferEdgeTts),
          fallback_to_whitebox: !opts.repaint_section_id && !(engineMode === "openvoice_v2" && byId("voice-card")?.value),
          ...(opts.repaint_section_id ? {repaint_section_id:opts.repaint_section_id} : {}),
          ...(engineMode === "openvoice_v2" && byId("voice-card")?.value ? {voice_id:byId("voice-card").value} : {}),
          run_qa: true,
        },
      });
      if (myGen !== scope._viewGen || state.currentProject?.project_id !== pid) return res;
      if (getPendingSaveState().dirty || state.currentProject?.revision !== startRevision) {
        showToast("任务已完成，已保留操作期间的编辑。", "info");
        return res;
      }
      applyProjectResponse(res, false);
      await refreshProjectsList();
      const qa = res.qa_report || {};
      showToast(
        `Rendered (${res.render_result?.engine || engineMode}) · Gate QA ${qa.passed ? "PASS" : "CHECK"} ${qa.overall_score ?? ""}`,
        qa.passed ? "success" : "warn",
        4000
      );
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function exportBundle(opts:WireRecord = {}) {
    if (!(await ensureSavedBeforeAction("导出发布包", opts))) return { aborted: true, reason: "save_failed" };
    const pid = await ensurePersistedProject();
    const myGen = scope._viewGen;
    const startRevision = state.currentProject?.revision;
    setBusy(true);
    try {
      const res = await runJob(pid, "export", {
        method: "POST",
        body: { create_zip: opts.create_zip ?? true,
          sample_rate: state.currentProject?.render_manifests?.audio?.sample_rate ?? 44100 },
      });
      if (myGen !== scope._viewGen || state.currentProject?.project_id !== pid) return res;
      if (getPendingSaveState().dirty || state.currentProject?.revision !== startRevision) {
        showToast("任务已完成，已保留操作期间的编辑。", "info");
        return res;
      }
      state.lastExportResult = res;
      applyProjectResponse(res, false);
      await refreshProjectsList();
      renderExportModalContent(res);
      openModal("modal-export");
      const zipBlocked = Boolean(res?.export_result?.release_zip_blocked);
      const origBlocked = Boolean(res?.export_result?.originality_blocked);
      const origNeedsReview = res?.export_result?.originality_status === "review_required";
      showToast(
        !zipBlocked
          ? "Commercial multi-format bundle exported!"
          : origNeedsReview
            ? "Reference StyleDNA unavailable. Originality review required before release."
            : origBlocked
              ? "Originality collision on this variant — draft kept, release ZIP withheld."
              : "QA gate did not pass — diagnostic files exported, release ZIP withheld.",
        !zipBlocked ? "success" : "warn",
        4500
      );
      return res;
    } catch (err) {
      showToast(err.message, "error");
      throw err;
    } finally {
      setBusy(false);
    }
  }

  async function uploadStyleDnaFiles(fileList:FileList|File[]) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    const pname = (byId("persona-name-input")?.value || "").trim();
    if (pname) fd.append("persona_name", pname);

    setBusy(true);
    try {
      const res = await apiRequest("/api/style/learn", { method: "POST", body: fd });
      state.lastStyleDna = res.style_dna;
      const perRes = await apiRequest("/api/style/personas");
      state.personas = perRes.personas || [];
      populatePersonasSelect(res.style_dna?.id);
      renderStylePullSheet(res.style_dna);
      showToast(`Style DNA learned: ${res.style_dna.name} (${res.style_dna.bpm} BPM)`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function submitHumWavBlob(wavBlob:Blob,filename = "mic_hum.wav") {
    const fd = new FormData();
    fd.append("file", wavBlob, filename);
    const wishText =
      (byId("wish-input")?.value || "").trim() || "根据哼唱动机编配温暖律动编曲";
    fd.append("wish_text", wishText);
    const packVal = byId("wish-pack")?.value || "";
    if (packVal) fd.append("genre_pack_id", packVal);
    fd.append("language_mode", byId("wish-lang")?.value || "zh");
    fd.append("vocal_gender", byId("wish-vocal")?.value || "female");
    fd.append("time_sig", byId("wish-time-sig")?.value || "4/4");
    const autoRender = Boolean(byId("wish-auto-render")?.checked);
    fd.append("auto_render", autoRender && typeof global.EventSource !== "function" ? "true" : "false");

    setBusy(true);
    try {
      const res = await apiRequest("/api/hum-to-song", { method: "POST", body: fd });
      state.lastHumMotif = res.motif;
      applyProjectResponse(res, true);
      await refreshProjectsList();
      renderHumMotifCard(res.motif);
      if (narrow()) toggleWishDock(true);
      if (autoRender && typeof global.EventSource === "function") await renderAudio();
      showToast(
        `Hum converted! ${res.motif.note_count} notes · ${res.motif.detected_key} ${res.motif.detected_scale} · ${res.motif.bpm} BPM`,
        "success",
        4200
      );
      return res;
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  // ====================================================================
  return {refreshBootstrap, refreshProjectsList, selectProject, deleteCurrentProject, submitWish, switchVariant, auditionVariant, toggleSectionLock, rewishSection, rerollTrack, runProsodyFix, syncPatternDsl, commitCapturedNotes, renderAudio, exportBundle, uploadStyleDnaFiles, submitHumWavBlob};
}
