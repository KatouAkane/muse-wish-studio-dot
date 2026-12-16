import type { StudioRuntime } from '../runtime.js';
import type { InteractionPorts, RollDrag, RollNote, RollMetrics } from './ports.js';
import type { WireRecord } from '../types.js';
import { installLiveNoteInput } from './live-note-input.js';

export function installPiano(scope: StudioRuntime): Pick<InteractionPorts, "PIANO_KEY_W" | "rollDrag" | "layers" | "rollTrackName" | "rollEvents" | "getRollMetrics" | "drawPianoRoll" | "setupPianoRollEvents"> {
  const { global, state, synth } = scope;
  const {byId} = scope;
  const midiToNoteName = (...args: Parameters<StudioRuntime["midiToNoteName"]>) => scope.midiToNoteName(...args);
  const isBlackKey = (...args: Parameters<StudioRuntime["isBlackKey"]>) => scope.isBlackKey(...args);
  const getScalePitchClasses = (...args: Parameters<StudioRuntime["getScalePitchClasses"]>) => scope.getScalePitchClasses(...args);
  const getBlueprint = (...args: Parameters<StudioRuntime["getBlueprint"]>) => scope.getBlueprint(...args);
  const getActiveSection = (...args: Parameters<StudioRuntime["getActiveSection"]>) => scope.getActiveSection(...args);
  const showToast = (...args: Parameters<StudioRuntime["showToast"]>) => scope.showToast(...args);
  const scheduleBlueprintSave = (...args: Parameters<StudioRuntime["scheduleBlueprintSave"]>) => scope.scheduleBlueprintSave(...args);
  const syncPatternDsl = (...args: Parameters<StudioRuntime["syncPatternDsl"]>) => scope.syncPatternDsl(...args);
  const renderPreviewTab = (...args: Parameters<StudioRuntime["renderPreviewTab"]>) => scope.renderPreviewTab(...args);
  const barLength = (...args: Parameters<StudioRuntime["barLength"]>) => scope.barLength(...args);
  const accentSteps = (...args: Parameters<StudioRuntime["accentSteps"]>) => scope.accentSteps(...args);
  const drawVelocity = (...args: Parameters<StudioRuntime["drawVelocity"]>) => scope.drawVelocity(...args);

  const PIANO_KEY_W = 54;
  const PIANO_HEADER_H = 22;
  const rollDrag: RollDrag = {
    mode: null, // "move" | "resize" | null
    noteIdx: -1,
    startBeatOffset: 0,
    lastPitch: -1,
    dirty: false,
  };

  const layers = {vocal:"melody_notes",bass:"bass_notes",arp:"arp_notes"};
  function rollTrackName(): string {
    return Object.keys(layers).find(k => layers[k] === state.rollLayer) || state.rollLayer.slice(6);
  }
  let chordEdit: { sec: WireRecord; notes: RollNote[] } | undefined;
  function rollEvents(sec: WireRecord | null): RollNote[] {
    if (!sec) return [];
    const name = rollTrackName();
    if (name === "chords") {
      if (chordEdit?.sec !== sec) chordEdit = {sec, notes:(sec.chords || []).flatMap((c,i) =>
        (c.midi_voicing || []).map(pitch => ({pitch,beat:c.beat ?? i*barLength(),duration:c.duration || barLength(),velocity:c.velocities?.[pitch] ?? 85})))};
      return chordEdit.notes;
    }
    if (Object.hasOwn(layers,name)) return sec[state.rollLayer] || [];
    return sec.track_notes?.[name] || [];
  }
  function getRollMetrics(): RollMetrics {
    const canvas = byId("piano-roll-canvas");
    const sec = getActiveSection();
    const bars = Math.max(1, Number(sec?.bars || 4));
    const totalBeats = bars * barLength();
    const isBass = state.rollLayer === "bass_notes";
    let minPitch = isBass ? 33 : 57;
    let maxPitch = isBass ? 60 : 81;

    const notes = rollEvents(sec);
    for (const n of notes) {
      const p = Number(n.pitch || 60);
      if (p < minPitch) minPitch = Math.max(24, p - 1);
      if (p > maxPitch) maxPitch = Math.min(96, p + 1);
    }

    const rect = canvas ? canvas.getBoundingClientRect() : { width: 900, height: 248 };
    const cssW = Math.max(360, rect.width || 900);
    const cssH = Math.max(220, rect.height || 248);
    const rows = maxPitch - minPitch + 1;
    const rowH = (cssH - PIANO_HEADER_H) / rows;
    const beatW = (cssW - PIANO_KEY_W) / totalBeats;

    return { canvas, sec, notes, bars, totalBeats, minPitch, maxPitch, rows, rowH, beatW, cssW, cssH };
  }

  function drawPianoRoll() {
    const m = getRollMetrics();
    if (!m.canvas) return;
    const dpr = global.devicePixelRatio || 1;
    drawVelocity(m,dpr);
    const targetW = Math.round(m.cssW * dpr);
    const targetH = Math.round(m.cssH * dpr);
    if (m.canvas.width !== targetW || m.canvas.height !== targetH) {
      m.canvas.width = targetW;
      m.canvas.height = targetH;
    }

    const ctx = m.canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    const bp = getBlueprint();
    const scalePcs = getScalePitchClasses(bp?.key_root || "C", bp?.scale_mode || "major");

    // 1. Background
    const style=global.getComputedStyle?.(m.canvas);
    const ink=(key,fallback)=>style?.getPropertyValue?.("--"+key)?.trim()||fallback;
    ctx.fillStyle = ink("bg-input","transparent");
    ctx.fillRect(0, 0, m.cssW, m.cssH);

    // 2. Chord Ruler Header
    ctx.fillStyle = ink("bg-panel","transparent");
    ctx.fillRect(0, 0, m.cssW, PIANO_HEADER_H);
    ctx.strokeStyle = "rgba(148, 180, 228, 0.2)";
    ctx.beginPath();
    ctx.moveTo(0, PIANO_HEADER_H);
    ctx.lineTo(m.cssW, PIANO_HEADER_H);
    ctx.stroke();

    const chords = m.sec?.chords || [];
    ctx.font = "700 11px JetBrains Mono, monospace";
    const barW = barLength() * m.beatW;
    for (let b = 0; b < m.bars; b += 1) {
      const x = PIANO_KEY_W + b * barW;
      const ch = chords[b % Math.max(1, chords.length)];
      ctx.fillStyle = ink("aurora-cyan","currentColor");
      ctx.fillText(`Bar ${b + 1}${ch ? ` · ${ch.symbol}` : ""}`, x + 6, 15, Math.max(24, barW - 12));
    }

    // 3. Pitch Rows + Left Piano Keys
    for (let p = m.maxPitch; p >= m.minPitch; p -= 1) {
      const rowIdx = m.maxPitch - p;
      const y = PIANO_HEADER_H + rowIdx * m.rowH;
      const black = isBlackKey(p);
      const inScale = scalePcs.has(((p % 12) + 12) % 12);

      // Grid row fill
      if (inScale) {
        ctx.fillStyle = black ? "rgba(46, 230, 214, 0.045)" : "rgba(46, 230, 214, 0.07)";
      } else {
        ctx.fillStyle = ink(black?"bg-chassis":"bg-panel","transparent");
      }
      ctx.fillRect(PIANO_KEY_W, y, m.cssW - PIANO_KEY_W, m.rowH);

      // Horizontal hairline
      ctx.strokeStyle = p % 12 === 0 ? "rgba(46, 230, 214, 0.25)" : "rgba(148, 180, 228, 0.08)";
      ctx.beginPath();
      ctx.moveTo(PIANO_KEY_W, y + m.rowH);
      ctx.lineTo(m.cssW, y + m.rowH);
      ctx.stroke();

      // Piano Key
      ctx.fillStyle = black ? "#0d1322" : "#cfd9ea";
      ctx.fillRect(0, y, PIANO_KEY_W - 1, Math.max(1, m.rowH - 0.6));
      if (p % 12 === 0 || m.rowH >= 11) {
        ctx.font = "600 8.5px JetBrains Mono, monospace";
        ctx.fillStyle = black ? "#8ea4c8" : "#111827";
        ctx.fillText(midiToNoteName(p), 5, y + Math.min(m.rowH - 1.5, m.rowH * 0.78));
      }
    }

    // 4. Vertical Beat & Bar Grid
    for (let s = 0; s <= m.totalBeats * 4; s += 1) {
      const beat = s * 0.25;
      const x = PIANO_KEY_W + beat * m.beatW;
      const isBar = s % (4*barLength()) === 0;
      const isBeat = s % accentSteps() === 0;
      ctx.strokeStyle = isBar
        ? "rgba(46, 230, 214, 0.34)"
        : isBeat
          ? "rgba(148, 180, 228, 0.16)"
          : "rgba(148, 180, 228, 0.05)";
      ctx.lineWidth = isBar ? 1.2 : 1;
      ctx.beginPath();
      ctx.moveTo(x, PIANO_HEADER_H);
      ctx.lineTo(x, m.cssH);
      ctx.stroke();
    }

    // 5. Note Blocks
    const layerColors = {
      melody_notes: ["#72d1cd", "#57999e"],
      bass_notes: ["#26d782", "#149c7c"],
      arp_notes: ["#38bdf8", "#57999e"],
    };
    const [cStart, cEnd] = layerColors[state.rollLayer] || layerColors.melody_notes;

    m.notes.forEach((n, idx) => {
      const x = PIANO_KEY_W + Number(n.beat || 0) * m.beatW;
      const w = Math.max(8, Number(n.duration || 0.5) * m.beatW - 1.5);
      const y = PIANO_HEADER_H + (m.maxPitch - Number(n.pitch || 60)) * m.rowH + 0.8;
      const h = Math.max(5, m.rowH - 1.6);

      const grad = ctx.createLinearGradient(x, y, x + w, y);
      grad.addColorStop(0, cStart);
      grad.addColorStop(1, cEnd);
      ctx.fillStyle = grad;

      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 3);
      ctx.fill();

      ctx.strokeStyle = rollDrag.noteIdx === idx ? "#ffffff" : "rgba(255, 255, 255, 0.38)";
      ctx.lineWidth = rollDrag.noteIdx === idx ? 1.6 : 0.8;
      ctx.stroke();

      // Right resize handle indicator
      ctx.fillStyle = "rgba(6, 9, 17, 0.45)";
      ctx.fillRect(x + w - 3.5, y + 1.5, 2.5, Math.max(2, h - 3));

      if (w >= 26 && h >= 8) {
        ctx.font = "700 8.5px JetBrains Mono, monospace";
        ctx.fillStyle = "#060911";
        ctx.fillText(midiToNoteName(n.pitch), x + 4, y + h * 0.76);
      }
    });

    // 6. Live Sequencer Playhead Line
    if (state.transport.playing && state.transport.playingSectionId === m.sec?.id) {
      const px = PIANO_KEY_W + state.transport.sectionBeat * m.beatW;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.shadowColor = "#72d1cd";
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(px, PIANO_HEADER_H);
      ctx.lineTo(px, m.cssH);
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    ctx.restore();
  }

  function setupPianoRollEvents() {
    const canvas = byId("piano-roll-canvas");
    if (!canvas) return;
    installLiveNoteInput(scope,canvas);

    function hitTest(ev) {
      const m = getRollMetrics();
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const pitch = Math.max(
        m.minPitch,
        Math.min(m.maxPitch, m.maxPitch - Math.floor((y - PIANO_HEADER_H) / m.rowH))
      );
      const rawBeat = (x - PIANO_KEY_W) / m.beatW;
      const snapBeat = Math.max(0, Math.min(m.totalBeats - 0.25, Math.floor(rawBeat * 4) / 4));

      let hitIdx = -1;
      let hitEdge = false;
      for (let i = m.notes.length - 1; i >= 0; i -= 1) {
        const n = m.notes[i];
        const nx = PIANO_KEY_W + Number(n.beat || 0) * m.beatW;
        const nw = Math.max(8, Number(n.duration || 0.5) * m.beatW);
        const ny = PIANO_HEADER_H + (m.maxPitch - Number(n.pitch || 60)) * m.rowH;
        if (x >= nx && x <= nx + nw && y >= ny && y <= ny + m.rowH) {
          hitIdx = i;
          hitEdge = x >= nx + nw - 8;
          break;
        }
      }
      return { m, x, y, pitch, rawBeat, snapBeat, hitIdx, hitEdge };
    }

    function commitRollChanges(sec) {
      if (!sec) return;
      const notes = rollEvents(sec).sort((a,b) => a.beat-b.beat);
      if (rollTrackName() === "chords") {
        (sec.chords || []).forEach((c,i) => {
          c.midi_voicing = notes.filter(n => Math.floor(n.beat/barLength()) === i).map(n => n.pitch);
        });
      }
      synth.setBlueprint(getBlueprint());
      drawPianoRoll();
      renderPreviewTab();

      if (state.currentProject && !state.currentProject.isSandbox) {
        syncPatternDsl(sec.id, "notes_to_dsl", {track_name:rollTrackName(),melody_notes:notes}).catch(() => {
          scheduleBlueprintSave({sections:getBlueprint().sections});
        });
      }
    }

    const previewTrackForLayer = rollTrackName;

    canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button === 2) return; // handled by contextmenu
      const h = hitTest(ev);
      if (h.y < PIANO_HEADER_H) return;

      // Left piano key audition
      if (h.x < PIANO_KEY_W) {
        synth.previewNote(h.pitch, previewTrackForLayer());
        return;
      }

      if (!h.m.sec) return;
      if (h.m.sec.locked) {
        showToast("Section is locked — unlock to edit notes.", "warn", 2000);
        return;
      }

      if (h.hitIdx >= 0) {
        const note = h.m.notes[h.hitIdx];
        rollDrag.mode = h.hitEdge ? "resize" : "move";
        rollDrag.noteIdx = h.hitIdx;
        rollDrag.startBeatOffset = h.rawBeat - Number(note.beat || 0);
        rollDrag.lastPitch = Number(note.pitch || 60);
        rollDrag.dirty = false;
        synth.previewNote(note.pitch, previewTrackForLayer());
        canvas.setPointerCapture(ev.pointerId);
        drawPianoRoll();
      } else {
        // Add new note and audition immediately
        const newNote = {
          beat: Number(h.snapBeat.toFixed(3)),
          duration: 0.5,
          pitch: h.pitch,
          velocity: 94,
        };
        const track = rollTrackName();
        if (Object.hasOwn(layers, track)) h.m.sec[state.rollLayer] = h.m.notes;
        else if (track !== "chords") (h.m.sec.track_notes ??= {})[track] = h.m.notes;
        h.m.notes.push(newNote);
        rollDrag.mode = "move";
        rollDrag.noteIdx = h.m.notes.length - 1;
        rollDrag.startBeatOffset = 0;
        rollDrag.lastPitch = h.pitch;
        rollDrag.dirty = true;
        synth.previewNote(h.pitch, previewTrackForLayer());
        canvas.setPointerCapture(ev.pointerId);
        drawPianoRoll();
      }
    });

    canvas.addEventListener("pointermove", (ev) => {
      const h = hitTest(ev);
      const hoverEl = byId("roll-hover-note");
      if (hoverEl) {
        hoverEl.textContent =
          h.x >= PIANO_KEY_W && h.y >= PIANO_HEADER_H
            ? `${midiToNoteName(h.pitch)} · Beat ${h.snapBeat.toFixed(2)}`
            : midiToNoteName(h.pitch);
      }

      if (!rollDrag.mode || rollDrag.noteIdx < 0) {
        canvas.style.cursor = h.x < PIANO_KEY_W ? "pointer" : h.hitEdge ? "ew-resize" : h.hitIdx >= 0 ? "grab" : "crosshair";
        return;
      }

      const note = h.m.notes[rollDrag.noteIdx];
      if (!note) return;

      if (rollDrag.mode === "move") {
        const nextBeat = Math.max(
          0,
          Math.min(h.m.totalBeats - 0.25, Math.round((h.rawBeat - rollDrag.startBeatOffset) * 4) / 4)
        );
        if (nextBeat !== note.beat || h.pitch !== note.pitch) {
          note.beat = Number(nextBeat.toFixed(3));
          note.pitch = h.pitch;
          rollDrag.dirty = true;
          if (h.pitch !== rollDrag.lastPitch) {
            rollDrag.lastPitch = h.pitch;
            synth.previewNote(h.pitch, previewTrackForLayer());
          }
          drawPianoRoll();
        }
      } else if (rollDrag.mode === "resize") {
        const nextDur = Math.max(0.25, Math.min(4.0, Math.round((h.rawBeat - Number(note.beat || 0)) * 4) / 4));
        if (nextDur !== note.duration) {
          note.duration = Number(nextDur.toFixed(3));
          rollDrag.dirty = true;
          drawPianoRoll();
        }
      }
    });

    canvas.addEventListener("pointerup", (ev) => {
      if (!rollDrag.mode) return;
      const sec = getActiveSection();
      const wasDirty = rollDrag.dirty;
      rollDrag.mode = null;
      rollDrag.noteIdx = -1;
      rollDrag.dirty = false;
      try {
        canvas.releasePointerCapture(ev.pointerId);
      } catch (_e) {}
      if (wasDirty) {
        commitRollChanges(sec);
      } else {
        drawPianoRoll();
      }
    });

    canvas.addEventListener("contextmenu", (ev) => {
      ev.preventDefault();
      const h = hitTest(ev);
      if (h.hitIdx >= 0 && h.m.sec && !h.m.sec.locked) {
        h.m.notes.splice(h.hitIdx, 1);
        commitRollChanges(h.m.sec);
      }
    });

    canvas.addEventListener("dblclick", (ev) => {
      const h = hitTest(ev);
      if (h.hitIdx >= 0 && h.m.sec && !h.m.sec.locked) {
        h.m.notes.splice(h.hitIdx, 1);
        commitRollChanges(h.m.sec);
      }
    });
  }

  return { PIANO_KEY_W, rollDrag, layers, rollTrackName, rollEvents, getRollMetrics, drawPianoRoll, setupPianoRollEvents };
}
