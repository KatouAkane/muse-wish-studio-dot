import type { StudioRuntime } from '../runtime.js';
import type { Project, Section } from '../types.js';
import type { RollNote } from './ports.js';

export const MAX_HELD_NOTES = 24;
export const MAX_TAKE_NOTES = 256;
export const MAX_TRACK_NOTES = 4096;
const STEPS_PER_QUARTER = 4;
const KEY_CODES = 'KeyZ KeyS KeyX KeyD KeyC KeyV KeyG KeyB KeyH KeyN KeyJ KeyM KeyQ Digit2 KeyW Digit3 KeyE KeyR Digit5 KeyT Digit6 KeyY Digit7 KeyU'.split(' ');

export function keyboardPitch(code: string): number | null {
  const index = KEY_CODES.indexOf(code);
  return index < 0 ? null : 48 + index;
}

export type MidiNote = {type:'on'|'off'; channel:number; pitch:number; velocity:number} | {type:'clear'; channel:number};
export function midiNote(data: ArrayLike<number> | null): MidiNote | null {
  if (!data || data.length !== 3) return null;
  const [status, first, second] = [data[0], data[1], data[2]];
  if (!Number.isInteger(status) || status < 128 || status > 239 ||
      ![first,second].every(v => Number.isInteger(v) && v >= 0 && v <= 127)) return null;
  const type = status >> 4, channel = status & 15;
  if (type === 11 && (first === 120 || first === 123)) return {type:'clear',channel};
  if (type !== 8 && type !== 9) return null;
  if (first < 24 || first > 96) return null;
  return {type:type === 8 || second === 0 ? 'off' : 'on',channel,pitch:first,velocity:second};
}

export type CapturedNote = Required<RollNote>;
type HeldNote = {pitch:number; velocity:number; start:number};
export class PianoTake {
  private held = new Map<string,HeldNote>();
  private ended: CapturedNote[] = [];
  private latest: number;
  constructor(private bpm:number, private totalSteps:number, private originBeat:number, private started:number) {
    this.latest = started;
  }
  private position(at:number): number {
    this.latest = Math.max(this.latest, Number.isFinite(at) ? at : this.latest);
    return (this.originBeat + (this.latest - this.started) * this.bpm / 60000) * STEPS_PER_QUARTER;
  }
  on(id:string, pitch:number, velocity:number, at:number): boolean {
    if (this.held.has(id) || this.held.size >= MAX_HELD_NOTES ||
        this.ended.length + this.held.size >= MAX_TAKE_NOTES ||
        !Number.isInteger(pitch) || pitch < 24 || pitch > 96 ||
        !Number.isInteger(velocity) || velocity < 1 || velocity > 127) return false;
    const start = Math.floor(this.position(at) + 1e-9);
    if (start < 0 || start >= this.totalSteps) return false;
    this.held.set(id,{pitch,velocity,start});
    return true;
  }
  off(id:string, at:number): void {
    const note = this.held.get(id);
    if (!note) return;
    this.held.delete(id);
    const end = Math.min(this.totalSteps, note.start + 16, Math.max(note.start + 1, Math.round(this.position(at))));
    this.ended.push({pitch:note.pitch,velocity:note.velocity,beat:note.start/4,duration:(end-note.start)/4});
  }
  release(prefix:string, at:number): void {
    for (const id of this.held.keys()) if (id.startsWith(prefix)) this.off(id,at);
  }
  finish(at:number): CapturedNote[] {
    this.release('',at);
    return [...this.ended].sort((a,b) => a.beat-b.beat || a.pitch-b.pitch);
  }
}

export interface CapturePin {
  project: Project;
  section: Section;
  projectId: string;
  sectionId: string;
  variant: string;
  revision: number | undefined;
  generation: number;
  sandbox: boolean;
  layer: string;
  track: string;
  field: 'melody_notes'|'bass_notes'|'arp_notes'|null;
  bpm: number;
  meter: string;
  steps: number;
  fingerprint: string;
}
export type CaptureSaveResult = 'saved'|'sandbox'|'stale'|'conflict'|'unchecked'|'saved-other-view';

function scopeMatches(scope:StudioRuntime, project:Project, section:Section, ignoreOwnBusy:boolean): boolean {
  if ((!ignoreOwnBusy && scope.state.busy) || scope.state.jobPending || scope.rollDrag.mode ||
      scope.state.activeTab !== 'pianoroll' || scope.state.activeSectionId !== section.id ||
      scope.state.currentProject !== project || section.locked ||
      scope.global.document.hidden) return false;
  const save=scope.getPendingSaveState();
  return !save.dirty && !save.patch && !save.hasConflict && !save.hasInFlight && !scope._resolveInFlight;
}

export function capturePin(scope:StudioRuntime): CapturePin | null {
  const { state } = scope;
  const project=state.currentProject, section=scope.getActiveSection(), bp=scope.getBlueprint();
  if (!project || !section || !bp || !scopeMatches(scope,project,section,false)) return null;
  const track=scope.rollTrackName(), layer=state.rollLayer;
  const tr=bp.tracks_mix?.find(t => t.name===track);
  if (track==='chords' || track==='drums' || (track!=='vocal' && (!tr || tr.role==='drums' || tr.role==='perc'))) return null;
  const bpm=Number(bp.bpm), meter=String(bp.time_sig || '4/4');
  const steps=section.bars * scope.barLength(bp) * 4;
  const sandbox=project.isSandbox===true;
  if (!project.project_id || !project.active_variant || (!sandbox && (!Number.isSafeInteger(project.revision) || project.revision < 0)) ||
      !Number.isFinite(bpm) || bpm <= 0 || bpm > 400 || !Number.isSafeInteger(steps) || steps < 1 || steps > 4096) return null;
  const notes=scope.rollEvents(section);
  if (!Array.isArray(notes) || notes.length >= MAX_TRACK_NOTES) return null;
  const field=track==='vocal'?'melody_notes':track==='bass'?'bass_notes':track==='arp'?'arp_notes':null;
  return {project,section,projectId:project.project_id,sectionId:section.id,variant:project.active_variant,
    revision:project.revision,generation:scope._viewGen,sandbox,layer,track,field,bpm,meter,steps,fingerprint:JSON.stringify(notes)};
}

export function captureStillCurrent(scope:StudioRuntime, pin:CapturePin, compareNotes=false, ignoreOwnBusy=false): boolean {
  const bp=scope.getBlueprint();
  return Boolean(bp && scopeMatches(scope,pin.project,pin.section,ignoreOwnBusy) && scope.getActiveSection()===pin.section &&
    pin.project.project_id===pin.projectId && pin.project.active_variant===pin.variant && pin.project.revision===pin.revision &&
    scope._viewGen===pin.generation && scope.state.rollLayer===pin.layer && scope.rollTrackName()===pin.track &&
    Number(bp.bpm)===pin.bpm && String(bp.time_sig || '4/4')===pin.meter && pin.section.bars*scope.barLength(bp)*4===pin.steps &&
    (!compareNotes || JSON.stringify(scope.rollEvents(pin.section))===pin.fingerprint));
}

export function validCapturedNotes(notes:ReadonlyArray<CapturedNote>, steps:number): boolean {
  return notes.length > 0 && notes.length <= MAX_TAKE_NOTES && notes.every(n =>
    Number.isInteger(n.pitch) && n.pitch>=24 && n.pitch<=96 && Number.isInteger(n.velocity) && n.velocity>=1 && n.velocity<=127 &&
    Number.isInteger(n.beat*4) && n.beat>=0 && Number.isInteger(n.duration*4) && n.duration>=.25 && n.duration<=4 &&
    (n.beat+n.duration)*4<=steps);
}
