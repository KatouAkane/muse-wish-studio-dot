import type {I18N} from './localization.js';
import type {midiToNoteName,isBlackKey,getScalePitchClasses,escapeHtml,formatDuration,toneBadgeText} from './music.js';
import type {InteractionPorts} from './interactions/index.js';
import type {CapturedNote,CapturePin,CaptureSaveResult} from './interactions/note-capture.js';
import type {ApiRequest,Blueprint,Choice,ConflictSummary,HumRecorder,InstrumentCatalog,Listener,PendingSaveState,
  ProjectTransitionOutcome,SaveContext,SaveOutcome,Section,SequencerTick,StudioState,WebSynth,WireRecord} from './types.js';

/** Wired once before DOMContentLoaded. Cross-slice functions remain live delegates. */
export interface StatePorts {
  synth:WebSynth; humRecorder:HumRecorder; state:StudioState;
  I18N:typeof I18N; BUILTIN_INSTRUMENT_CATALOG:InstrumentCatalog;
  CANONICAL_CORE_TRACKS:Set<string>; MAX_MIXER_TRACKS:number;
  midiToNoteName:typeof midiToNoteName; isBlackKey:typeof isBlackKey;
  getScalePitchClasses:typeof getScalePitchClasses; escapeHtml:typeof escapeHtml;
  formatDuration:typeof formatDuration; toneBadgeText:typeof toneBadgeText;
  listeners:Set<Listener>;
  inferTrackRoleJs(trackName:string,explicitRole?:string):string;
  getAllCatalogInstrumentsFormatted():{id:string;label:string}[];
  getTrackInstrumentOptions(trackName:string,currentId:string,trackRole?:string):{id:string;label:string}[];
  auditionTrackInstrument(trackName:string,instId:string,trackRole?:string):void;
  emitChange(reason?:string):void;
  t(key:string):string;
  getBlueprint():Blueprint|null;
  getActiveSection():Section|null;
  setBusy(flag:boolean):void;
  showToast(message:string,kind?:string,durationMs?:number):void;
  apiRequest:ApiRequest;
  ensurePersistedProject():Promise<string>;
  renderSaveStatusIndicator():void;
  renderConflictModal():void;
  setConflictChoice(entryId:string,choice:Choice):boolean;
  setAllConflictChoices(choice:Choice):boolean;
  inspectSaveConflict(opts?:WireRecord):Promise<ConflictSummary|null>;
  openConflictModal(opts?:WireRecord):Promise<void>;
  closeConflictModal():void;
  resolveSaveConflict(options?:WireRecord):Promise<SaveOutcome>;
  discardConflictAndReload():Promise<SaveOutcome>;
  getPendingSaveState():PendingSaveState;
  discardPendingEdits():void;
  flushBlueprintSave():Promise<SaveOutcome>;
  ensureSavedBeforeAction(actionLabel:string,opts?:WireRecord):Promise<boolean>;
  scheduleBlueprintSave(patchPayload:WireRecord):void;
  applyProjectResponse(res:WireRecord,resetSection?:boolean):void;
  refreshBootstrap():Promise<void>;
  refreshProjectsList():Promise<void>;
  selectProject(projectId:string,opts?:WireRecord):Promise<ProjectTransitionOutcome>;
  deleteCurrentProject():Promise<void>;
  submitWish(overrides?:WireRecord):Promise<WireRecord|null>;
  switchVariant(variantKey:string,opts?:WireRecord):Promise<ProjectTransitionOutcome>;
  auditionVariant(variantKey:string):void;
  toggleSectionLock(sectionId:string):Promise<void>;
  rewishSection(sectionId:string,instruction:string,opts?:WireRecord):Promise<WireRecord|null>;
  rerollTrack(trackName:string,sectionId?:string|null,opts?:WireRecord):Promise<WireRecord|null>;
  reportUiFocus():void;
  updateHistoryControls():void;
  updateCopilotUndoButton():void;
  toggleWishDock(forceState?:boolean|null):void;
  setAutoAudition(flag?:boolean|null):void;
  directorCall(commandPayload:WireRecord,opts?:WireRecord):Promise<WireRecord|null>;
  undoLastCopilotEdit(redo?:boolean):Promise<WireRecord|null>;
  initLiveCoPilotStream():void;
  runProsodyFix(sectionId?:string|null,applyFix?:boolean,lyricsLines?:WireRecord[]|string[]|null,opts?:WireRecord):Promise<WireRecord|null>;
  syncPatternDsl(sectionId:string,direction?:string,payloadData?:WireRecord):Promise<WireRecord|null>;
  commitCapturedNotes(pin:CapturePin, notes:ReadonlyArray<CapturedNote>):Promise<CaptureSaveResult>;
  renderAudio(opts?:WireRecord):Promise<WireRecord|null>;
  exportBundle(opts?:WireRecord):Promise<WireRecord|null>;
  uploadStyleDnaFiles(fileList:FileList|File[]):Promise<void>;
  submitHumWavBlob(wavBlob:Blob,filename?:string):Promise<WireRecord|null>;
  handleSequencerTick(tick:SequencerTick):void;
  startPlayback(sectionId?:string|null,seconds?:number):void;
  compareMix(useA:boolean):void;
  stopPlayback():void;
  updateTransportUI():void;
}
export type StudioRuntime = StatePorts & SaveContext & InteractionPorts & {global:StudioGlobal};
export type StudioControls = Pick<StudioRuntime,'state'|'byId'|'showToast'|'runJob'|'apiRequest'|'openModal'|'closeModal'|
  'applyProjectResponse'|'renderAll'|'stopPlayback'|'ensureSavedBeforeAction'|'getPendingSaveState'>;
export type StudioGlobal = Window & typeof globalThis;
// The ordered classic scripts install these constructors and optional plugin binders first.
declare global {
  interface Window {
    MuseWebSynth:new()=>WebSynth;
    MuseHumRecorder:new()=>HumRecorder;
    MusePerformance?:{bind?:(controls:StudioControls)=>void;sync?:()=>void;profile?:()=>WireRecord|null;attachCover?:(projectId:string)=>Promise<unknown>};
    MuseMV?:{bind?:(controls:StudioControls)=>void};
    __museStore?:StudioPublicStore;
  }
}
export type StudioPublicStore = Pick<StatePorts,'state'|'synth'|'selectProject'|'submitWish'|'switchVariant'|
  'auditionVariant'|'toggleSectionLock'|'rewishSection'|'rerollTrack'|'directorCall'|'undoLastCopilotEdit'|
  'toggleWishDock'|'setAutoAudition'|'runProsodyFix'|'syncPatternDsl'|'scheduleBlueprintSave'|'flushBlueprintSave'|
  'getPendingSaveState'|'discardPendingEdits'|'inspectSaveConflict'|'setConflictChoice'|'setAllConflictChoices'|
  'resolveSaveConflict'|'discardConflictAndReload'|'openConflictModal'|'closeConflictModal'|'renderAudio'|'exportBundle'|'refreshBootstrap'> &
  Pick<InteractionPorts,'seek'|'setUiLang'|'selectTab'|'selectSection'|'updateMixTrack'|'freeGpuVram'|'setGpuIdlePolicy'> & {
    version:string; i18n:typeof I18N; redo:()=>Promise<WireRecord|null>; getState:()=>StudioState;
    subscribe:(listener:Listener)=>()=>boolean;
    play:StatePorts['startPlayback']; stop:StatePorts['stopPlayback'];
    previewChord:WebSynth['previewChord']; previewNote:WebSynth['previewNote']; previewDrum:WebSynth['previewDrum'];
    getInstrumentCatalog:()=>InstrumentCatalog;
  };
