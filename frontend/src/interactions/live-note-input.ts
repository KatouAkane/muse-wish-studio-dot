import type { StudioRuntime } from '../runtime.js';
import { PianoTake, capturePin, captureStillCurrent, keyboardPitch, midiNote, type CapturedNote, type CapturePin } from './note-capture.js';

/** Per-page, per-canvas input. No captured data leaves the page until a trusted Keep click. */
export function installLiveNoteInput(scope: StudioRuntime, canvas: HTMLCanvasElement): void {
  const {global,state,byId}=scope, doc=global.document;
  const keys=byId('note-input-keys'), connect=byId('note-input-midi'), device=byId('note-input-port');
  const start=byId('note-input-start'), stop=byId('note-input-stop'), keep=byId('note-input-keep');
  const discard=byId('note-input-discard'), status=byId('note-input-status');
  if (!keys || !connect || !device || !start || !stop || !keep || !discard || !status) return;
  let keyboard=false, access:MIDIAccess|null=null, port:MIDIInput|null=null, granting=false, grantEpoch=0, selectionEpoch=0;
  const heldKeys=new Set<string>(), heldMidi=new Set<string>();
  let recording:{pin:CapturePin;take:PianoTake}|null=null;
  let draft:{pin:CapturePin;notes:CapturedNote[]}|null=null;
  let saving=false, blocked=false;
  const clock=()=>global.performance.now();
  const eventClock=(ev:Event)=>Math.max(0,Math.min(clock(),ev.timeStamp));

  function describe(message?:string):void {
    if (message!==undefined) status.textContent=message;
    const current=Boolean(draft && !blocked && captureStillCurrent(scope,draft.pin,true));
    start.disabled=saving || Boolean(draft||recording) || (!keyboard&&!port) || !capturePin(scope);
    stop.disabled=!recording || saving;
    keep.disabled=!current || saving;
    discard.disabled=(!recording&&!draft) || saving;
    keys.setAttribute('aria-pressed',String(keyboard));
    connect.setAttribute('aria-pressed',String(Boolean(access)));
    connect.disabled=granting || typeof global.navigator.requestMIDIAccess!=='function';
    status.dataset.phase=saving?'saving':recording?'recording':draft?(current?'review':'stale'):'idle';
  }

  function stopTake(at:number,message?:string):void {
    if (!recording) return;
    const {pin,take}=recording;
    recording=null;
    const notes=take.finish(at);
    draft=notes.length?{pin,notes}:null;
    const current=draft && captureStillCurrent(scope,pin,true);
    describe(draft ? (current ? (message ?? ('待保留 '+notes.length+' 音 · '+pin.sectionId+' / '+pin.track)) : '目标已变化，片段未写入。请放弃后重新录制。') : '没有录到音符。');
  }

  function refresh():void {
    if (recording && !captureStillCurrent(scope,recording.pin)) stopTake(clock());
    else describe(!saving && draft && !blocked && !captureStillCurrent(scope,draft.pin,true) ? '目标已变化，片段未写入。' : undefined);
  }

  function noteOn(id:string,pitch:number,velocity:number,at:number):void {
    if (doc.hidden || state.activeTab!=='pianoroll') return;
    if (recording && !captureStillCurrent(scope,recording.pin)) stopTake(at);
    recording?.take.on(id,pitch,velocity,at);
    // One-shot local preview uses the existing synth. Note-off controls recorded duration, not preview audio.
    try { scope.synth.previewNote(pitch,scope.rollTrackName()); } catch { /* WebAudio may be unavailable. */ }
  }
  function noteOff(id:string,at:number):void {
    if (recording && !captureStillCurrent(scope,recording.pin)) stopTake(at);
    else recording?.take.off(id,at);
  }
  function clearKeys(at:number):void {heldKeys.clear(); recording?.take.release('k:',at);}
  function clearMidi(at:number,prefix='m:'):void {
    for (const id of heldMidi) if (id.startsWith(prefix)) heldMidi.delete(id);
    recording?.take.release(prefix,at);
  }

  keys.addEventListener('click',ev=>{
    if (!ev.isTrusted) return;
    keyboard=!keyboard;
    if (keyboard) canvas.focus({preventScroll:true});
    else {clearKeys(clock()); if (!port) stopTake(clock());}
    describe(keyboard?'键盘已启用。保持卷帘有焦点才能演奏。':undefined);
  });
  canvas.addEventListener('keydown',ev=>{
    if (!keyboard || doc.activeElement!==canvas || ev.repeat || ev.isComposing || ev.ctrlKey || ev.altKey || ev.metaKey || ev.shiftKey || doc.hidden) return;
    const pitch=keyboardPitch(ev.code), id='k:'+ev.code;
    if (pitch===null || heldKeys.has(id)) return;
    ev.preventDefault();
    heldKeys.add(id);
    noteOn(id,pitch,94,eventClock(ev));
  });
  canvas.addEventListener('keyup',ev=>{
    const id='k:'+ev.code;
    if (!heldKeys.delete(id)) return;
    ev.preventDefault();
    noteOff(id,eventClock(ev));
  });
  canvas.addEventListener('blur',()=>clearKeys(clock()));

  function midiMessage(ev:MIDIMessageEvent):void {
    if (ev.currentTarget!==port || doc.hidden || state.activeTab!=='pianoroll') return;
    const msg=midiNote(ev.data);
    if (!msg) return;
    const prefix='m:'+msg.channel+':', at=eventClock(ev);
    if (msg.type==='clear') {clearMidi(at,prefix);return;}
    const id=prefix+msg.pitch;
    if (msg.type==='off') {heldMidi.delete(id);noteOff(id,at);return;}
    if (heldMidi.has(id) || heldMidi.size>=24) return;
    heldMidi.add(id);
    noteOn(id,msg.pitch,msg.velocity,at);
  }
  function detachMidi():void {
    const old=port;
    port=null;selectionEpoch++;
    if (!old) return;
    old.removeEventListener('midimessage',midiMessage);
    void old.close().catch(()=>{});
    clearMidi(clock());
  }
  function updateDevices():void {
    const selected=port?.id || '';
    if (port?.state==='disconnected') {detachMidi();if (!keyboard) stopTake(clock());}
    const choices=Array.from(access?.inputs.values() || []).filter(input=>input.state==='connected').slice(0,32);
    const placeholder=doc.createElement('option');
    placeholder.value=''; placeholder.textContent='选择 MIDI 输入';
    device.replaceChildren(placeholder);
    for (const [i,input] of choices.entries()) {
      const option=doc.createElement('option');
      option.value=input.id; option.textContent=(input.name || ('MIDI '+(i+1))).slice(0,80);
      device.appendChild(option);
    }
    device.hidden=!access;
    device.disabled=!access || !choices.length;
    device.value=port && choices.some(input=>input.id===selected) ? selected : '';
    describe();
  }
  function closeAccess():void {
    grantEpoch++;
    granting=false;
    detachMidi();
    access?.removeEventListener('statechange',updateDevices);
    access=null;
    updateDevices();
  }
  connect.addEventListener('click',async ev=>{
    if (!ev.isTrusted || granting || typeof global.navigator.requestMIDIAccess!=='function') return;
    if (access) {closeAccess();if (!keyboard) stopTake(clock());describe('MIDI 输入已断开。');return;}
    granting=true;
    const epoch=++grantEpoch;
    describe('请求浏览器 MIDI 权限…');
    try {
      const allowed=await global.navigator.requestMIDIAccess({sysex:false});
      if (epoch!==grantEpoch) return;
      access=allowed;
      access.addEventListener('statechange',updateDevices);
      updateDevices();
      describe('请选择一个 MIDI 设备。不读取输出或系统专用消息。');
    } catch { if (epoch===grantEpoch) describe('浏览器未授予 MIDI 权限。键盘仍可用。'); }
    finally {if (epoch===grantEpoch) {granting=false;describe();}}
  });
  device.addEventListener('change',async ev=>{
    if (!ev.isTrusted || !access) return;
    const requested=access.inputs.get(device.value);
    if (requested===port) return;
    detachMidi();
    if (!requested || requested.state!=='connected') {if (!keyboard) stopTake(clock());updateDevices();return;}
    const epoch=selectionEpoch;
    port=requested;
    try {
      await requested.open();
      if (epoch!==selectionEpoch || port!==requested || requested.state!=='connected') return;
      requested.addEventListener('midimessage',midiMessage);
      describe('MIDI 输入已连线。录音前请点开始。');
    } catch {
      if (epoch===selectionEpoch && port===requested) {detachMidi();if (!keyboard) stopTake(clock());updateDevices();describe('无法打开此 MIDI 设备。');}
    }
  });

  start.addEventListener('click',ev=>{
    if (!ev.isTrusted || saving || draft || recording || (!keyboard&&!port)) return;
    const pin=capturePin(scope);
    if (!pin) return;
    const t=state.transport;
    const cursor=t.playing && t.playingSectionId===pin.sectionId && Number.isFinite(t.sectionBeat) ? t.sectionBeat : 0;
    const origin=Math.min((pin.steps-1)/4,Math.max(0,cursor));
    heldKeys.clear(); heldMidi.clear();
    recording={pin,take:new PianoTake(pin.bpm,pin.steps,origin,clock())};
    if (keyboard) canvas.focus({preventScroll:true});
    describe('正在录制 · '+pin.sectionId+' / '+pin.track+'；停止后可保留或放弃。');
  });
  stop.addEventListener('click',ev=>{if(ev.isTrusted) stopTake(clock());});
  discard.addEventListener('click',ev=>{
    if (!ev.isTrusted || saving) return;
    recording=null;draft=null;blocked=false;heldKeys.clear();heldMidi.clear();
    describe('已放弃本地片段。');
  });
  keep.addEventListener('click',async ev=>{
    if (!ev.isTrusted || !draft || saving || blocked) return;
    const {pin,notes}=draft;
    if (!captureStillCurrent(scope,pin,true)) {refresh();return;}
    saving=true;describe('保存到原选定乐段和音轨…');
    let outcome:Awaited<ReturnType<StudioRuntime['commitCapturedNotes']>>='unchecked';
    try {outcome=await scope.commitCapturedNotes(pin,notes);} catch { /* Do not retry an uncertain response. */ }
    saving=false;
    if (outcome==='saved' || outcome==='sandbox' || outcome==='saved-other-view') draft=null;
    else blocked=true;
    describe(({saved:'已保留到原乐段。',sandbox:'已保留在本页沙盒，未创建工程。',stale:'目标或音符已变化，未写入。',
      conflict:'服务器版本冲突，未覆盖原工程。',unchecked:'未能确认保存；请刷新原工程核对，不会自动重试。',
      'saved-other-view':'原乐段已保存；未替换当前视图。'})[outcome]);
  });
  doc.addEventListener('visibilitychange',()=>{
    if (doc.hidden) {clearKeys(clock());clearMidi(clock());stopTake(clock(),'录入已暂停。片段仅保存在此页。');}
    else refresh();
  });
  global.addEventListener('pagehide',()=>{
    keyboard=false;recording=null;draft=null;blocked=false;heldKeys.clear();heldMidi.clear();closeAccess();
  });
  scope.listeners.add(refresh);
  describe(typeof global.navigator.requestMIDIAccess==='function' ? '键盘和 MIDI 默认关闭。' : '此浏览器没有 Web MIDI；可用屏幕卷帘或电脑键盘。');
}
