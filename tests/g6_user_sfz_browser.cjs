"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const fixture = JSON.parse(fs.readFileSync(0, "utf8"));
assert.match(fixture.script_url, /^\/web_synth\.js\?v=[A-Za-z0-9.]+$/);
const pending = [], userVoices = [], oscillatorVoices = [], decoded = [];
const local = {hostname: "127.0.0.1", protocol: "http:"};
let tick, manifestRequests = 0;
const window = {
  location: local, AbortController, setTimeout, clearTimeout,
  setInterval(callback) { tick = callback; return 1; },
  clearInterval() { tick = null; },
  fetch(resource, opts) {
    const url = new URL(resource, "http://127.0.0.1:8765");
    if (url.pathname === "/api/samples/manifest") {
      manifestRequests++;
      return Promise.resolve(Response.json({samples: [], aliases: {}, drums: {}}));
    }
    assert.equal(url.origin, "http://127.0.0.1:8765");
    assert.equal(url.pathname, "/api/samples/user-region");
    assert.equal(opts.credentials, "same-origin");
    assert.equal(opts.mode, "same-origin");
    assert.equal(opts.redirect, "error");
    assert.equal(opts.cache, "no-store");
    assert.equal(opts.headers["X-MuseWish-User-Sample"], "1");
    assert.equal(url.searchParams.get("instrument"), "local_fixture");
    const key = Number(url.searchParams.get("key"));
    const velocity = Number(url.searchParams.get("velocity"));
    const rr = Number(url.searchParams.get("rr"));
    return new Promise(resolve => pending.push({resolve, key, velocity, rr, signal: opts.signal}));
  }
};
// This is the exact script body returned by the real mounted index's script URL.
vm.runInNewContext(Buffer.from(fixture.served_js, "base64").toString("utf8"), {window}, {
  filename: fixture.script_url,
});
const p = () => ({value: 0, setValueAtTime() {}, setTargetAtTime() {},
  linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {}, cancelScheduledValues() {}});
const node = () => ({gain: p(), frequency: p(), detune: p(), connect() {}, disconnect() {}, stop() {}});
const ctx = {
  state: "running", currentTime: 0, sampleRate: 8000,
  createGain: node, createBiquadFilter: node,
  createOscillator() { return {...node(), start(at) { oscillatorVoices.push(at); }}; },
  createBufferSource() {
    return {...node(), playbackRate: p(), start(at) {
      userVoices.push({at, rate: this.playbackRate.value, loop: !!this.loop,
                       loopStart: this.loopStart, loopEnd: this.loopEnd});
    }};
  },
  async decodeAudioData(data) {
    const bytes = new DataView(data);
    const pcm = Float32Array.from({length: (data.byteLength - 44) / 2},
      (_, i) => bytes.getInt16(44 + i * 2, true) / 32768);
    decoded.push(pcm[0]);
    return {length: pcm.length, numberOfChannels: 1, sampleRate: 8000, getChannelData: () => pcm};
  },
};
const bp = {
  bpm: 120, time_sig: "6/8", ambience_texture: "none",
  tracks_mix: [{name: "arp", instrument: "local_fixture"}],
  sections: [{id: "test", bars: 1, arp_notes: [0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2].map(beat =>
    ({beat, pitch: 60, velocity: beat === 1.5 ? 90 : 88, duration: .25}))}],
};
const synth = new window.MuseWebSynth();
synth.ctx = ctx;
synth.buses.arp = {input: node(), faderGain: node(), eqLow: node(), eqMid: node(),
  eqHigh: node(), reverbSend: node()};
const settle = async () => {
  for (let i = 0; i < 4; i++) await new Promise(resolve => setImmediate(resolve));
};
function fulfill(job, response = null) {
  const sample = fixture.samples[job.rr % 2];
  job.resolve(response || new Response(Buffer.from(sample.wav, "base64"), {headers: sample.headers}));
}
function frame(at) {
  ctx.currentTime = at;
  assert.equal(typeof tick, "function");
  tick();
}
function selector(job) {
  return [job.key, job.velocity, job.rr];
}

(async () => {
  synth.setBlueprint(bp);
  assert.equal(manifestRequests, 0);
  assert.equal(pending.length, 0);
  synth.play(bp);
  await settle();
  assert.equal(manifestRequests, 1);       // Legacy built-in warm-up only on play.
  assert.equal(pending.length, 0);        // No private read before a scheduled audible note.
  frame(0);
  assert.equal(oscillatorVoices.length, 2); // Synchronous fallback before private fetch enters its microtask.
  assert.equal(userVoices.length, 0);
  assert.equal(pending.length, 0);
  await settle();
  assert.equal(pending.length, 1);
  assert.deepEqual(selector(pending[0]), [60, 88, 0]);
  frame(.08);                             // A second note uses fallback without opening a duplicate request.
  await settle();
  assert.equal(pending.length, 1);
  assert.equal(oscillatorVoices.length, 4);
  fulfill(pending[0]);
  await settle();
  assert.equal(userVoices.length, 0);      // No late restart of either scheduled note.
  frame(.23);                             // rr 2 reuses exact slot zero, with pitch transposition.
  assert.equal(userVoices.length, 1);
  assert.equal(userVoices[0].rate, 2 ** (1 / 12));
  assert.equal(userVoices[0].loop, false);
  assert.equal(decoded[0], 777 / 32768);
  frame(.36);                             // rr 3 requests only the unfilled second slot.
  await settle();
  assert.equal(pending.length, 2);
  assert.deepEqual(selector(pending[1]), [60, 88, 3]);
  fulfill(pending[1]);
  await settle();
  assert.equal(decoded.length, 2);
  assert.equal(userVoices.length, 1);
  frame(.48);
  frame(.61);                             // rr 5 plays the second verified slot and safe loop.
  assert.equal(userVoices.length, 3);
  assert.equal(userVoices[2].rate, 1);
  assert.equal(userVoices[2].loop, true);
  assert.equal(userVoices[2].loopStart, 36 / 8000);
  assert.equal(userVoices[2].loopEnd, 96 / 8000);

  frame(.73);                             // Velocity 90 is a distinct selector despite matching the same bank.
  await settle();
  assert.equal(pending.length, 3);
  assert.deepEqual(selector(pending[2]), [60, 90, 6]);
  synth.play(bp, {startBeat: 2});          // Actual transport re-entry used for a seek.
  assert.equal(pending[2].signal.aborted, true);
  frame(.73);
  await settle();
  assert.equal(pending.length, 4);
  assert.deepEqual(selector(pending[3]), [60, 88, 0]);
  assert.equal(userVoices.length, 3);      // Neither seek nor first sought note consumed the old cache.
  synth.stop();
  assert.equal(pending[3].signal.aborted, true);
  fulfill(pending[2]);
  fulfill(pending[3]);                     // A late result deliberately ignores the signal in this test.
  await settle();
  assert.equal(decoded.length, 2);
  assert.equal(userVoices.length, 3);

  const muted = {...bp, tracks_mix: [{...bp.tracks_mix[0], mute: true}]};
  synth.play(muted);
  frame(.73);
  await settle();
  assert.equal(pending.length, 4);
  synth.stop();

  local.protocol = "tauri:";
  local.hostname = "localhost";
  synth.play(bp);
  frame(.73);
  await settle();
  assert.equal(pending.length, 4);        // Unsupported desktop origin still renders its local fallback.
  synth.stop();
  local.protocol = "https:";
  local.hostname = "example.invalid";
  synth.play(bp);
  frame(.73);
  await settle();
  assert.equal(pending.length, 4);
  synth.stop();

  local.protocol = "http:";
  local.hostname = "127.0.0.1";
  synth.play(bp);
  frame(.73);
  await settle();
  assert.equal(pending.length, 5);
  const packet = fixture.samples[0];
  const audio = Buffer.from(packet.wav, "base64");
  fulfill(pending[4], new Response(audio.subarray(0, audio.length - 2), {headers: packet.headers}));
  await settle();
  assert.equal(decoded.length, 2);        // Incomplete response never reaches Web Audio.
  assert.equal(userVoices.length, 3);
  synth.stop();

  synth.play(bp);
  for (let key = 60; key < 100; key++) {
    assert.equal(synth.sampleNote(synth.buses.arp, "local_fixture", key, 88, 1.5, .2), false);
  }
  await settle();
  assert.equal(pending.length, 7);        // At most two in flight under a burst of real note selections.
  synth.stop();
  assert.equal(pending[5].signal.aborted, true);
  assert.equal(pending[6].signal.aborted, true);
  fulfill(pending[5], new Response(null, {status: 404}));
  fulfill(pending[6], new Response(null, {status: 404}));
  await settle();
  assert.equal(pending.length, 7);        // The bounded old queue is discarded on stopping, not drained later.

  // G9: ordinary misses and non-audio replies must relinquish their unread bodies.
  const first = pending.length, discarded = [];
  let finish;
  const slowClose = new Promise(resolve => { finish = resolve; });
  const request = key => assert.equal(synth.sampleNote(synth.buses.arp, "local_fixture", key, 88, 1.5, .2), false);
  synth.play(bp);
  for (let batch = 0; batch < 6; batch++) {
    const key = 48 + batch * 9;
    for (let n = 0; n < 9; n++) request(key + n);
    await settle();
    for (let n = 0; n < 8; n += 2) {
      const offset = batch * 8 + n;
      assert.equal(pending.length, first + offset + 2); // Two slots, even during slow cleanup.
      for (const id of [offset, offset + 1]) {
        const job = pending[first + id];
        assert.equal(job.key, key + id % 8);
        const body = new ReadableStream({
          start(controller) { controller.enqueue(new TextEncoder().encode("No local sample")); },
          cancel() {
            discarded.push(id);
            if (id === 0) return slowClose;
          },
        });
        fulfill(job, new Response(body, {status: id % 2 ? 200 : 404,
          headers: {"X-MuseWish-Period": "1", "Content-Type": "text/plain"}}));
      }
      await settle();
      assert.equal(discarded.length, offset + 2);
    }
    assert.equal(pending.length, first + (batch + 1) * 8); // Never queue the ninth selection.
  }
  finish();
  request(108);
  await settle();
  assert.equal(pending.length, first + 48); // Cleanup does not refund attempts within a play.
  assert.equal(new Set(discarded).size, 48);
  assert.equal(decoded.length, 2);
  assert.equal(userVoices.length, 3);
  synth.stop();
  console.log("G9 SFZ: 48 unread replies cancelled, 2 slots, queue 8, 48 attempts, no late audio");
})().catch(error => { console.error(error); process.exitCode = 1; });
