/**
 * MuseWish Studio — Millisecond-Latency WebAudio Synthesizer, 5-Bus Mixer & PCM Hum Recorder
 * 100% Original MIT Clean-Room · Zero External Dependencies
 */
(function (global) {
  "use strict";

  const TRACK_NAMES = ["vocal", "chords", "bass", "drums", "arp"];
  const DRUM_LANES = ["kick", "snare", "chh", "ohh", "clap", "tom", "rim", "crash"];
  const _WAVE_SHAPER_CACHE = {};

  function getSaturationCurve(drive = 2.4, asym = 0.18) {
    const key = `${drive.toFixed(2)}_${asym.toFixed(2)}`;
    if (_WAVE_SHAPER_CACHE[key]) return _WAVE_SHAPER_CACHE[key];
    const n = 512;
    const curve = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      const x = (i * 2) / (n - 1) - 1;
      curve[i] = Math.tanh(drive * x + asym * x * Math.abs(x));
    }
    _WAVE_SHAPER_CACHE[key] = curve;
    return curve;
  }

  function midiToFreq(midi) {
    return 440 * Math.pow(2, (Number(midi) - 69) / 12);
  }

  function dbToGain(db) {
    return Math.pow(10, Number(db || 0) / 20);
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function createNoiseBuffer(ctx, durationSec) {
    const len = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i += 1) {
      data[i] = Math.random() * 2 - 1;
    }
    return buf;
  }

  function createReverbImpulse(ctx, seconds, decay) {
    const rate = ctx.sampleRate;
    const length = Math.floor(rate * seconds);
    const impulse = ctx.createBuffer(2, length, rate);
    for (let ch = 0; ch < 2; ch += 1) {
      const channel = impulse.getChannelData(ch);
      for (let i = 0; i < length; i += 1) {
        const t = i / length;
        const env = Math.pow(1 - t, decay);
        const early = i < rate * 0.03 ? 0.45 : 1.0;
        channel[i] = (Math.random() * 2 - 1) * env * early;
      }
    }
    return impulse;
  }

  const LOCAL_USER_SAMPLES = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
  const USER_DRUM_KEYS = new Map([["kick", 36], ["snare", 38], ["clap", 39], ["chh", 42],
    ["ohh", 46], ["tom", 45], ["rim", 37], ["crash", 49]]);
  const MAX_USER_WAV = 44 + 96000 * 8 * 2;
  const MAX_USER_DECODED_BYTES = 16 * 1024 * 1024;

  function headerNumber(headers, name, min, max) {
    const text = headers.get(name);
    if (text === null || !/^(0|[1-9][0-9]{0,7})$/.test(text)) return NaN;
    const number = Number(text);
    return number >= min && number <= max ? number : NaN;
  }

  async function readUserWav(response, size) {
    const reader = response.body?.getReader?.();
    if (!reader) throw new Error("Bounded local audio streaming is unavailable");
    const out = new Uint8Array(size);
    let offset = 0;
    try {
      for (;;) {
        const part = await reader.read();
        if (part.done) break;
        if (!part.value?.byteLength || offset + part.value.byteLength > size) {
          throw new Error("Unexpected local audio byte count");
        }
        out.set(part.value, offset);
        offset += part.value.byteLength;
      }
      if (offset !== size) throw new Error("Incomplete local audio");
      return out.buffer;
    } finally {
      try { await reader.cancel(); } catch {}
      reader.releaseLock();
    }
  }

  function isUserPcm16(raw, rate, frames) {
    const v = new DataView(raw);
    return raw.byteLength === 44 + frames * 2 && v.getUint32(0) === 0x52494646 &&
      v.getUint32(4, true) === raw.byteLength - 8 && v.getUint32(8) === 0x57415645 &&
      v.getUint32(12) === 0x666d7420 && v.getUint32(16, true) === 16 &&
      v.getUint16(20, true) === 1 && v.getUint16(22, true) === 1 &&
      v.getUint32(24, true) === rate && v.getUint32(28, true) === rate * 2 &&
      v.getUint16(32, true) === 2 && v.getUint16(34, true) === 16 &&
      v.getUint32(36) === 0x64617461 && v.getUint32(40, true) === frames * 2;
  }

  class UserRegionWarmCache {
    constructor() {
      this.active = new Set();
      this.reset();
    }

    reset(ctx = null) {
      for (const token of this.active) token.abort();
      this.state = {ctx, counters: new WeakMap(), queries: new Map(), audio: new Map(), queue: [],
        unavailable: new Set(), spent: 0, bytes: 0};
    }

    lookup(bus, instrument, key, velocity) {
      const state = this.state;
      if (!state.ctx || state.unavailable.has(instrument) || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$/.test(instrument) ||
          !Number.isInteger(key) || key < 0 || key > 127 ||
          !Number.isInteger(velocity) || velocity < 1 || velocity > 127) return null;
      const counterKey = instrument + ":" + key;
      const address = counterKey + ":" + velocity;
      let query = state.queries.get(address);
      if (!query) {
        if (state.queries.size >= 96) return null;
        query = {period: 0, pending: new Set(), missing: new Set()};
        state.queries.set(address, query);
      }
      let counters = state.counters.get(bus);
      if (!counters) {
        counters = new Map();
        state.counters.set(bus, counters);
      }
      const rr = counters.get(counterKey) || 0;
      if (rr > 65535) return null;
      counters.set(counterKey, rr + 1);
      const phase = query.period ? rr % query.period : -1;
      const cacheKey = address + ":" + phase;
      const row = state.audio.get(cacheKey);
      if (row) {
        state.audio.delete(cacheKey);
        state.audio.set(cacheKey, row);
        return row;
      }
      if (!query.pending.has(phase) && !query.missing.has(phase) &&
          state.spent < 48 && state.queue.length < 8) {
        query.pending.add(phase);
        state.queue.push({instrument, key, velocity, rr, phase, address, query});
        void Promise.resolve().then(() => this.pump(state));
      }
      return null;
    }

    pump(state) {
      if (state !== this.state) return;
      while (this.active.size < 2 && state.queue.length && state.spent < 48) {
        const job = state.queue.shift();
        if (state.unavailable.has(job.instrument)) {
          job.query.pending.delete(job.phase);
          continue;
        }
        state.spent++;
        const cancel = new global.AbortController();
        this.active.add(cancel);
        void this.load(state, job, cancel);
      }
    }

    async load(state, job, cancel) {
      const timer = global.setTimeout(() => cancel.abort(), 3000);
      const {instrument, key, velocity, rr, phase, address, query} = job;
      let response;
      try {
        const url = "/api/samples/user-region?instrument=" + encodeURIComponent(instrument) +
          "&key=" + key + "&velocity=" + velocity + "&rr=" + rr;
        response = await global.fetch(url, {
          cache: "no-store", mode: "same-origin", credentials: "same-origin", redirect: "error",
          headers: {"X-MuseWish-User-Sample": "1"}, signal: cancel.signal,
        });
        const period = headerNumber(response.headers, "X-MuseWish-Period", 0, 64);
        if (!Number.isInteger(period) || state !== this.state || cancel.signal.aborted) return;
        if (!period) {
          if (response.status === 404) state.unavailable.add(instrument);
          return;
        }
        // A changed manifest must not mix round-robin partitions within one play.
        if (query.period && query.period !== period) {
          for (const [id, entry] of state.audio) {
            if (!id.startsWith(address + ":")) continue;
            state.bytes -= entry.bytes;
            state.audio.delete(id);
          }
          query.missing.clear();
        }
        query.period = period;
        const slot = rr % period;
        if (response.status === 404) {
          query.missing.add(slot);
          return;
        }
        if (!response.ok || response.headers.get("content-type")?.split(";")[0] !== "audio/wav") return;
        const size = headerNumber(response.headers, "content-length", 60, MAX_USER_WAV);
        const rate = headerNumber(response.headers, "X-MuseWish-Rate", 8000, 96000);
        const frames = headerNumber(response.headers, "X-MuseWish-Frames", 8, 96000 * 8);
        const center = headerNumber(response.headers, "X-MuseWish-Center", 0, 127);
        const start = headerNumber(response.headers, "X-MuseWish-Loop-Start", 0, frames);
        const end = headerNumber(response.headers, "X-MuseWish-Loop-End", 0, frames);
        if (![size, rate, frames, center, start, end].every(Number.isInteger) ||
            frames > rate * 8 || size !== 44 + frames * 2 || (end ? start + 8 >= end : start !== 0)) return;
        const wav = await readUserWav(response, size);
        if (state !== this.state || cancel.signal.aborted || !isUserPcm16(wav, rate, frames)) return;
        const audio = await state.ctx.decodeAudioData(wav);
        if (state !== this.state || cancel.signal.aborted || query.period !== period ||
            audio.numberOfChannels !== 1 || audio.sampleRate !== state.ctx.sampleRate ||
            !Number.isInteger(audio.length) || audio.length < 1 || audio.length > audio.sampleRate * 8 ||
            Math.abs(audio.length - frames * audio.sampleRate / rate) > 1) return;

        let loopStart = 0, loopEnd = 0;
        if (end) {
          const scale = audio.sampleRate / rate;
          const from = Math.round(start * scale), to = Math.round(end * scale);
          if (from < 0 || to > audio.length || to - from < 4) return;
          const fade = Math.min(Math.round(320 * scale), Math.floor((to - from) / 4));
          const pcm = audio.getChannelData(0);
          for (let i = 0; i < fade; i++) pcm[to - fade + i] += (pcm[from + i] - pcm[to - fade + i]) * i / fade;
          loopStart = (from + fade) / audio.sampleRate;
          loopEnd = to / audio.sampleRate;
        }
        const bytes = audio.length * 4;
        const id = address + ":" + slot;
        state.bytes -= state.audio.get(id)?.bytes || 0;
        state.audio.delete(id);
        state.audio.set(id, {audio, center, loopStart, loopEnd, bytes});
        state.bytes += bytes;
        while (state.bytes > MAX_USER_DECODED_BYTES || state.audio.size > 24) {
          const old = state.audio.keys().next().value;
          state.bytes -= state.audio.get(old).bytes;
          state.audio.delete(old);
        }
      } catch {
        // No late-start or error overlay. The synchronous renderer already fell back.
      } finally {
        global.clearTimeout(timer);
        // readUserWav owns its reader. Discard only unread replies, without holding a queue slot.
        try {
          if (response?.body && !response.bodyUsed && !response.body.locked) {
            void response.body.cancel().catch(() => {});
          }
        } catch {}
        this.active.delete(cancel);
        query.pending.delete(phase);
        this.pump(this.state);
      }
    }
  }

  class MuseWebSynth {
    constructor() {
      this.ctx = null;
      this.masterBus = null;
      this.masterLimiter = null;
      this.analyser = null;
      this.reverbConvolver = null;
      this.reverbReturn = null;
      this.noiseBuffer = null;
      this.buses = {};
      this.trackSpecs = {};
      this.trackMeters = { vocal: 0, chords: 0, bass: 0, drums: 0, arp: 0 };

      // Attached <audio> element routing for FFT visualization of server-rendered WAVs
      this._mediaElement = null;
      this._mediaSource = null;

      // Sequencer state
      this.blueprint = null;
      this.isPlaying = false;
      this.loop = true;
      this.sectionOnlyId = null;
      this.lookaheadMs = 25;
      this.scheduleAheadSec = 0.12;
      this._timerId = null;
      this._nextStepTime = 0;
      this._currentStep16 = 0;
      this._totalSteps16 = 64;
      this._timeline = [];
      this._playheadBeat = 0;
      this._onTick = null;
      this._onEnded = null;
      this._rafId = null;
      this._startTimeAnchor = 0;
      this._lastScheduledBeat = 0;

      // Subtle procedural ambience bed while playing
      this._ambienceNode = null;
      this._ambienceGain = null;
      this._userSamples = new UserRegionWarmCache();
    }

    ensureContext() {
      if (!this.ctx) {
        const AudioCtx = global.AudioContext || global.webkitAudioContext;
        if (!AudioCtx) {
          throw new Error("WebAudio API is not available in this browser.");
        }
        this.ctx = new AudioCtx();
        this.noiseBuffer = createNoiseBuffer(this.ctx, 1.5);

        this.masterBus = this.ctx.createGain();
        this.masterBus.gain.value = 0.86;

        this.masterLimiter = this.ctx.createDynamicsCompressor();
        this.masterLimiter.threshold.value = -5;
        this.masterLimiter.knee.value = 12.0;
        this.masterLimiter.ratio.value = 12.0;
        this.masterLimiter.attack.value = 0.003;
        this.masterLimiter.release.value = 0.12;

        this.analyser = this.ctx.createAnalyser();
        this.analyser.fftSize = 256;
        this.analyser.smoothingTimeConstant = 0.78;

        this.reverbConvolver = this.ctx.createConvolver();
        this.reverbConvolver.buffer = createReverbImpulse(this.ctx, 1.65, 2.7);
        this.reverbReturn = this.ctx.createGain();
        this.reverbReturn.gain.value = 0.34;

        this.reverbConvolver.connect(this.reverbReturn);
        this.reverbReturn.connect(this.masterBus);

        const filter=this.ctx.createBiquadFilter(),gain=this.ctx.createGain();
        const pan=this.ctx.createStereoPanner?.()||this.ctx.createGain();
        const send=this.ctx.createGain(),room=this.ctx.createConvolver();
        filter.frequency.value=18000;filter.Q.value=.707;
        send.gain.value=0;
        room.buffer=this.reverbConvolver.buffer;
        this.masterBus.connect(filter);
        filter.connect(gain);filter.connect(send);send.connect(room);room.connect(gain);
        gain.connect(pan);pan.connect(this.masterLimiter);
        this.masterStrip={autoGain:gain,autoFilter:filter,panner:pan,reverbSend:send};
        this.masterLimiter.connect(this.analyser);
        this.analyser.connect(this.ctx.destination);
        this._meterSamples = new Float32Array(1024);
        const splitter = this.ctx.createChannelSplitter(2);
        this.analyser.connect(splitter);
        this.peakMeters = [0, 1].map(channel => {
          const meter = this.ctx.createAnalyser();
          meter.fftSize = this._meterSamples.length;
          splitter.connect(meter, channel);
          return meter;
        });

        for (const name of TRACK_NAMES) {
          this.buses[name] = this._createChannelStrip(name);
        }
        this.applyTracksMix(Object.values(this.trackSpecs));
      }

      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    _createChannelStrip(name) {
      const ctx = this.ctx;
      const input = ctx.createGain();
      const eqLow = ctx.createBiquadFilter();
      eqLow.type = "lowshelf";
      eqLow.frequency.value = 160;

      const eqMid = ctx.createBiquadFilter();
      eqMid.type = "peaking";
      eqMid.frequency.value = 1100;
      eqMid.Q.value = 1.1;

      const eqHigh = ctx.createBiquadFilter();
      eqHigh.type = "highshelf";
      eqHigh.frequency.value = 5200;

      const duckGain = ctx.createGain();
      duckGain.gain.value = 1.0;

      const faderGain = ctx.createGain();
      faderGain.gain.value = 0.85;

      const panner =
        typeof ctx.createStereoPanner === "function" ? ctx.createStereoPanner() : ctx.createGain();
      const reverbSend = ctx.createGain();
      reverbSend.gain.value = 0.2;

      input.connect(eqLow);
      eqLow.connect(eqMid);
      eqMid.connect(eqHigh);
      eqHigh.connect(duckGain);
      const autoGain=ctx.createGain(),autoFilter=ctx.createBiquadFilter();
      autoFilter.frequency.value=18000;autoFilter.Q.value=.707;
      duckGain.connect(autoFilter);autoFilter.connect(autoGain);autoGain.connect(faderGain);
      const meter = ctx.createAnalyser();
      meter.fftSize = 1024;
      faderGain.connect(meter);
      faderGain.connect(panner);
      panner.connect(this.masterBus);
      faderGain.connect(reverbSend);
      reverbSend.connect(this.reverbConvolver);

      return {
        name,
        input,
        eqLow,
        eqMid,
        eqHigh,
        duckGain,
        faderGain, meter, autoGain, autoFilter,
        panner,
        reverbSend,
        instrument: "default",
        sidechainDuck: 0.0,
        effectivelyMuted: false,
      };
    }

    async warmSamples(tracks) {
      if (typeof global.fetch !== "function" || !this.ctx?.decodeAudioData) return;
      try {
        this.bank ??= await (await global.fetch("/api/samples/manifest")).json();
        this.recordings ??= new Map();
        const wanted=new Set(tracks.map(t=>this.bank.aliases[t.instrument]));
        await Promise.all(this.bank.samples.filter(r=>wanted.has(r.pack)).map(async r=>{
          if(this.recordings.has(r.sample))return;
          this.recordings.set(r.sample,null);
          try {
            const response=await global.fetch("/api/samples/"+r.pack+"/"+r.file);
            const audio=await this.ctx.decodeAudioData(await response.arrayBuffer());
            if(r.loop_mode==="loop_continuous"){
              const x=audio.getChannelData(0), scale=audio.sampleRate/r.sample_rate;
              const start=Math.round(r.loop_start*scale),end=Math.round((r.loop_end+1)*scale);
              const fade=Math.round(320*scale);
              for(let i=0;i<fade;i++) x[end-fade+i]+=(x[start+i]-x[end-fade+i])*i/fade;
            }
            this.recordings.set(r.sample,audio);
          } catch { this.recordings.delete(r.sample); }
        }));
      } catch { this.bank=null; }
    }

    _playUserRegion(bus, inst, key, velocity, start, duration, lane) {
      if (!this.isPlaying || bus.effectivelyMuted || this._userSamples.state.ctx !== this.ctx) return false;
      const row = this._userSamples.lookup(bus, inst, key, velocity);
      if (!row) return false;
      const src = this.ctx.createBufferSource(), env = this.ctx.createGain(), filter = this.ctx.createBiquadFilter();
      src.buffer = row.audio;
      src.playbackRate.value = 2 ** ((key - row.center) / 12);
      if (!lane && row.loopEnd > row.loopStart) {
        src.loop = true;
        src.loopStart = row.loopStart;
        src.loopEnd = row.loopEnd;
      }
      const strength = velocity / 127;
      filter.type = "lowpass";
      filter.frequency.value = Math.min(.46 * this.ctx.sampleRate, 2400 + 17000 * strength);
      env.gain.setValueAtTime(strength * (lane ? .74 : bus === this.buses.bass ? .46 : .21), start);
      if (lane === "ohh") bus.hat = env;
      if (!lane) env.gain.setTargetAtTime(.00001, start + duration, .018);
      src.connect(filter); filter.connect(env); env.connect(bus.input);
      src.start(start);
      if (!lane) src.stop(start + duration + .12);
      return true;
    }

    sampleNote(bus,inst,key,velocity,start,duration,lane) {
      if(lane==="chh" || lane==="ohh"){
        bus.hat?.gain?.cancelScheduledValues(start);
        bus.hat?.gain?.setTargetAtTime(.00001,start,.002);
        bus.hat=null;
      }
      const userKey = lane ? USER_DRUM_KEYS.get(lane) : key;
      if (this._playUserRegion(bus, inst, userKey, velocity, start, duration, lane)) return true;
      if(!this.bank) return false;
      const pack=this.bank.aliases[inst];
      if(!pack)return false;
      if(lane) key=this.bank.drums[lane];
      bus.rr ??= {};
      const seq=bus.rr[key]||0;
      const r=this.bank.samples.find(s=>s.pack===pack && s.lokey<=key && key<=s.hikey &&
        s.lovel<=velocity && velocity<=s.hivel && seq%s.seq_length+1===s.seq_position);
      const audio=this.recordings?.get(r?.sample);
      if(!audio)return false;
      bus.rr[key]=seq+1;
      const src=this.ctx.createBufferSource(),env=this.ctx.createGain(),filter=this.ctx.createBiquadFilter();
      src.buffer=audio;
      src.playbackRate.value=2**((key-r.pitch_keycenter)/12);
      if(r.loop_mode==="loop_continuous"){
        src.loop=true;
        src.loopStart=(r.loop_start+320)/r.sample_rate;
        src.loopEnd=(r.loop_end+1)/r.sample_rate;
      }
      const strength=velocity/127;
      filter.type="lowpass";
      filter.frequency.value=Math.min(.46*this.ctx.sampleRate,2400+17000*strength);
      const gain=strength*(lane?.length ? .74 : pack==="bass" ? .46 : .21);
      env.gain.setValueAtTime(gain,start);
      if(lane==="ohh")bus.hat=env;
      if(!lane)env.gain.setTargetAtTime(.00001,start+duration,.018);
      src.connect(filter);filter.connect(env);env.connect(bus.input);
      src.start(start);
      if(!lane)src.stop(start+duration+.12);
      return true;
    }

    attachMediaElement(audioEl, compare) {
      if (!audioEl) return;
      try {
        const ctx = this.ensureContext();
        if (this._mediaElement === audioEl && this._mediaSource) return;
        this._mediaElement = audioEl;
        this._mediaSource = ctx.createMediaElementSource(audioEl);
        this.mixB=ctx.createGain();
        this._mediaSource.connect(this.mixB);
        this.mixB.connect(this.analyser);
        if(compare){
          this.mixA=ctx.createGain();
          this.mixA.gain.value=0;
          ctx.createMediaElementSource(compare).connect(this.mixA);
          this.mixA.connect(this.analyser);
        }
      } catch (_err) {
        // Already attached or unsupported cross-origin audio
      }
    }

    applyTracksMix(tracksMix) {
      if (!Array.isArray(tracksMix) || !tracksMix.length) return;
      const anySolo = tracksMix.some((t) => Boolean(t.solo));
      const now = this.ctx ? this.ctx.currentTime : 0;

      for (const spec of tracksMix) {
        const name = spec.name;
        if (!name) continue;
        this.trackSpecs[name] = { ...spec };
        if (this.trackMeters[name] === undefined) {
          this.trackMeters[name] = 0;
        }
        if (this.ctx && !this.buses[name]) {
          this.buses[name] = this._createChannelStrip(name);
        }
        const bus = this.buses[name];
        if (!bus || !this.ctx) continue;

        const muted = Boolean(spec.mute) || (anySolo && !spec.solo);
        bus.effectivelyMuted = muted;
        bus.instrument = spec.instrument || "default";
        bus.role = spec.role || "";
        bus.sidechainDuck = clamp(Number(spec.sidechain_duck ?? 0), 0, 0.95);

        const targetGain = muted ? 0.0001 : clamp(dbToGain(spec.gain_db ?? 0), 0.0001, 2.2);
        bus.faderGain.gain.setTargetAtTime(targetGain, now, 0.015);
        bus.eqLow.gain.setTargetAtTime(clamp(Number(spec.eq_low_db ?? 0), -15, 15), now, 0.02);
        bus.eqMid.gain.setTargetAtTime(clamp(Number(spec.eq_mid_db ?? 0), -15, 15), now, 0.02);
        bus.eqHigh.gain.setTargetAtTime(clamp(Number(spec.eq_high_db ?? 0), -15, 15), now, 0.02);
        bus.reverbSend.gain.setTargetAtTime(
          muted ? 0 : clamp(Number(spec.reverb_send ?? 0.2), 0, 1.0) * 0.65,
          now,
          0.02
        );
        if (bus.panner && bus.panner.pan) {
          bus.panner.pan.setTargetAtTime(clamp(Number(spec.pan ?? 0), -1, 1), now, 0.02);
        }
      }
      if(this.isPlaying&&this.ctx)this.scheduleAutomation(this._playheadBeat,this.ctx.currentTime);
    }

    _pulseMeter(trackName, strength) {
      if (this.trackMeters[trackName] === undefined) {
        this.trackMeters[trackName] = 0;
      }
      this.trackMeters[trackName] = Math.max(this.trackMeters[trackName], clamp(strength, 0, 1));
    }

    readPeak(meter) {
      if (!meter) return 0;
      meter.getFloatTimeDomainData(this._meterSamples);
      let peak = 0;
      for (const sample of this._meterSamples) peak = Math.max(peak, Math.abs(sample));
      return clamp(1 + Math.log10(Math.max(.001, peak)) / 3, 0, 1);
    }

    decayMeters(factor = 0.88) {
      for (const k of Object.keys(this.trackMeters)) {
        this.trackMeters[k] = Math.max(this.readPeak(this.buses[k]?.meter), (this.lastPeaks?.[k] || 0) * factor);
        if (this.trackMeters[k] < 0.01) this.trackMeters[k] = 0;
      }
      this.lastPeaks = {...this.trackMeters};
      return this.trackMeters;
    }

    getFrequencyData(outArray) {
      if (!this.analyser) {
        outArray.fill(0);
        return false;
      }
      this.analyser.getByteFrequencyData(outArray);
      return true;
    }

    _triggerSidechain(when) {
      if (!this.ctx) return;
      for (const [name, bus] of Object.entries(this.buses)) {
        if (name === "drums" || bus.role === "drums" || bus.role === "perc") continue;
        if (!bus || bus.sidechainDuck <= 0.02 || bus.effectivelyMuted) continue;
        const depth = clamp(1.0 - bus.sidechainDuck * 0.72, 0.22, 1.0);
        const param = bus.duckGain.gain;
        param.cancelScheduledValues(when);
        param.setValueAtTime(1.0, when);
        param.linearRampToValueAtTime(depth, when + 0.014);
        param.exponentialRampToValueAtTime(1.0, when + 0.21);
      }
    }

    // ------------------------------------------------------------------
    // Musical Voices (Millisecond-Latency Audition & Sequencer Voices — 54 Patches + 8 Drum Kits, 1..24 Buses)
    // ------------------------------------------------------------------

    triggerChord(voicing, durationSec = 1.1, velocity = 82, when = null, instrumentName = null, busName = "chords") {
      const ctx = this.ensureContext();
      const t0 = when ?? ctx.currentTime + 0.002;
      const bus = this.buses[busName] || this.buses.chords;
      if (!bus || !Array.isArray(voicing) || !voicing.length) return;
      const inst = instrumentName || bus.instrument || "rhodes_ep";
      const vel = clamp(velocity / 127, 0.12, 1.0);
      const gainPerVoice = (0.28 * vel) / Math.sqrt(voicing.length);

      const isStrings = inst === "silk_strings";
      const isPad = inst === "analog_saw_pad" || isStrings;
      const isOverdrive = inst === "overdrive_rock_guitar";
      const isJazzGtr = inst === "clean_jazz_guitar";
      const isAcousticGtr = inst === "acoustic_guitar_pad";
      const isHybridPianoGtr = inst === "bright_piano_guitar";
      const isOrgan = inst === "hammond_jazz_organ";
      const isBrass = inst === "synth_brass_80s";
      const isAccordion = inst === "accordion_musette";
      const isDxEp = inst === "electric_piano";
      const isRhodes = inst === "rhodes_ep";

      const isStrum = isAcousticGtr || isJazzGtr || isOverdrive || isHybridPianoGtr;
      const attack = isStrings ? 0.095 : isPad ? 0.05 : isAccordion ? 0.038 : isBrass ? 0.028 : isStrum ? 0.005 : 0.009;
      const strumGap = isStrum ? (isOverdrive ? 0.012 : 0.018) : (isRhodes || isDxEp) ? 0.009 : 0.005;

      voicing.forEach((midi, idx) => {
        const start = t0 + idx * strumGap;
        if(this.sampleNote(bus,inst,midi,velocity,start,durationSec))return;
        const freq = midiToFreq(midi);
        const env = ctx.createGain();
        const filt = ctx.createBiquadFilter();
        filt.type = "lowpass";

        const osc1 = ctx.createOscillator();
        const osc2 = ctx.createOscillator();
        const osc2Gain = ctx.createGain();

        if (isOverdrive) {
          osc1.type = "sawtooth";
          osc2.type = "triangle";
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(freq * 2, start);
          osc2Gain.gain.setValueAtTime(0.32, start);

          const shaper = ctx.createWaveShaper();
          shaper.curve = getSaturationCurve(2.8, 0.22);
          filt.frequency.setValueAtTime(3600, start);
          filt.Q.value = 1.1;

          env.gain.setValueAtTime(0.0001, start);
          env.gain.linearRampToValueAtTime(gainPerVoice * 0.78, start + attack);
          env.gain.exponentialRampToValueAtTime(Math.max(0.0001, gainPerVoice * 0.45), start + durationSec * 0.85);
          env.gain.exponentialRampToValueAtTime(0.0001, start + durationSec + 0.16);

          osc1.connect(shaper);
          osc2.connect(osc2Gain);
          osc2Gain.connect(shaper);
          shaper.connect(filt);
          filt.connect(env);
          env.connect(bus.input);

          const stopAt = start + durationSec + 0.2;
          osc1.start(start);
          osc2.start(start);
          osc1.stop(stopAt);
          osc2.stop(stopAt);
          return;
        }

        if (isOrgan) {
          osc1.type = "sine";
          osc2.type = "triangle";
          const osc3 = ctx.createOscillator();
          osc3.type = "sine";
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(freq * 2, start);
          osc3.frequency.setValueAtTime(freq * 3, start);
          osc2Gain.gain.setValueAtTime(0.55, start);
          const osc3Gain = ctx.createGain();
          osc3Gain.gain.setValueAtTime(0.28, start);

          // Leslie rotary speaker tremolo
          const leslie = ctx.createOscillator();
          const leslieDepth = ctx.createGain();
          leslie.frequency.value = 5.6;
          leslieDepth.gain.value = gainPerVoice * 0.16;

          filt.frequency.setValueAtTime(4200, start);
          env.gain.setValueAtTime(0.0001, start);
          env.gain.linearRampToValueAtTime(gainPerVoice * 0.88, start + 0.008);
          env.gain.setValueAtTime(gainPerVoice * 0.84, start + Math.max(0.02, durationSec * 0.92));
          env.gain.exponentialRampToValueAtTime(0.0001, start + durationSec + 0.08);
          leslie.connect(leslieDepth);
          leslieDepth.connect(env.gain);

          osc1.connect(filt);
          osc2.connect(osc2Gain);
          osc2Gain.connect(filt);
          osc3.connect(osc3Gain);
          osc3Gain.connect(filt);
          filt.connect(env);
          env.connect(bus.input);

          const stopAt = start + durationSec + 0.12;
          osc1.start(start);
          osc2.start(start);
          osc3.start(start);
          leslie.start(start);
          osc1.stop(stopAt);
          osc2.stop(stopAt);
          osc3.stop(stopAt);
          leslie.stop(stopAt);
          return;
        }

        if (isBrass) {
          osc1.type = "sawtooth";
          osc2.type = "sawtooth";
          osc1.detune.value = -7;
          osc2.detune.value = 7;
          osc1.frequency.setValueAtTime(freq * 0.985, start);
          osc1.frequency.exponentialRampToValueAtTime(freq, start + 0.025);
          osc2.frequency.setValueAtTime(freq, start);
          osc2Gain.gain.setValueAtTime(0.85, start);
          filt.frequency.setValueAtTime(420, start);
          filt.frequency.exponentialRampToValueAtTime(3100, start + 0.055);
          filt.frequency.exponentialRampToValueAtTime(1450, start + durationSec + 0.15);
          filt.Q.value = 1.6;
        } else if (isAccordion) {
          osc1.type = "sawtooth";
          osc2.type = "sawtooth";
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(freq, start);
          osc2.detune.value = 11; // French musette twin-reed beat
          osc2Gain.gain.setValueAtTime(0.75, start);
          filt.type = "bandpass";
          filt.frequency.setValueAtTime(1150, start);
          filt.Q.value = 0.85;
        } else if (isPad) {
          osc1.type = "sawtooth";
          osc2.type = isStrings ? "sawtooth" : "triangle";
          osc1.detune.value = -8;
          osc2.detune.value = 8;
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(freq, start);
          osc2Gain.gain.setValueAtTime(0.6, start);
          filt.frequency.setValueAtTime(isStrings ? 2100 : 1750, start);
          filt.frequency.exponentialRampToValueAtTime(1150, start + durationSec + 0.2);
        } else if (isAcousticGtr || isJazzGtr || isHybridPianoGtr) {
          osc1.type = isJazzGtr ? "sine" : "triangle";
          osc2.type = "sawtooth";
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(freq * (isHybridPianoGtr ? 2 : 1), start);
          osc2.detune.value = 4;
          osc2Gain.gain.setValueAtTime(isJazzGtr ? 0.18 : 0.36, start);
          osc2Gain.gain.exponentialRampToValueAtTime(0.02, start + Math.min(0.45, durationSec));
          filt.frequency.setValueAtTime(isJazzGtr ? 2100 : 3800, start);
          filt.frequency.exponentialRampToValueAtTime(760, start + durationSec + 0.18);
        } else if (isDxEp) {
          osc1.type = "sine";
          osc2.type = "sine";
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(Math.min(11000, freq * 7), start);
          osc2Gain.gain.setValueAtTime(0.32, start);
          osc2Gain.gain.exponentialRampToValueAtTime(0.008, start + 0.22);
          filt.frequency.setValueAtTime(4800, start);
          filt.frequency.exponentialRampToValueAtTime(1200, start + durationSec + 0.2);
        } else {
          // Rhodes EP / Warm Grand Piano
          osc1.type = "sine";
          osc2.type = "triangle";
          osc1.frequency.setValueAtTime(freq, start);
          osc2.frequency.setValueAtTime(freq * (isRhodes ? 3 : 2), start);
          osc2Gain.gain.setValueAtTime(isRhodes ? 0.26 : 0.34, start);
          osc2Gain.gain.exponentialRampToValueAtTime(0.015, start + Math.min(0.42, durationSec));
          filt.frequency.setValueAtTime(isRhodes ? 2900 : 3400, start);
          filt.frequency.exponentialRampToValueAtTime(880, start + durationSec + 0.2);
        }

        const sustainRatio = (isPad || isBrass || isAccordion) ? 0.74 : 0.32;
        env.gain.setValueAtTime(0.0001, start);
        env.gain.linearRampToValueAtTime(gainPerVoice, start + attack);
        env.gain.exponentialRampToValueAtTime(
          Math.max(0.0001, gainPerVoice * sustainRatio),
          start + Math.max(attack + 0.08, durationSec * 0.85)
        );
        env.gain.exponentialRampToValueAtTime(0.0001, start + durationSec + 0.24);

        osc1.connect(filt);
        osc2.connect(osc2Gain);
        osc2Gain.connect(filt);
        filt.connect(env);
        env.connect(bus.input);

        osc1.start(start);
        osc2.start(start);
        const stopAt = start + durationSec + 0.28;
        osc1.stop(stopAt);
        osc2.stop(stopAt);
      });

      this._pulseMeter(busName || "chords", vel * 0.92);
    }

    triggerMelodyNote(pitch, durationSec = 0.48, velocity = 96, when = null, instrumentName = null, busName = "vocal") {
      const ctx = this.ensureContext();
      const t0 = when ?? ctx.currentTime + 0.002;
      const bus = this.buses[busName] || this.buses.vocal;
      if (!bus) return;
      const inst = instrumentName || bus.instrument || "airy_pop";
      if (this._playUserRegion(bus, inst, pitch, velocity, t0, durationSec)) return;
      const vel = clamp(velocity / 127, 0.15, 1.0);
      const freq = midiToFreq(pitch);
      const dur = Math.max(0.11, durationSec);

      const isSax = inst === "alto_sax_lead";
      const isViolin = inst === "violin_solo";
      const isErhu = inst === "erhu_lead";
      const isFlute = inst === "dizi_bamboo_flute" || inst === "intimate_folk";
      const isTrumpet = inst === "muted_trumpet_lead";
      const isChoir = inst === "ethereal_choir";
      const isEnergetic = inst === "clear_energetic";
      const isRnb = inst === "warm_rnb";

      const osc = ctx.createOscillator();
      const sub = ctx.createOscillator();
      osc.type = isEnergetic ? "square" : isFlute ? "triangle" : (isChoir || inst === "dreamy_synthpop") ? "triangle" : "sawtooth";
      sub.type = "sine";

      // Characteristic pitch scoop for Erhu / Sax / R&B
      if (isErhu || isSax || isRnb) {
        const startRatio = isErhu ? 0.972 : 0.984;
        const glideSec = isErhu ? 0.052 : 0.030;
        osc.frequency.setValueAtTime(freq * startRatio, t0);
        osc.frequency.exponentialRampToValueAtTime(freq, t0 + glideSec);
        sub.frequency.setValueAtTime(freq * startRatio, t0);
        sub.frequency.exponentialRampToValueAtTime(freq, t0 + glideSec);
      } else {
        osc.frequency.setValueAtTime(freq, t0);
        sub.frequency.setValueAtTime(freq, t0);
      }

      // Expressive vibrato
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfo.frequency.value = isErhu ? 6.0 : isViolin ? 5.8 : 5.4;
      const vibDepth = isErhu ? 0.0085 : (isViolin || isSax) ? 0.0065 : 0.0045;
      lfoGain.gain.setValueAtTime(0.0, t0);
      lfoGain.gain.linearRampToValueAtTime(freq * vibDepth, t0 + Math.min(0.24, dur * 0.6));
      lfo.connect(lfoGain);
      lfoGain.connect(osc.frequency);
      lfoGain.connect(sub.frequency);

      // Instrument-specific cavity / reed / formant shaping
      const formant1 = ctx.createBiquadFilter();
      formant1.type = "bandpass";
      const f1Hz = isTrumpet ? 1720 : isSax ? 1140 : isErhu ? 1080 : isViolin ? 540 : isChoir ? 720 : isRnb ? 620 : 940;
      formant1.frequency.setValueAtTime(f1Hz, t0);
      formant1.Q.value = isTrumpet ? 2.8 : isErhu ? 2.6 : 1.9;

      const lowpass = ctx.createBiquadFilter();
      lowpass.type = "lowpass";
      lowpass.frequency.setValueAtTime(isFlute ? 2600 : isTrumpet ? 3100 : isViolin ? 4200 : 3300, t0);

      const env = ctx.createGain();
      const peak = (isTrumpet ? 0.30 : 0.26) * vel;
      const att = isChoir ? 0.068 : isViolin ? 0.045 : isErhu ? 0.038 : isEnergetic ? 0.008 : 0.022;
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(peak, t0 + att);
      env.gain.setValueAtTime(peak * 0.85, t0 + Math.max(att + 0.01, dur * 0.78));
      env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur + 0.12);

      // Breath chiff for Dizi / Concert Flute
      if (isFlute && this.noiseBuffer) {
        const chiffSrc = ctx.createBufferSource();
        chiffSrc.buffer = this.noiseBuffer;
        const chiffBp = ctx.createBiquadFilter();
        chiffBp.type = "bandpass";
        chiffBp.frequency.value = inst === "dizi_bamboo_flute" ? 3100 : 2400;
        chiffBp.Q.value = 2.0;
        const chiffEnv = ctx.createGain();
        chiffEnv.gain.setValueAtTime(0.08 * vel, t0);
        chiffEnv.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.055);
        chiffSrc.connect(chiffBp);
        chiffBp.connect(chiffEnv);
        chiffEnv.connect(bus.input);
        chiffSrc.start(t0);
        chiffSrc.stop(t0 + 0.07);
      }

      const formantMix = ctx.createGain();
      formantMix.gain.value = (isTrumpet || isErhu || isSax) ? 0.78 : 0.55;
      const bodyMix = ctx.createGain();
      bodyMix.gain.value = isTrumpet ? 0.18 : 0.52;

      if (isSax) {
        const reedShaper = ctx.createWaveShaper();
        reedShaper.curve = getSaturationCurve(2.0, 0.25);
        osc.connect(reedShaper);
        reedShaper.connect(formant1);
        reedShaper.connect(lowpass);
      } else {
        osc.connect(formant1);
        osc.connect(lowpass);
      }
      formant1.connect(formantMix);
      formantMix.connect(env);

      sub.connect(lowpass);
      lowpass.connect(bodyMix);
      bodyMix.connect(env);

      env.connect(bus.input);

      osc.start(t0);
      sub.start(t0);
      lfo.start(t0);
      const stopAt = t0 + dur + 0.16;
      osc.stop(stopAt);
      sub.stop(stopAt);
      lfo.stop(stopAt);

      this._pulseMeter(busName || "vocal", vel * 0.95);
    }

    triggerBassNote(pitch, durationSec = 0.36, velocity = 95, when = null, instrumentName = null, busName = "bass") {
      const ctx = this.ensureContext();
      const t0 = when ?? ctx.currentTime + 0.002;
      const bus = this.buses[busName] || this.buses.bass;
      if (!bus) return;
      const inst = instrumentName || bus.instrument || "funky_bass";
      if(this.sampleNote(bus,inst,pitch,velocity,t0,durationSec))return;
      const vel = clamp(velocity / 127, 0.15, 1.0);
      const freq = midiToFreq(pitch);
      const dur = Math.max(0.1, durationSec);

      const is808 = inst === "glide_808_bass";
      const isFretless = inst === "fretless_mwah_bass";
      const isCello = inst === "deep_cello_pulse";
      const isUpright = inst === "warm_upright_bass";
      const isReese = inst === "reese_neuro_bass";
      const isAcid = inst === "acid_303_bass";
      const isSub = inst === "smooth_sub_bass";
      const isFunky = inst === "funky_bass";
      const isPick = inst === "driving_pick_bass";

      const sub = ctx.createOscillator();
      const harm = ctx.createOscillator();
      sub.type = "sine";
      harm.type = (isSub || isUpright || is808) ? "triangle" : "sawtooth";

      if (is808) {
        sub.frequency.setValueAtTime(freq * 2.25, t0);
        sub.frequency.exponentialRampToValueAtTime(freq, t0 + 0.032);
        harm.frequency.setValueAtTime(freq * 2.25, t0);
        harm.frequency.exponentialRampToValueAtTime(freq, t0 + 0.032);
      } else {
        sub.frequency.setValueAtTime(freq, t0);
        harm.frequency.setValueAtTime(freq, t0);
      }

      if (isReese) {
        harm.detune.value = 14;
      }

      const filt = ctx.createBiquadFilter();
      filt.type = "lowpass";
      if (isFretless) {
        filt.frequency.setValueAtTime(360, t0);
        filt.frequency.exponentialRampToValueAtTime(1180, t0 + Math.min(0.11, dur * 0.45));
        filt.frequency.exponentialRampToValueAtTime(480, t0 + dur + 0.06);
        filt.Q.value = 3.4;
      } else if (isAcid) {
        filt.frequency.setValueAtTime(2800, t0);
        filt.frequency.exponentialRampToValueAtTime(260, t0 + Math.min(0.22, dur));
        filt.Q.value = 7.5;
      } else if (isCello) {
        filt.frequency.setValueAtTime(920, t0);
        filt.Q.value = 1.1;
      } else {
        const startCut = isPick ? 1750 : (isFunky || inst === "rolling_synth_bass") ? 1380 : isReese ? 680 : 580;
        filt.frequency.setValueAtTime(startCut, t0);
        filt.frequency.exponentialRampToValueAtTime(isReese ? 480 : 240, t0 + Math.min(0.28, dur));
        filt.Q.value = isFunky ? 3.4 : 1.4;
      }

      const env = ctx.createGain();
      const peak = 0.36 * vel;
      const att = isCello ? 0.042 : isFretless ? 0.015 : is808 ? 0.004 : 0.007;
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(peak, t0 + att);
      env.gain.exponentialRampToValueAtTime(
        Math.max(0.0001, peak * ((isCello || isReese || is808) ? 0.72 : 0.45)),
        t0 + Math.max(att + 0.02, dur * 0.85)
      );
      env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur + 0.09);

      const harmGain = ctx.createGain();
      harmGain.gain.value = (isSub || is808) ? 0.24 : isAcid ? 0.72 : 0.54;

      sub.connect(env);
      harm.connect(harmGain);
      harmGain.connect(filt);
      filt.connect(env);
      env.connect(bus.input);

      sub.start(t0);
      harm.start(t0);
      const stopAt = t0 + dur + 0.12;
      sub.stop(stopAt);
      harm.stop(stopAt);

      if (isReese) {
        const detOsc = ctx.createOscillator();
        detOsc.type = "sawtooth";
        detOsc.frequency.setValueAtTime(freq, t0);
        detOsc.detune.value = -14;
        detOsc.connect(harmGain);
        detOsc.start(t0);
        detOsc.stop(stopAt);
      }

      this._pulseMeter(busName || "bass", vel * 0.9);
    }

    triggerArpNote(pitch, durationSec = 0.24, velocity = 72, when = null, instrumentName = null, busName = "arp") {
      const ctx = this.ensureContext();
      const t0 = when ?? ctx.currentTime + 0.002;
      const bus = this.buses[busName] || this.buses.arp;
      if (!bus) return;
      const inst = instrumentName || bus.instrument || "brass_bell_arp";
      if(this.sampleNote(bus,inst,pitch,velocity,t0,durationSec))return;
      const vel = clamp(velocity / 127, 0.12, 1.0);
      const freq = midiToFreq(pitch);
      const dur = Math.max(0.09, durationSec);

      const is8Bit = inst === "chiptune_8bit_arp";
      const isPulse = inst === "cyber_pulse_arp" || is8Bit;
      const isSupersaw = inst === "supersaw_trance_arp";
      const isGuzheng = inst === "silk_pluck";
      const isPipa = inst === "pipa_jade_pluck";
      const isKoto = inst === "koto_sakura_pluck";
      const isKalimba = inst === "kalimba_thumb_arp";
      const isMarimba = inst === "marimba_wood_arp";
      const isPizz = inst === "pizzicato_strings_arp";
      const isVibes = inst === "sparkle_bell_arp";

      const osc = ctx.createOscillator();
      const over = ctx.createOscillator();
      osc.type = isPulse ? "square" : (isSupersaw || isGuzheng || isPipa || isKoto) ? "sawtooth" : (isKalimba || isMarimba || isVibes) ? "sine" : "triangle";
      over.type = is8Bit ? "square" : "sine";

      if (isKoto) {
        osc.frequency.setValueAtTime(freq * 1.02, t0);
        osc.frequency.exponentialRampToValueAtTime(freq, t0 + 0.032);
      } else if (isGuzheng) {
        osc.frequency.setValueAtTime(freq, t0);
        osc.frequency.linearRampToValueAtTime(freq * 1.012, t0 + Math.min(0.09, dur * 0.5));
        osc.frequency.linearRampToValueAtTime(freq, t0 + Math.min(0.18, dur));
      } else {
        osc.frequency.setValueAtTime(freq, t0);
      }

      const overRatio = isKalimba ? 5.4 : (isMarimba || isVibes || inst === "celesta_harp_arp") ? 4.0 : (isGuzheng || isPipa) ? 3.0 : 2.0;
      over.frequency.setValueAtTime(Math.min(11500, freq * overRatio), t0);

      const filt = ctx.createBiquadFilter();
      filt.type = "lowpass";
      const startCut = isPizz ? 2100 : isMarimba ? 2600 : isPulse ? 4200 : (isGuzheng || isPipa) ? 5800 : 4800;
      filt.frequency.setValueAtTime(startCut, t0);
      filt.frequency.exponentialRampToValueAtTime(is8Bit ? 2800 : 880, t0 + dur + 0.08);

      const overGain = ctx.createGain();
      overGain.gain.setValueAtTime(isKalimba ? 0.34 : isPipa ? 0.38 : 0.26, t0);
      overGain.gain.exponentialRampToValueAtTime(0.008, t0 + Math.min(isKalimba ? 0.06 : 0.14, dur));

      const effectiveDur = isPizz ? Math.min(0.14, dur) : isMarimba ? Math.min(0.18, dur) : dur;
      const env = ctx.createGain();
      const peak = (is8Bit ? 0.16 : 0.21) * vel;
      env.gain.setValueAtTime(0.0001, t0);
      env.gain.linearRampToValueAtTime(peak, t0 + (isMarimba ? 0.005 : 0.003));
      env.gain.exponentialRampToValueAtTime(0.0001, t0 + effectiveDur + (isPizz ? 0.06 : 0.14));

      osc.connect(filt);
      over.connect(overGain);
      overGain.connect(filt);
      filt.connect(env);
      env.connect(bus.input);

      const stopAt = t0 + effectiveDur + 0.18;
      osc.start(t0);
      over.start(t0);
      osc.stop(stopAt);
      over.stop(stopAt);

      if (isSupersaw) {
        for (const det of [-14, 14]) {
          const sOsc = ctx.createOscillator();
          sOsc.type = "sawtooth";
          sOsc.frequency.setValueAtTime(freq, t0);
          sOsc.detune.value = det;
          sOsc.connect(filt);
          sOsc.start(t0);
          sOsc.stop(stopAt);
        }
      }

      this._pulseMeter(busName || "arp", vel * 0.85);
    }

    triggerDrum(lane, velocity = 104, when = null, instrumentName = null, busName = "drums") {
      const ctx = this.ensureContext();
      const t0 = when ?? ctx.currentTime + 0.002;
      const bus = this.buses[busName] || this.buses.drums;
      if (!bus) return;
      const inst = instrumentName || bus.instrument || "retro_linn";
      if(this.sampleNote(bus,inst,0,velocity,t0,0,lane)){
        if(lane==="kick") this._triggerSidechain?.(t0,velocity/127);
        return;
      }
      const vel = clamp(velocity / 127, 0.18, 1.0);

      const is808 = inst === "tr808_trap_kit";
      const isChip = inst === "chiptune_arcade_kit";
      const isCinematic = inst === "cinematic_toms";
      const isBrush = inst === "soft_brush_kit";
      const isGated = inst === "gated_80s_drums";
      const isRock = inst === "tight_rock_kit";

      if (lane === "kick") {
        const osc = ctx.createOscillator();
        const env = ctx.createGain();
        osc.type = isChip ? "triangle" : "sine";
        const startHz = isChip ? 195 : isRock ? 172 : isCinematic ? 128 : 152;
        const endHz = is808 ? 38 : isCinematic ? 44 : 46;
        const tail = is808 ? 0.42 : isCinematic ? 0.36 : isChip ? 0.15 : 0.24;
        osc.frequency.setValueAtTime(startHz, t0);
        osc.frequency.exponentialRampToValueAtTime(endHz, t0 + 0.09);

        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime((isBrush ? 0.48 : 0.64) * vel, t0 + 0.003);
        env.gain.exponentialRampToValueAtTime(0.0001, t0 + tail);

        osc.connect(env);
        env.connect(bus.input);
        osc.start(t0);
        osc.stop(t0 + tail + 0.03);

        // Kick drives live sidechain ducking on harmonic/bass buses
        this._triggerSidechain(t0);
      } else if (lane === "snare") {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const hp = ctx.createBiquadFilter();
        hp.type = isChip ? "bandpass" : "highpass";
        hp.frequency.value = isChip ? 1800 : is808 ? 2800 : isBrush ? 2500 : 1200;
        const nEnv = ctx.createGain();
        const decay = isGated ? 0.27 : isBrush ? 0.19 : isChip ? 0.11 : 0.15;
        nEnv.gain.setValueAtTime((isBrush ? 0.22 : 0.32) * vel, t0);
        nEnv.gain.exponentialRampToValueAtTime(0.0001, t0 + decay);
        src.connect(hp);
        hp.connect(nEnv);
        nEnv.connect(bus.input);
        src.start(t0);
        src.stop(t0 + decay + 0.02);

        const body = ctx.createOscillator();
        body.type = isChip ? "square" : "triangle";
        body.frequency.setValueAtTime(isRock ? 235 : isCinematic ? 155 : 205, t0);
        body.frequency.exponentialRampToValueAtTime(isCinematic ? 92 : 118, t0 + 0.07);
        const bEnv = ctx.createGain();
        bEnv.gain.setValueAtTime(0.28 * vel, t0);
        bEnv.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.09);
        body.connect(bEnv);
        bEnv.connect(bus.input);
        body.start(t0);
        body.stop(t0 + 0.11);
      } else if (lane === "chh" || lane === "ohh") {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const hp = ctx.createBiquadFilter();
        hp.type = "highpass";
        hp.frequency.value = is808 ? 8200 : lane === "chh" ? 7200 : 6000;
        const env = ctx.createGain();
        if(lane==="ohh")bus.hat=env;
        const dur = lane === "chh" ? (isChip ? 0.038 : 0.052) : 0.24;
        env.gain.setValueAtTime((lane === "chh" ? 0.16 : 0.2) * vel, t0);
        env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
        src.connect(hp);
        hp.connect(env);
        env.connect(bus.input);
        src.start(t0);
        src.stop(t0 + dur + 0.02);
      } else if (lane === "clap") {
        const offsets = [0, 0.011, 0.022];
        offsets.forEach((off, idx) => {
          const src = ctx.createBufferSource();
          src.buffer = this.noiseBuffer;
          const bp = ctx.createBiquadFilter();
          bp.type = "bandpass";
          bp.frequency.value = 1650;
          bp.Q.value = 1.6;
          const env = ctx.createGain();
          const tail = idx === offsets.length - 1 ? 0.15 : 0.032;
          env.gain.setValueAtTime(0.24 * vel, t0 + off);
          env.gain.exponentialRampToValueAtTime(0.0001, t0 + off + tail);
          src.connect(bp);
          bp.connect(env);
          env.connect(bus.input);
          src.start(t0 + off);
          src.stop(t0 + off + tail + 0.02);
        });
      } else if (lane === "tom") {
        const osc = ctx.createOscillator();
        const env = ctx.createGain();
        osc.type = isChip ? "triangle" : "sine";
        const startHz = isCinematic ? 132 : isGated ? 210 : 175;
        const endHz = isCinematic ? 62 : 84;
        const tail = isCinematic ? 0.34 : 0.22;
        osc.frequency.setValueAtTime(startHz, t0);
        osc.frequency.exponentialRampToValueAtTime(endHz, t0 + 0.11);
        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime(0.48 * vel, t0 + 0.004);
        env.gain.exponentialRampToValueAtTime(0.0001, t0 + tail);
        osc.connect(env);
        env.connect(bus.input);
        osc.start(t0);
        osc.stop(t0 + tail + 0.03);
      } else if (lane === "rim") {
        const osc1 = ctx.createOscillator();
        const osc2 = ctx.createOscillator();
        const env = ctx.createGain();
        osc1.type = (is808 || isChip) ? "square" : "triangle";
        osc2.type = (is808 || isChip) ? "square" : "sine";
        osc1.frequency.setValueAtTime(is808 ? 540 : 490, t0);
        osc2.frequency.setValueAtTime(is808 ? 800 : 1280, t0);
        const dur = is808 ? 0.085 : 0.048;
        env.gain.setValueAtTime(0.26 * vel, t0);
        env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
        osc1.connect(env);
        osc2.connect(env);
        env.connect(bus.input);
        osc1.start(t0);
        osc2.start(t0);
        osc1.stop(t0 + dur + 0.02);
        osc2.stop(t0 + dur + 0.02);
      } else if (lane === "crash") {
        const src = ctx.createBufferSource();
        src.buffer = this.noiseBuffer;
        const hp = ctx.createBiquadFilter();
        hp.type = "highpass";
        hp.frequency.value = isBrush ? 3600 : 4500;
        const env = ctx.createGain();
        const dur = isBrush ? 0.45 : 0.62;
        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime((isBrush ? 0.18 : 0.26) * vel, t0 + (isCinematic ? 0.018 : 0.005));
        env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
        src.connect(hp);
        hp.connect(env);
        env.connect(bus.input);
        src.start(t0);
        src.stop(t0 + dur + 0.03);
      }

      this._pulseMeter(busName || "drums", vel * 0.96);
    }

    // Direct 0ms Interactive Audition Helpers
    previewChord(voicing, _symbol) {
      if (!Array.isArray(voicing) || !voicing.length) return;
      this.triggerChord(voicing, 1.15, 92, null);
    }

    previewNote(pitch, trackName = "vocal") {
      if (trackName === "bass") {
        this.triggerBassNote(pitch, 0.42, 102, null);
      } else if (trackName === "arp") {
        this.triggerArpNote(pitch, 0.34, 88, null);
      } else {
        const tr = this.trackSpecs[trackName] || {};
        if (["rhythm","chords","pad"].includes(tr.role)) this.triggerChord([pitch], .52, 94, null,tr.instrument,trackName);
        else this.triggerMelodyNote(pitch, 0.45, 98, null, tr.instrument, trackName);
      }
    }

    previewDrum(lane) {
      this.triggerDrum(lane, 108, null);
    }

    // ------------------------------------------------------------------
    // Lookahead Full-Blueprint / Single-Section Sequencer
    // ------------------------------------------------------------------

    scheduleAutomation(beat, time) {
      if(!this.ctx||!this.blueprint)return;
      const seconds=60/this.blueprint.bpm;
      for(const [name,bus] of Object.entries({...this.buses,master:this.masterStrip})){
        if(!bus?.autoGain)continue;
        const lanes=this.blueprint.automation_lanes?.[name]||{};
        const spec=this.trackSpecs?.[name]||{};
        for(const [key,param,base,scale] of [
          ["volume",bus.autoGain.gain,1,1],["pan",bus.panner?.pan,spec.pan??0,1],
          ["filter_cutoff",bus.autoFilter.frequency,18000,1],
          ["reverb_send",bus.reverbSend.gain,spec.reverb_send??(name==="master"?0:.2),.65]
        ]){
          if(!param?.cancelScheduledValues)continue;
          const points=lanes[key]||[];
          let value=points[0]?.value??base;
          for(let i=0;i<points.length;i++){
            const p=points[i],q=points[i-1];
            if(p.beat<=beat)value=p.value;
            else{
              if(q)value=q.value+(p.value-q.value)*(beat-q.beat)/(p.beat-q.beat);
              break;
            }
          }
          param.cancelScheduledValues(time);
          param.setValueAtTime(value*scale,time);
          for(const p of points)if(p.beat>beat)param.linearRampToValueAtTime(p.value*scale,time+(p.beat-beat)*seconds);
        }
      }
    }

    setBlueprint(blueprint) {
      if (blueprint !== this.blueprint && this._userSamples.state.ctx) {
        this._userSamples.reset(this.isPlaying ? this.ctx : null);
      }
      this.blueprint = blueprint;
      if (blueprint && Array.isArray(blueprint.tracks_mix)) {
        this.applyTracksMix(blueprint.tracks_mix);
      }
      this._rebuildTimeline();
    }

    _rebuildTimeline() {
      this._timeline = [];
      if (!this.blueprint || !Array.isArray(this.blueprint.sections)) {
        this._totalSteps16 = 16;
        return;
      }
      const sections = this.sectionOnlyId
        ? this.blueprint.sections.filter((s) => s.id === this.sectionOnlyId)
        : this.blueprint.sections;
      const list = sections.length ? sections : this.blueprint.sections;

      this.beatsPerBar = ["3/4", "6/8"].includes(this.blueprint.time_sig) ? 3 : 4;
      let cursorBeats = 0;
      for (const sec of list) {
        const bars = Math.max(1, Number(sec.bars || 4));
        const durBeats = bars * this.beatsPerBar;
        this._timeline.push({
          section: sec,
          startBeat: cursorBeats,
          endBeat: cursorBeats + durBeats,
          startStep16: Math.round(cursorBeats * 4),
          endStep16: Math.round((cursorBeats + durBeats) * 4),
        });
        cursorBeats += durBeats;
      }
      this._totalSteps16 = Math.max(this.beatsPerBar * 4, Math.round(cursorBeats * 4));
    }

    _startAmbience() {
      this._stopAmbience();
      if(this.ctx)this.scheduleAutomation(0,this.ctx.currentTime);
      if (!this.ctx || !this.blueprint) return;
      const tex = this.blueprint.ambience_texture || "none";
      if (tex === "none") return;

      const src = this.ctx.createBufferSource();
      src.buffer = this.noiseBuffer;
      src.loop = true;

      const filt = this.ctx.createBiquadFilter();
      const gain = this.ctx.createGain();

      if (tex === "night_rain") {
        filt.type = "bandpass";
        filt.frequency.value = 1850;
        filt.Q.value = 0.7;
        gain.gain.value = 0.018;
      } else if (tex === "ocean_wave") {
        filt.type = "lowpass";
        filt.frequency.value = 540;
        gain.gain.value = 0.025;
      } else {
        // vinyl_breeze
        filt.type = "bandpass";
        filt.frequency.value = 3400;
        filt.Q.value = 1.2;
        gain.gain.value = 0.009;
      }

      src.connect(filt);
      filt.connect(gain);
      gain.connect(this.masterBus);
      src.start();
      this._ambienceNode = src;
      this._ambienceGain = gain;
    }

    _stopAmbience() {
      if (this._ambienceNode) {
        try {
          this._ambienceNode.stop();
        } catch (_e) {}
        this._ambienceNode.disconnect();
        this._ambienceNode = null;
      }
      if (this._ambienceGain) {
        this._ambienceGain.disconnect();
        this._ambienceGain = null;
      }
    }

    play(blueprint, options = {}) {
      const ctx = this.ensureContext();
      this.stop();
      if (blueprint) {
        this.blueprint = blueprint;
      }
      if (!this.blueprint || !Array.isArray(this.blueprint.sections) || !this.blueprint.sections.length) {
        return;
      }
      this.warmSamples(this.blueprint.tracks_mix||[]);
      this.sectionOnlyId = options.sectionId || null;
      if (typeof options.loop === "boolean") {
        this.loop = options.loop;
      }
      this._onTick = options.onTick || this._onTick;
      this._onEnded = options.onEnded || this._onEnded;

      this.applyTracksMix(this.blueprint.tracks_mix || []);
      this._rebuildTimeline();

      this.isPlaying = true;
      const location = global.location;
      if (LOCAL_USER_SAMPLES.has(location?.hostname) && ["http:", "https:"].includes(location?.protocol) &&
          typeof global.fetch === "function" && typeof global.AbortController === "function" &&
          typeof ctx.decodeAudioData === "function" && ctx.sampleRate >= 8000 && ctx.sampleRate <= 192000) {
        this._userSamples.reset(ctx);
      }
      this._playheadBeat = clamp(Number(options.startBeat || 0), 0, (this._totalSteps16 - 1) / 4);
      this._currentStep16 = Math.floor(this._playheadBeat * 4);
      this._resumeOffset = this._playheadBeat - this._currentStep16 * .25;
      this._resumeNotes = this._playheadBeat > 0;
      this._nextStepTime = ctx.currentTime + 0.04;
      this.scheduleAutomation(this._playheadBeat,this._nextStepTime);
      this._startAmbience();

      this._timerId = global.setInterval(() => this._scheduler(), this.lookaheadMs);
    }

    stop() {
      this._userSamples.reset();
      this._generation = (this._generation || 0) + 1;
      // Isolate scheduled voices from the next playback session, even on rapid scrubs.
      if (this.isPlaying) {
        for (const bus of Object.values(this.buses)) {
          bus.input.disconnect();
          bus.input = this.ctx.createGain();
          bus.input.connect(bus.eqLow);
        }
      }
      this.isPlaying = false;
      if (this._timerId !== null) {
        global.clearInterval(this._timerId);
        this._timerId = null;
      }
      this._stopAmbience();
      if(this.ctx)this.scheduleAutomation(0,this.ctx.currentTime);
      this._currentStep16 = 0;
      this._playheadBeat = 0;
    }

    _scheduler() {
      if (!this.isPlaying || !this.ctx || !this.blueprint) return;
      const bpm = clamp(Number(this.blueprint.bpm || 108), 48, 220);
      const secPerBeat = 60.0 / bpm;
      const secPerStep16 = secPerBeat / 4.0;

      while (this._nextStepTime < this.ctx.currentTime + this.scheduleAheadSec) {
        if (this._currentStep16 >= this._totalSteps16) {
          if (this.loop || this.blueprint.game_loop_mode) {
            this._currentStep16 = 0;
            this.scheduleAutomation(0,this._nextStepTime);
          } else {
            if (this._nextStepTime > this.ctx.currentTime) return;
            this.stop();
            if (typeof this._onEnded === "function") this._onEnded();
            return;
          }
        }
        this._scheduleStep(this._currentStep16, this._nextStepTime, secPerBeat);
        this._nextStepTime += secPerStep16 - this._resumeOffset * secPerBeat;
        this._resumeOffset = 0;
        this._resumeNotes = false;
        this._currentStep16 += 1;
      }
    }

    _scheduleStep(globalStep16, when, secPerBeat) {
      const entry = this._timeline.find(
        (item) => globalStep16 >= item.startStep16 && globalStep16 < item.endStep16
      );
      if (!entry) return;

      const sec = entry.section;
      const localStep16 = globalStep16 - entry.startStep16;
      const stepsPerBar = this.beatsPerBar * 4;
      const localBeat = localStep16 * 0.25 + this._resumeOffset;
      const stepInBar = localStep16 % stepsPerBar;
      const globalBeat = globalStep16 * 0.25 + this._resumeOffset;
      const noteOn = (start, dur) => Math.round(start*4) === localStep16 ||
        (this._resumeNotes && start < localBeat && start + dur > localBeat);
      const remaining = (start, dur) => dur - (this._resumeNotes ? Math.max(0,localBeat-start) : 0);

      // 1. Drums (16-step per bar + section-ending drum transition fill on final bar)
      const barsInSec = Math.max(1, Number(sec.bars || 4));
      const barInSec = Math.floor(localStep16 / stepsPerBar);
      const useFill =
        barInSec === barsInSec - 1 &&
        sec.has_drum_fill !== false &&
        sec.drum_fill_grid &&
        Object.keys(sec.drum_fill_grid).length > 0;
      const grid = (useFill ? sec.drum_fill_grid : sec.drum_grid) || {};
      for (const lane of DRUM_LANES) {
        const arr = grid[lane];
        if (Array.isArray(arr) && arr[stepInBar]) {
          if (lane === "crash" && stepInBar === 0 && barInSec > 0 && !useFill) continue;
          const accent = stepInBar % (this.blueprint.time_sig === "6/8" ? 6 : 4) === 0 ? 112 : 88;
          this.triggerDrum(lane, arr[stepInBar]>1 ? arr[stepInBar] : accent, when);
        }
      }

      // 2. Chords
      const chords = sec.chords || [];
      let activeChordSymbol = "";
      for (const ch of chords) {
        const chBeat = Number(ch.beat ?? Number(ch.bar || 0) * this.beatsPerBar);
        const chDur = Number(ch.duration ?? this.beatsPerBar);
        if (localBeat >= chBeat - 0.001 && localBeat < chBeat + chDur - 0.001) {
          activeChordSymbol = ch.symbol || "";
        }
        const genre=this.blueprint.genre_pack_id||"",inst=this.buses?.chords?.instrument||"";
        let style=sec.comping_style||"auto";
        if(style==="auto") style=/rock/.test(genre)?"power_drive":/citypop|funk|rnb/.test(genre)?"funk_syncopated":
          /finger/.test(genre+inst)?"guitar_fingerpick":/guitar/.test(inst)?"guitar_strum":
          /piano|ballad/.test(inst+genre)?"piano_arpeggio":"sustained_pad";
        const step=Math.round((localBeat-chBeat)*4);
        if(step<0||step>=chDur*4) continue;
        let notes=[...(ch.midi_voicing||[])],length=remaining(chBeat,chDur)*.94;
        if(!notes.length) continue;
        const pulse=this.blueprint.time_sig==="6/8"?6:4;
        const accent=step%pulse===0;
        if(style==="sustained_pad"){
          if(!noteOn(chBeat,chDur))continue;
        }else if(style==="funk_syncopated"){
          if(![0,3,6,10].includes(step%(pulse*2)))continue;
          length=accent ? .31 : .18;
        }else{
          if(step%2)continue;
          if(style==="power_drive"){notes=[notes[0]-12,notes[0]-5];length=.34;}
          else if(style==="guitar_strum"){if(!accent)notes.reverse();length=accent ? .42 : .24;}
          else{
            const pattern=style==="piano_arpeggio"?[0,1,2,3,2,1]:[0,2,1,3,2,1];
            notes=style==="piano_arpeggio"&&!step?[notes[0]-12,notes[0]]:[notes[pattern[step/2%6]%notes.length]];
            length=.86;
          }
        }
        this.triggerChord(notes,Math.min(chDur-step/4,length)*secPerBeat,
          ch.velocities?.[notes[0]]??(accent?94:72),when);
      }

      // 3. Bass Notes
      for (const bn of sec.bass_notes || []) {
        if (noteOn(Number(bn.beat || 0),Number(bn.duration || 0.4))) {
          this.triggerBassNote(
            Number(bn.pitch || 40),
            Math.max(0.12, remaining(Number(bn.beat || 0),Number(bn.duration || 0.4)) * secPerBeat),
            Number(bn.velocity || 96),
            when
          );
        }
      }

      // 4. Melody / Vocal Guide Notes
      for (const mn of sec.melody_notes || []) {
        if (noteOn(Number(mn.beat || 0),Number(mn.duration || 0.5))) {
          this.triggerMelodyNote(
            Number(mn.pitch || 64),
            Math.max(0.12, remaining(Number(mn.beat || 0),Number(mn.duration || 0.5)) * secPerBeat),
            Number(mn.velocity || 96),
            when
          );
        }
      }

      // 5. Arp Notes
      for (const an of sec.arp_notes || []) {
        if (noteOn(Number(an.beat || 0),Number(an.duration || 0.25))) {
          this.triggerArpNote(
            Number(an.pitch || 72),
            Math.max(0.1, remaining(Number(an.beat || 0),Number(an.duration || 0.25)) * secPerBeat),
            Number(an.velocity || 70),
            when
          );
        }
      }

      // 6. Dynamic Multi-Track Ensemble Buses (`harmony`, `lead_solo`, `rhythm`, `strings_pad`, `perc_fx`, `custom_*`)
      const trackNotesMap = sec.track_notes || {};
      for (const [tName, events] of Object.entries(trackNotesMap)) {
        if (!Array.isArray(events) || !events.length) continue;
        const spec = this.trackSpecs[tName] || {};
        if (Array.isArray(spec.active_sections) && spec.active_sections.length > 0) {
          if (!spec.active_sections.includes(sec.id) && !spec.active_sections.includes(sec.kind)) continue;
        }
        const role = spec.role || "";
        const inst = spec.instrument || "";
        for (const ev of events) {
          if (!noteOn(Number(ev.beat || 0),Number(ev.duration || 0.5))) continue;
          const durSec = Math.max(0.1, remaining(Number(ev.beat || 0),Number(ev.duration || 0.5)) * secPerBeat);
          const vel = Number(ev.velocity || 82);
          if (ev.lane || role === "drums" || role === "perc" || inst.includes("kit") || inst.includes("drums") || inst.includes("toms") || inst.includes("linn")) {
            this.triggerDrum(ev.lane || "rim", vel, when, inst, tName);
          } else if (role === "bass" || inst.includes("bass") || inst.includes("cello")) {
            this.triggerBassNote(Number(ev.pitch || 38), durSec, vel, when, inst, tName);
          } else if (role === "chords" || role === "rhythm" || role === "pad") {
            this.triggerChord([Number(ev.pitch || 64)], durSec, vel, when, inst, tName);
          } else if (role === "harmony" || role === "lead_solo" || role === "vocal") {
            this.triggerMelodyNote(Number(ev.pitch || 67), durSec, vel, when, inst, tName);
          } else {
            this.triggerArpNote(Number(ev.pitch || 69), durSec, vel, when, inst, tName);
          }
        }
      }

      // Schedule UI tick aligned closely with audible time
      const delayMs = Math.max(0, Math.round((when - this.ctx.currentTime) * 1000));
      const generation = this._generation;
      global.setTimeout(() => {
        if (!this.isPlaying || this._generation !== generation) return;
        this._playheadBeat = globalBeat;
        if (typeof this._onTick === "function") {
          this._onTick({
            globalBeat,
            totalBeats: this._totalSteps16 * 0.25,
            sectionId: sec.id,
            sectionBeat: localBeat,
            stepInBar,
            barInSection: Math.floor(localBeat / this.beatsPerBar),
            chordSymbol: activeChordSymbol,
          });
        }
      }, delayMs);
    }
  }

  // --------------------------------------------------------------------
  // Zero-Dependency Microphone PCM -> 16-bit WAV Recorder (Hum-to-Song)
  // --------------------------------------------------------------------

  function encodeMonoWav16(samplesFloat32, sampleRate) {
    const numSamples = samplesFloat32.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    function writeString(offset, str) {
      for (let i = 0; i < str.length; i += 1) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    }

    writeString(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i += 1) {
      const s = clamp(samplesFloat32[i], -1, 1);
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  class MuseHumRecorder {
    constructor() {
      this.stream = null;
      this.ctx = null;
      this.source = null;
      this.processor = null;
      this.chunks = [];
      this.sampleRate = 44100;
      this.isRecording = false;
      this.level = 0;
    }

    async start(onLevel) {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Microphone capture is unavailable in this browser context.");
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
      const AudioCtx = global.AudioContext || global.webkitAudioContext;
      this.ctx = new AudioCtx();
      this.sampleRate = this.ctx.sampleRate || 44100;
      this.source = this.ctx.createMediaStreamSource(this.stream);
      this.processor = this.ctx.createScriptProcessor(2048, 1, 1);
      this.chunks = [];
      this.isRecording = true;

      this.processor.onaudioprocess = (ev) => {
        if (!this.isRecording) return;
        const input = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        let sumSq = 0;
        for (let i = 0; i < input.length; i += 1) {
          copy[i] = input[i];
          sumSq += input[i] * input[i];
        }
        this.chunks.push(copy);
        this.level = Math.min(1, Math.sqrt(sumSq / input.length) * 4.5);
        if (typeof onLevel === "function") onLevel(this.level);
      };

      this.source.connect(this.processor);
      this.processor.connect(this.ctx.destination);
    }

    async stop() {
      this.isRecording = false;
      if (this.processor) {
        this.processor.disconnect();
        this.processor = null;
      }
      if (this.source) {
        this.source.disconnect();
        this.source = null;
      }
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      const sr = this.sampleRate;
      if (this.ctx) {
        try {
          await this.ctx.close();
        } catch (_e) {}
        this.ctx = null;
      }

      const totalLen = this.chunks.reduce((acc, c) => acc + c.length, 0);
      const merged = new Float32Array(totalLen);
      let pos = 0;
      for (const c of this.chunks) {
        merged.set(c, pos);
        pos += c.length;
      }
      this.chunks = [];
      this.level = 0;
      return encodeMonoWav16(merged, sr);
    }
  }

  global.MuseWebSynth = MuseWebSynth;
  global.MuseHumRecorder = MuseHumRecorder;
})(window);
