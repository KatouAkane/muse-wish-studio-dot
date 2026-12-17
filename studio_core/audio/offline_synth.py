"""Offline Multi-Instrument Physical/Wavetable Synthesizer & Mixing Bus (MIT Clean-Room).

Pure `numpy` + `scipy` deterministic audio rendering engine:
1. Multi-timbre synthesis across Chords, Bass, Drums (5-lane 16-step groove + swing), Arp, and Lead.
2. Unconditionally pole-stable RBJ 3-Band Biquad EQ (Low Shelf / Mid Peak / High Shelf).
3. Kick-triggered sidechain ducking envelope with smooth attack & exponential musical release.
4. Vectorized Schroeder-Moorer stereo damped comb + allpass algorithmic reverb.
5. Game Loop Mode: circular event spillover + raised-cosine loop crossfade + zero-crossing alignment,
   plus synchronized `Calm` / `Tension` / `Combat` adaptive vertical stems.
"""

from __future__ import annotations

import math
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import fft, signal

from ..instrument_catalog import (
    BASS_INSTRUMENT_IDS,
    CHORD_INSTRUMENT_IDS,
    DRUM_KIT_IDS,
    DRUM_LANES,
    LEAD_INSTRUMENT_IDS,
    STRUMMED_CHORD_INSTRUMENTS,
)
from ..models import MAX_DYNAMIC_TRACKS, SectionSpec, TrackMixSpec, WishBlueprint, infer_track_role
from ..safe_fs import directory_session, write_session_file
from ..job_progress import report
from .remix import DryCache, remix_source
from .mix_math import drive, pcm16, stereo_filter, vector_peak
from .peak_bounds import bounded_peak
from .vocal_guide import synthesize_vocal_guide_stem, synthesize_formant_note
from .sample_engine import SampleEngine, choke
from ..instrument_catalog import GM_DRUM_NOTE_MAP
from ..comping_groove import comping_events, drum_velocity
from ..models import LyricToken
from dataclasses import replace

DEFAULT_SAMPLE_RATE = 44100


def midi_to_hz(midi_pitch: float) -> float:
    return float(440.0 * (2.0 ** ((float(midi_pitch) - 69.0) / 12.0)))


def db_to_linear(db_val: float) -> float:
    return float(10.0 ** (float(db_val) / 20.0))


# ---------------------------------------------------------------------------
# 1. RBJ Biquad Filter Bank (Minimum-Phase, Pole-Stable)
# ---------------------------------------------------------------------------


def rbj_low_shelf_sos(freq_hz: float, gain_db: float, sr: int, slope: float = 1.0) -> np.ndarray:
    gain_clamped = float(np.clip(gain_db, -15.0, 15.0))
    if abs(gain_clamped) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    f0 = float(np.clip(freq_hz, 16.0, 0.46 * sr))
    a_amp = 10.0 ** (gain_clamped / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    c = math.cos(w0)
    s = math.sin(w0)
    alpha = (s / 2.0) * math.sqrt(max(1e-6, (a_amp + 1.0 / a_amp) * (1.0 / max(0.2, slope) - 1.0) + 2.0))
    beta = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * c + beta)
    b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * c)
    b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * c - beta)
    a0 = (a_amp + 1.0) + (a_amp - 1.0) * c + beta
    a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * c)
    a2 = (a_amp + 1.0) + (a_amp - 1.0) * c - beta
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def rbj_peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    gain_clamped = float(np.clip(gain_db, -15.0, 15.0))
    if abs(gain_clamped) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    f0 = float(np.clip(freq_hz, 24.0, 0.46 * sr))
    q_val = max(0.2, float(q))
    a_amp = 10.0 ** (gain_clamped / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    c = math.cos(w0)
    s = math.sin(w0)
    alpha = s / (2.0 * q_val)

    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * c
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * c
    a2 = 1.0 - alpha / a_amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def rbj_high_shelf_sos(freq_hz: float, gain_db: float, sr: int, slope: float = 1.0) -> np.ndarray:
    gain_clamped = float(np.clip(gain_db, -15.0, 15.0))
    if abs(gain_clamped) < 1e-4:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    f0 = float(np.clip(freq_hz, 80.0, 0.46 * sr))
    a_amp = 10.0 ** (gain_clamped / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    c = math.cos(w0)
    s = math.sin(w0)
    alpha = (s / 2.0) * math.sqrt(max(1e-6, (a_amp + 1.0 / a_amp) * (1.0 / max(0.2, slope) - 1.0) + 2.0))
    beta = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * c + beta)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * c)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * c - beta)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * c + beta
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * c)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * c - beta
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def rbj_lowpass_sos(freq_hz: float, q: float, sr: int) -> np.ndarray:
    f0 = float(np.clip(freq_hz, 30.0, 0.46 * sr))
    w0 = 2.0 * math.pi * f0 / sr
    c = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.25, q))
    b0 = (1.0 - c) * 0.5
    b1 = 1.0 - c
    b2 = (1.0 - c) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * c
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def rbj_highpass_sos(freq_hz: float, q: float, sr: int) -> np.ndarray:
    f0 = float(np.clip(freq_hz, 16.0, 0.46 * sr))
    w0 = 2.0 * math.pi * f0 / sr
    c = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.25, q))
    b0 = (1.0 + c) * 0.5
    b1 = -(1.0 + c)
    b2 = (1.0 + c) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * c
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def rbj_bandpass_sos(freq_hz: float, q: float, sr: int) -> np.ndarray:
    f0 = float(np.clip(freq_hz, 40.0, 0.46 * sr))
    w0 = 2.0 * math.pi * f0 / sr
    c = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.25, q))
    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * c
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def design_three_band_eq_sos(
    sr: int,
    low_db: float = 0.0,
    mid_db: float = 0.0,
    high_db: float = 0.0,
) -> np.ndarray:
    """Builds a 3-section RBJ Biquad cascade (160Hz Low Shelf, 1.1kHz Bell, 5.2kHz High Shelf)."""
    s_low = rbj_low_shelf_sos(160.0, low_db, sr)
    s_mid = rbj_peaking_sos(1100.0, mid_db, 0.85, sr)
    s_high = rbj_high_shelf_sos(5200.0, high_db, sr)
    return np.vstack([s_low, s_mid, s_high])


def verify_sos_pole_stability(sos: np.ndarray) -> bool:
    """Confirms every biquad section has poles strictly inside the unit circle (`|z| < 1.0`)."""
    for row in sos:
        roots = np.roots([row[3], row[4], row[5]])
        if np.any(np.abs(roots) >= 0.999999):
            return False
    return True


def apply_three_band_eq(
    stereo: np.ndarray,
    sr: int,
    low_db: float = 0.0,
    mid_db: float = 0.0,
    high_db: float = 0.0,
) -> np.ndarray:
    if abs(low_db) < 1e-3 and abs(mid_db) < 1e-3 and abs(high_db) < 1e-3:
        return stereo
    sos = design_three_band_eq_sos(sr, low_db=low_db, mid_db=mid_db, high_db=high_db)
    from .mix_math import stereo_filter
    return stereo_filter(sos, stereo)


# ---------------------------------------------------------------------------
# 2. Kick Sidechain Ducking & Stereo Algorithmic Reverb
# ---------------------------------------------------------------------------


def build_kick_sidechain_envelope(
    total_samples: int,
    kick_onsets_samples: list[int],
    sr: int,
    duck_amount: float,
) -> np.ndarray:
    """Generates a smooth attack + musical exponential release sidechain gain curve."""
    depth = float(np.clip(duck_amount, 0.0, 1.0)) * 0.72
    if depth <= 1e-4 or not kick_onsets_samples:
        return np.ones(total_samples, dtype=np.float64)

    att_n = max(8, int(sr * 0.005))     # 5 ms fast click-free attack
    rel_n = max(64, int(sr * 0.165))    # 165 ms musical pocket recovery
    att_curve = np.linspace(0.0, 1.0, att_n, endpoint=False, dtype=np.float64)
    t_rel = np.linspace(0.0, 1.0, rel_n, dtype=np.float64)
    rel_curve = np.exp(-4.2 * t_rel)
    kernel = np.concatenate([att_curve, rel_curve])
    k_len = len(kernel)

    reduction = np.zeros(total_samples, dtype=np.float64)
    for onset in kick_onsets_samples:
        if onset < 0 or onset >= total_samples:
            continue
        end = min(total_samples, onset + k_len)
        seg_len = end - onset
        reduction[onset:end] = np.maximum(reduction[onset:end], depth * kernel[:seg_len])

    return 1.0 - reduction


def apply_sidechain_ducking(
    stereo: np.ndarray,
    kick_onsets_samples: list[int],
    sr: int,
    duck_amount: float,
) -> np.ndarray:
    if duck_amount <= 1e-4 or not kick_onsets_samples:
        return stereo
    env = build_kick_sidechain_envelope(stereo.shape[0], kick_onsets_samples, sr, duck_amount)
    return stereo * env[:, None]


@lru_cache(maxsize=16)
def _build_reverb_ir_pair(sr: int, room_decay_milli: int) -> tuple[np.ndarray, np.ndarray]:
    """Diffuse plate with time-varying high frequency absorption."""
    rng = np.random.default_rng(2201)
    t = np.arange(round(sr*1.14))/sr
    pair = []
    for _ in range(2):
        noise = rng.standard_normal(len(t))
        low = signal.lfilter([.38], [1,-.62], noise)
        ir = (low + .35*noise*np.exp(-t*8))*np.exp(-6*t/(room_decay_milli*.001))
        ir *= 1-np.exp(-t*190)
        pair.append(ir/np.linalg.norm(ir))
    return tuple(pair)


@lru_cache(maxsize=4)
def _room_spectrum(sr: int, decay: int, size: int):
    return tuple(fft.rfft(ir, size) for ir in _build_reverb_ir_pair(sr, decay))


def apply_stereo_reverb(
    stereo: np.ndarray,
    sr: int,
    reverb_send: float = 0.20,
    room_decay: float = 0.76,
    predelay_ms: float = 14,
) -> np.ndarray:
    """Convolve a damped stereo plate after the adjustable dry onset."""
    dynamic = isinstance(reverb_send, np.ndarray)
    send = 1. if dynamic else float(np.clip(reverb_send, 0.0, 1.0))
    if send <= 1e-3 or stereo.shape[0] < 64:
        return stereo

    n_len = stereo.shape[0]
    mono_in = 0.5 * (stereo[:, 0] + stereo[:, 1])
    if dynamic:
        mono_in *= reverb_send
    predelay = int(sr * predelay_ms / 1000)
    padded_in = np.pad(mono_in, (predelay, 0))[:n_len]
    hpf = rbj_highpass_sos(190.0, 0.707, sr)
    clean_in = signal.sosfilt(hpf, padded_in)

    # Overlap-add linear convolution. Both ears share the forward transform
    # and the same room response is reused across all mixer channels.
    decay = int(round(room_decay * 1000))
    tail = len(_build_reverb_ir_pair(sr, decay)[0]) - 1
    size = fft.next_fast_len(min(n_len, 3 * tail) + tail, real=True)
    kernels = _room_spectrum(sr, decay, size)
    mixed = stereo * (1.0 - 0.18 * (reverb_send[:,None] if dynamic else send))
    block = size - tail
    def convolve(pos):
        spectrum = fft.rfft(clean_in[pos:pos + block], size)
        return [fft.irfft(spectrum * kernel, size, overwrite_x=True) for kernel in kernels]

    from .mix_math import _vectors
    # Bound scratch memory on long tracks. Add overlaps in score order.
    for first in range(0, n_len, 6 * block):
        positions = range(first, min(first+6*block, n_len), block)
        parts = _vectors.map(convolve, positions) if len(positions) > 1 else map(convolve, positions)
        for pos, pair in zip(positions, parts):
            count = min(size, n_len - pos)
            for channel, wet in enumerate(pair):
                mixed[pos:pos + count, channel] += wet[:count] * (0.42 * send)
    return mixed


def pan_to_stereo_gains(pan: float) -> tuple[float, float]:
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (math.pi * 0.25)
    return float(math.cos(angle)), float(math.sin(angle))


# ---------------------------------------------------------------------------
# 3. Physical / Wavetable / FM Note & Drum Synthesis Primitives
# ---------------------------------------------------------------------------


def _adsr_envelope(
    n_samples: int,
    sr: int,
    attack_s: float,
    decay_s: float,
    sustain_level: float,
    release_s: float,
) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    att = min(n_samples, max(4, int(sr * attack_s)))
    rel = min(max(4, n_samples - att), max(8, int(sr * release_s)))
    dec = min(max(0, n_samples - att - rel), int(sr * decay_s))
    sus = max(0, n_samples - att - dec - rel)

    parts = [np.linspace(0.0, 1.0, att, endpoint=False, dtype=np.float64)]
    if dec > 0:
        parts.append(np.linspace(1.0, sustain_level, dec, endpoint=False, dtype=np.float64))
    if sus > 0:
        parts.append(np.full(sus, sustain_level, dtype=np.float64))
    if rel > 0:
        start_v = sustain_level if (dec > 0 or sus > 0) else 1.0
        parts.append(np.linspace(start_v, 0.0, rel, endpoint=True, dtype=np.float64))
    env = np.concatenate(parts)
    return env[:n_samples]


def _bandlimited_saw(freq: float, t: np.ndarray, sr: int, max_harmonics: int = 18) -> np.ndarray:
    nyq = 0.45 * sr
    out = np.zeros_like(t)
    w = 2.0 * math.pi * freq
    for h in range(1, max_harmonics + 1):
        if freq * h >= nyq:
            break
        sign = 1.0 if (h % 2 == 1) else -1.0
        out += (sign / h) * np.sin(h * w * t)
    return out * 0.62


def _modal_plucked_string(
    freq: float,
    t: np.ndarray,
    sr: int,
    *,
    pick_pos: float = 0.18,
    roll_exp: float = 1.25,
    stiffness: float = 0.00018,
    base_decay: float = 1.5,
    high_damping: float = 0.75,
    max_harmonics: int = 10,
    phase_mod: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Alias-free dispersive waveguide/modal plucked string model parameterized by pick position & stiffness."""
    sig = np.zeros_like(t)
    w = 2.0 * math.pi * freq
    for h in range(1, max_harmonics + 1):
        inharm = math.sqrt(1.0 + stiffness * (h * h))
        fh = freq * h * inharm
        if fh >= 0.45 * sr:
            break
        pick_comb = abs(math.sin(h * math.pi * pick_pos)) + 0.12
        amp = (pick_comb / (h ** roll_exp))
        decay = base_decay + high_damping * h + 0.08 * (h * h)
        sig += amp * np.sin(h * inharm * (w * t + phase_mod)) * np.exp(-t * decay)
    return sig


@lru_cache(maxsize=50)
def _synth_chord_voice(
    freq: float,
    n_samples: int,
    sr: int,
    instrument: str,
    mood_x: float,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_samples, dtype=np.float64) / sr
    w = 2.0 * math.pi * freq

    if instrument == "rhodes_ep":
        tine = np.exp(-t * 9.5) * np.sin(7.0 * w * t) * 0.45
        mod = np.exp(-t * 2.8) * np.sin(2.0 * w * t) * (0.55 + 0.45 * mood_x)
        body = np.sin(w * t + mod + tine)
        env = _adsr_envelope(n_samples, sr, 0.006, 0.35, 0.48, 0.12) * np.exp(-t * 0.85)
        pan_lfo = 0.14 * np.sin(2.0 * math.pi * 4.2 * t)
        sig = body * env
        return sig * (0.85 + pan_lfo), sig * (0.85 - pan_lfo)

    if instrument == "electric_piano":
        # 1980s DX7-style glassy crystalline FM electric piano with stereo chorus
        glass_tine = (0.65 * np.exp(-t * 14.0) * np.sin(14.0 * w * t)) if (freq * 14.0 < 0.45 * sr) else 0.0
        mod1 = np.exp(-t * 2.2) * np.sin(w * t) * (0.85 + 0.35 * mood_x)
        c_l = np.sin(w * 0.9985 * t + mod1 + glass_tine)
        c_r = np.sin(w * 1.0015 * t + mod1 + glass_tine)
        env = _adsr_envelope(n_samples, sr, 0.004, 0.38, 0.42, 0.14) * np.exp(-t * 0.75)
        return c_l * env * 0.78, c_r * env * 0.78

    if instrument == "silk_strings":
        # Symphonic bowed string section with warm wooden body resonance
        s_l = 0.45 * _bandlimited_saw(freq * 0.995, t, sr, 14) + 0.35 * _bandlimited_saw(freq * 1.002, t, sr, 14) + 0.25 * np.sin(w * t)
        s_r = 0.45 * _bandlimited_saw(freq * 1.005, t, sr, 14) + 0.35 * _bandlimited_saw(freq * 0.998, t, sr, 14) + 0.25 * np.sin(w * t)
        body_sos = np.vstack([rbj_peaking_sos(460.0, 2.5, 1.1, sr), rbj_lowpass_sos(1550.0 + 1650.0 * mood_x, 0.78, sr)])
        env = _adsr_envelope(n_samples, sr, 0.095, 0.28, 0.76, 0.20)
        return signal.sosfilt(body_sos, s_l) * env, signal.sosfilt(body_sos, s_r) * env

    if instrument == "analog_saw_pad":
        # Vintage 80s polysynth detuned saw pad with breathing filter sweep
        s_l = 0.55 * _bandlimited_saw(freq * 0.994, t, sr, 14) + 0.45 * _bandlimited_saw(freq, t, sr, 14)
        s_r = 0.55 * _bandlimited_saw(freq * 1.006, t, sr, 14) + 0.45 * _bandlimited_saw(freq, t, sr, 14)
        cutoff = 1700.0 + 2500.0 * mood_x
        lpf = rbj_lowpass_sos(cutoff, 1.05, sr)
        sweep = 0.86 + 0.14 * np.sin(2.0 * math.pi * 0.85 * t)
        env = _adsr_envelope(n_samples, sr, 0.045, 0.25, 0.72, 0.18) * sweep
        return signal.sosfilt(lpf, s_l) * env, signal.sosfilt(lpf, s_r) * env

    if instrument == "acoustic_guitar_pad":
        sig = _modal_plucked_string(freq, t, sr, pick_pos=0.14, roll_exp=1.14, stiffness=0.00022, base_decay=1.15, high_damping=0.62, max_harmonics=9)
        pick_click = 0.08 * np.exp(-t * 140.0) * np.sin(5.5 * w * t) if (freq * 5.5 < 0.45 * sr) else 0.0
        env = _adsr_envelope(n_samples, sr, 0.004, 0.26, 0.36, 0.12)
        y = (sig + pick_click) * env * 0.54
        return y * 0.94, y * 1.06

    if instrument == "clean_jazz_guitar":
        # Hollow-body archtop neck-pickup warm clean jazz comping
        sig = _modal_plucked_string(freq, t, sr, pick_pos=0.30, roll_exp=1.65, stiffness=0.00010, base_decay=1.05, high_damping=0.95, max_harmonics=6)
        warm_tube = np.tanh(sig * 1.25) * 0.62
        lpf = rbj_lowpass_sos(2350.0 + 600.0 * mood_x, 0.85, sr)
        env = _adsr_envelope(n_samples, sr, 0.005, 0.28, 0.40, 0.11)
        y = signal.sosfilt(lpf, warm_tube) * env
        return y * 1.03, y * 0.97

    if instrument == "overdrive_rock_guitar":
        # Asymmetric tube amp overdrive + 4x12 guitar speaker cabinet filtering
        str_raw = _modal_plucked_string(freq, t, sr, pick_pos=0.12, roll_exp=1.08, stiffness=0.00024, base_decay=0.65, high_damping=0.35, max_harmonics=10)
        driven = np.tanh(2.45 * str_raw + 0.22 * str_raw * np.abs(str_raw))
        cab_sos = np.vstack([
            rbj_highpass_sos(105.0, 0.75, sr),
            rbj_peaking_sos(1350.0, 2.8, 1.2, sr),
            rbj_lowpass_sos(3450.0 + 750.0 * mood_x, 0.95, sr),
        ])
        cab = signal.sosfilt(cab_sos, driven)
        env = _adsr_envelope(n_samples, sr, 0.004, 0.24, 0.58, 0.10)
        y = cab * env * 0.44
        return y * 1.08, y * 0.92

    if instrument == "hammond_jazz_organ":
        # 9-drawbar tonewheel organ + key-click transient + stereo Leslie rotary speaker
        drawbars = ((0.5, 0.45), (1.0, 0.88), (1.498, 0.42), (2.0, 0.68), (3.0, 0.34), (4.0, 0.28), (6.0, 0.14), (8.0, 0.10))
        wheel = np.zeros_like(t)
        for ratio, amp in drawbars:
            if freq * ratio < 0.44 * sr:
                wheel += amp * np.sin(ratio * w * t)
        key_click = 0.14 * np.exp(-t * 210.0) * np.sin(2.0 * math.pi * min(0.40 * sr, 2400.0) * t)
        rotor_l = 0.82 + 0.18 * np.sin(2.0 * math.pi * 5.6 * t)
        rotor_r = 0.82 - 0.18 * np.sin(2.0 * math.pi * 5.6 * t + 1.1)
        env = _adsr_envelope(n_samples, sr, 0.006, 0.08, 0.86, 0.06)
        base_sig = np.tanh((wheel * 0.34 + key_click) * 1.15) * env * 0.64
        return base_sig * rotor_l, base_sig * rotor_r

    if instrument == "synth_brass_80s":
        # 1980s Oberheim analog synth brass with pitch-blip onset & filter envelope swell
        blip_phase = -0.014 * np.exp(-t * 48.0) * w * t
        s_l = _bandlimited_saw(freq * 0.996, t, sr, 13) + 0.4 * np.sin(w * t + blip_phase)
        s_r = _bandlimited_saw(freq * 1.004, t, sr, 13) + 0.4 * np.sin(w * t + blip_phase)
        swell = 1.0 - 0.55 * np.exp(-t * 26.0)
        lpf = rbj_lowpass_sos(2100.0 + 1700.0 * mood_x, 1.25, sr)
        env = _adsr_envelope(n_samples, sr, 0.028, 0.20, 0.68, 0.12) * swell
        return signal.sosfilt(lpf, s_l) * env * 0.62, signal.sosfilt(lpf, s_r) * env * 0.62

    if instrument == "accordion_musette":
        # Wet French musette twin-reed (+11 cents) acoustic free-reed harmonics
        reed1 = _bandlimited_saw(freq, t, sr, 10)
        reed2 = _bandlimited_saw(freq * 1.0064, t, sr, 10)
        box_sos = np.vstack([rbj_peaking_sos(920.0, 3.2, 1.4, sr), rbj_lowpass_sos(2850.0, 0.85, sr)])
        reed_l = signal.sosfilt(box_sos, 0.65 * reed1 + 0.35 * reed2)
        reed_r = signal.sosfilt(box_sos, 0.35 * reed1 + 0.65 * reed2)
        env = _adsr_envelope(n_samples, sr, 0.038, 0.16, 0.78, 0.10)
        return reed_l * env * 0.58, reed_r * env * 0.58

    if instrument == "bright_piano_guitar":
        # Layered rock bright piano (L-weighted) + crisp strummed rhythm guitar (R-weighted)
        p_sig = np.zeros_like(t)
        for h, amp in ((1, 1.0), (2, 0.50), (3, 0.34), (4, 0.20), (5, 0.11)):
            if freq * h < 0.45 * sr:
                inharm = math.sqrt(1.0 + 0.00018 * (h * h))
                p_sig += amp * np.sin(h * inharm * w * t) * np.exp(-t * (0.90 + 0.42 * h))
        g_sig = _modal_plucked_string(freq, t, sr, pick_pos=0.15, roll_exp=1.18, stiffness=0.00022, base_decay=1.1, high_damping=0.55, max_harmonics=8)
        env = _adsr_envelope(n_samples, sr, 0.004, 0.28, 0.44, 0.12)
        return (0.68 * p_sig + 0.32 * g_sig) * env * 0.54, (0.35 * p_sig + 0.65 * g_sig) * env * 0.54

    # `warm_piano` and general grand piano fallback
    bright_boost = 0.85 + 0.35 * mood_x
    sig = np.zeros_like(t)
    for h, amp in ((1, 1.0), (2, 0.46), (3, 0.24 * bright_boost), (4, 0.13 * bright_boost), (5, 0.07 * bright_boost)):
        if freq * h < 0.45 * sr:
            inharm = math.sqrt(1.0 + 0.00015 * (h * h))
            sig += amp * np.sin(h * inharm * w * t) * np.exp(-t * (0.95 + 0.45 * h))
    hammer = 0.06 * np.exp(-t * 95.0) * np.sin(3.2 * w * t) if (freq * 3.2 < 0.45 * sr) else 0.0
    env = _adsr_envelope(n_samples, sr, 0.005, 0.30, 0.42, 0.12)
    y = (sig + hammer) * env * 0.56
    return y, y


@lru_cache(maxsize=64)
def _synth_bass_note(freq: float, n_samples: int, sr: int, instrument: str) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / sr
    w = 2.0 * math.pi * freq

    if instrument == "funky_bass":
        pop_mod = 2.1 * np.exp(-t * 28.0) * np.sin(2.0 * w * t)
        snap = 0.22 * np.exp(-t * 65.0) * np.sin(4.0 * w * t) if (freq * 4.0 < 0.44 * sr) else 0.0
        body = np.sin(w * t + pop_mod) + 0.35 * np.sin(2.0 * w * t) * np.exp(-t * 5.0) + snap
        env = _adsr_envelope(n_samples, sr, 0.004, 0.12, 0.62, 0.05)
        return np.tanh(body * 1.35) * env * 0.78

    if instrument == "driving_pick_bass":
        raw = 0.72 * _bandlimited_saw(freq, t, sr, 14) + 0.38 * np.sin(w * t)
        pick = 0.28 * np.exp(-t * 110.0) * np.sin(5.0 * w * t) if (freq * 5.0 < 0.44 * sr) else 0.0
        sos = np.vstack([rbj_peaking_sos(1150.0, 3.2, 1.3, sr), rbj_lowpass_sos(1650.0, 1.0, sr)])
        filt = signal.sosfilt(sos, raw + pick)
        env = _adsr_envelope(n_samples, sr, 0.003, 0.10, 0.66, 0.045)
        return np.tanh(filt * 1.50) * env * 0.80

    if instrument == "rolling_synth_bass":
        raw = 0.68 * _bandlimited_saw(freq, t, sr, 12) + 0.48 * np.sin(w * t)
        punch = 0.45 * np.exp(-t * 24.0) * _bandlimited_saw(freq * 2.0, t, sr, 8) if (freq * 2.0 < 0.44 * sr) else 0.0
        filt = signal.sosfilt(rbj_lowpass_sos(880.0, 1.35, sr), raw + punch)
        env = _adsr_envelope(n_samples, sr, 0.004, 0.10, 0.68, 0.045)
        return np.tanh(filt * 1.45) * env * 0.80

    if instrument == "fretless_mwah_bass":
        # Blooming nasal 'mwah' resonance characteristic of fretless fingerboard sustain
        vib = 0.004 * np.sin(2.0 * math.pi * 4.8 * t) * np.clip((t - 0.08) / 0.12, 0.0, 1.0)
        phase = np.cumsum(np.full(n_samples, freq / sr, dtype=np.float64) * (1.0 + vib)) * 2.0 * math.pi
        core = 0.70 * np.sin(phase) + 0.38 * np.sin(2.0 * phase) + 0.24 * np.sin(3.0 * phase)
        mwah_bloom = np.sin(math.pi * np.clip(t / 0.24, 0.0, 1.0)) ** 1.3
        mwah_band = signal.sosfilt(rbj_bandpass_sos(680.0, 2.4, sr), _bandlimited_saw(freq, t, sr, 10)) * mwah_bloom
        env = _adsr_envelope(n_samples, sr, 0.014, 0.18, 0.72, 0.08)
        return np.tanh((core * 0.75 + mwah_band * 0.65) * 1.25) * env * 0.76

    if instrument == "warm_upright_bass":
        wood_pluck = _modal_plucked_string(freq, t, sr, pick_pos=0.26, roll_exp=1.55, stiffness=0.00008, base_decay=2.1, high_damping=1.2, max_harmonics=6)
        body_res = signal.sosfilt(rbj_peaking_sos(185.0, 3.0, 1.2, sr), wood_pluck)
        env = _adsr_envelope(n_samples, sr, 0.007, 0.20, 0.56, 0.07)
        return np.tanh(body_res * 1.18) * env * 0.74

    if instrument == "deep_cello_pulse":
        # Bowed low cello with rosiny saw overtones and slow bow attack (distinct from upright pluck)
        bow = 0.58 * _bandlimited_saw(freq, t, sr, 12) + 0.52 * np.sin(w * t)
        cello_sos = np.vstack([rbj_peaking_sos(240.0, 2.6, 1.1, sr), rbj_lowpass_sos(920.0, 0.85, sr)])
        filt = signal.sosfilt(cello_sos, bow)
        env = _adsr_envelope(n_samples, sr, 0.042, 0.18, 0.78, 0.09)
        return filt * env * 0.74

    if instrument == "glide_808_bass":
        # Pitched kick-sub drop (2.3x -> 1.0x over 30ms) + saturated sub sustain
        f_inst = freq * (1.0 + 1.30 * np.exp(-t / 0.022))
        phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
        raw = np.sin(phase) + 0.22 * np.sin(2.0 * phase) * np.exp(-t * 3.5)
        env = _adsr_envelope(n_samples, sr, 0.003, 0.16, 0.76, 0.07)
        return np.tanh(raw * 1.55) * env * 0.82

    if instrument == "reese_neuro_bass":
        # Oppositely detuned dual saw low-mid movement + solid mono sub-fundamental
        det_a = _bandlimited_saw(freq * 0.991, t, sr, 12)
        det_b = _bandlimited_saw(freq * 1.009, t, sr, 12)
        mid = signal.sosfilt(rbj_lowpass_sos(620.0, 1.15, sr), 0.5 * (det_a + det_b))
        sub = 0.65 * np.sin(w * t)
        env = _adsr_envelope(n_samples, sr, 0.012, 0.14, 0.78, 0.06)
        return np.tanh((sub + mid * 0.75) * 1.35) * env * 0.78

    if instrument == "acid_303_bass":
        # Squelchy resonant TB-303 diode-ladder style accent bass
        saw = _bandlimited_saw(freq, t, sr, 14)
        hi_res = signal.sosfilt(rbj_bandpass_sos(min(0.42 * sr, freq * 5.2), 3.6, sr), saw) * np.exp(-t * 14.0)
        lo_body = signal.sosfilt(rbj_lowpass_sos(min(0.42 * sr, freq * 2.8 + 180.0), 1.8, sr), saw)
        env = _adsr_envelope(n_samples, sr, 0.003, 0.12, 0.58, 0.05)
        return np.tanh((lo_body * 0.85 + hi_res * 1.25) * 1.55) * env * 0.76

    # `smooth_sub_bass` default
    raw = np.sin(w * t) + 0.25 * np.sin(2.0 * w * t) * np.exp(-t * 4.0)
    env = _adsr_envelope(n_samples, sr, 0.008, 0.14, 0.74, 0.06)
    return np.tanh(raw * 1.25) * env * 0.78


@lru_cache(maxsize=56)
def _synth_arp_or_lead_note(
    freq: float,
    n_samples: int,
    sr: int,
    instrument: str,
    is_lead: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_samples, dtype=np.float64) / sr
    w = 2.0 * math.pi * freq

    if is_lead:
        rng = np.random.default_rng(int(round(freq * 100)) % 999983 + 17)
        if instrument == "alto_sax_lead":
            vib = 0.013 * np.sin(2.0 * math.pi * 5.3 * t) * np.clip((t - 0.10) / 0.14, 0.0, 1.0)
            scoop = -0.018 * np.exp(-t / 0.032)
            ph = 2.0 * math.pi * np.cumsum(np.full(n_samples, freq / sr) * (1.0 + vib + scoop))
            reed = np.tanh(1.85 * np.sin(ph) + 0.55 * np.cos(2.0 * ph) + 0.28) - 0.22
            breath = signal.sosfilt(rbj_bandpass_sos(1900.0, 1.2, sr), rng.standard_normal(n_samples)) * 0.06 * np.exp(-t * 8.0)
            sax_sos = np.vstack([
                rbj_peaking_sos(1140.0, 4.2, 1.5, sr),
                rbj_peaking_sos(2380.0, 2.8, 1.6, sr),
                rbj_lowpass_sos(4200.0, 0.85, sr),
            ])
            y = signal.sosfilt(sax_sos, reed + breath) * _adsr_envelope(n_samples, sr, 0.022, 0.12, 0.78, 0.09) * 0.56
            return y * 0.96, y * 1.04

        if instrument == "violin_solo":
            vib = 0.012 * np.sin(2.0 * math.pi * 5.8 * t) * np.clip((t - 0.08) / 0.12, 0.0, 1.0)
            f_t = freq * (1.0 + vib)
            ph = 2.0 * math.pi * np.cumsum(f_t) / sr
            bow_raw = np.zeros_like(t)
            for h in range(1, 11):
                if freq * h < 0.44 * sr:
                    bow_raw += (1.0 / h) * np.sin(h * ph)
            rosin = signal.sosfilt(rbj_bandpass_sos(3100.0, 1.8, sr), rng.standard_normal(n_samples)) * 0.05 * np.exp(-t * 14.0)
            body_sos = np.vstack([
                rbj_peaking_sos(520.0, 3.6, 1.4, sr),
                rbj_peaking_sos(2550.0, 3.0, 1.5, sr),
                rbj_lowpass_sos(4800.0, 0.8, sr),
            ])
            y = signal.sosfilt(body_sos, bow_raw * 0.55 + rosin) * _adsr_envelope(n_samples, sr, 0.045, 0.14, 0.80, 0.10) * 0.58
            return y * 1.04, y * 0.96

        if instrument == "erhu_lead":
            # Traditional 55ms upward scoop (-45 cents) + silk-skin nasal resonator + deep vibrato
            vib = 0.016 * np.sin(2.0 * math.pi * 6.0 * t) * np.clip((t - 0.09) / 0.12, 0.0, 1.0)
            slide = -0.026 * np.exp(-t / 0.042)
            ph = 2.0 * math.pi * np.cumsum(np.full(n_samples, freq / sr) * (1.0 + slide + vib))
            silk = np.zeros_like(t)
            for h in range(1, 10):
                if freq * h < 0.44 * sr:
                    silk += (1.0 / (h ** 0.92)) * np.sin(h * ph)
            erhu_sos = np.vstack([
                rbj_highpass_sos(240.0, 0.75, sr),
                rbj_peaking_sos(1080.0, 5.5, 2.0, sr),
                rbj_peaking_sos(2850.0, 4.0, 1.8, sr),
                rbj_lowpass_sos(4600.0, 0.9, sr),
            ])
            y = signal.sosfilt(erhu_sos, silk * 0.45) * _adsr_envelope(n_samples, sr, 0.038, 0.14, 0.78, 0.10) * 0.54
            return y * 0.97, y * 1.03

        if instrument in ("dizi_bamboo_flute", "intimate_folk"):
            is_dizi = instrument == "dizi_bamboo_flute"
            vib = 0.010 * np.sin(2.0 * math.pi * 5.5 * t) * np.clip((t - 0.08) / 0.10, 0.0, 1.0)
            ph = 2.0 * math.pi * np.cumsum(np.full(n_samples, freq / sr) * (1.0 + vib))
            chiff = signal.sosfilt(rbj_bandpass_sos(2600.0, 1.5, sr), rng.standard_normal(n_samples)) * (0.14 if is_dizi else 0.10) * np.exp(-t * 28.0)
            dimo = (0.18 * np.sin(4.0 * ph) + 0.11 * np.sin(5.0 * ph)) if (is_dizi and freq * 5.0 < 0.44 * sr) else 0.0
            tube = 0.78 * np.sin(ph) + 0.28 * np.sin(2.0 * ph) + 0.14 * np.sin(3.0 * ph) + dimo + chiff
            y = tube * _adsr_envelope(n_samples, sr, 0.018, 0.10, 0.76, 0.08) * 0.55
            return y * 0.96, y * 1.04

        if instrument == "muted_trumpet_lead":
            vib = 0.009 * np.sin(2.0 * math.pi * 5.4 * t) * np.clip((t - 0.10) / 0.12, 0.0, 1.0)
            ph = 2.0 * math.pi * np.cumsum(np.full(n_samples, freq / sr) * (1.0 + vib))
            buzz = np.sin(ph + 1.45 * np.sin(ph) + 0.55 * np.sin(2.0 * ph))
            harmon_sos = np.vstack([
                rbj_highpass_sos(480.0, 0.9, sr),
                rbj_bandpass_sos(1720.0, 2.1, sr),
                rbj_peaking_sos(2950.0, 4.5, 2.2, sr),
            ])
            y = signal.sosfilt(harmon_sos, buzz) * _adsr_envelope(n_samples, sr, 0.012, 0.12, 0.72, 0.07) * 0.85
            return y * 1.04, y * 0.96

        if instrument == "ethereal_choir":
            c_l = 0.5 * _bandlimited_saw(freq * 0.996, t, sr, 10) + 0.5 * np.sin(w * t)
            c_r = 0.5 * _bandlimited_saw(freq * 1.004, t, sr, 10) + 0.5 * np.sin(w * t)
            choir_sos = np.vstack([
                rbj_peaking_sos(720.0, 4.5, 2.0, sr),
                rbj_peaking_sos(1240.0, 3.2, 2.0, sr),
                rbj_lowpass_sos(2900.0, 0.8, sr),
            ])
            env = _adsr_envelope(n_samples, sr, 0.070, 0.18, 0.82, 0.14)
            return signal.sosfilt(choir_sos, c_l) * env * 0.54, signal.sosfilt(choir_sos, c_r) * env * 0.54

        if instrument == "clear_energetic":
            # Cutting J-Rock pulse-saw hybrid lead
            vib = 0.008 * np.sin(2.0 * math.pi * 5.6 * t) * np.clip((t - 0.08) / 0.10, 0.0, 1.0)
            ph = 2.0 * math.pi * np.cumsum(np.full(n_samples, freq / sr) * (1.0 + vib))
            sq = np.tanh(2.4 * (np.sin(ph) + 0.35 * np.sin(2.0 * ph) + 0.22 * np.sin(3.0 * ph)))
            y = signal.sosfilt(rbj_lowpass_sos(3800.0, 1.05, sr), sq) * _adsr_envelope(n_samples, sr, 0.006, 0.10, 0.76, 0.06) * 0.52
            return y * 1.04, y * 0.96

        if instrument == "dreamy_synthpop":
            s_l = 0.55 * _bandlimited_saw(freq * 0.997, t, sr, 10) + 0.45 * np.sin(w * 1.002 * t)
            s_r = 0.55 * _bandlimited_saw(freq * 1.003, t, sr, 10) + 0.45 * np.sin(w * 0.998 * t)
            lpf = rbj_lowpass_sos(2650.0, 1.15, sr)
            env = _adsr_envelope(n_samples, sr, 0.020, 0.14, 0.74, 0.11)
            return signal.sosfilt(lpf, s_l) * env * 0.58, signal.sosfilt(lpf, s_r) * env * 0.58

        if instrument == "warm_rnb":
            glide = -0.017 * np.exp(-t / 0.028)
            vib = 0.010 * np.sin(2.0 * math.pi * 5.0 * t) * np.clip((t - 0.10) / 0.12, 0.0, 1.0)
            ph = 2.0 * math.pi * np.cumsum(np.full(n_samples, freq / sr) * (1.0 + glide + vib))
            raw = 0.75 * np.sin(ph) + 0.32 * np.sin(2.0 * ph) + 0.15 * np.sin(3.0 * ph)
            rnb_sos = np.vstack([rbj_peaking_sos(580.0, 3.0, 1.4, sr), rbj_lowpass_sos(3100.0, 0.85, sr)])
            y = signal.sosfilt(rnb_sos, raw) * _adsr_envelope(n_samples, sr, 0.016, 0.12, 0.76, 0.08) * 0.56
            return y, y

        # `airy_pop` default vocal-formant lead
        vib = 0.011 * np.sin(2.0 * math.pi * 5.2 * t) * np.clip((t - 0.09) / 0.12, 0.0, 1.0)
        inst_phase = np.cumsum(np.full(n_samples, freq / sr, dtype=np.float64) * (1.0 + vib)) * 2.0 * math.pi
        breath = signal.sosfilt(rbj_highpass_sos(3400.0, 0.8, sr), rng.standard_normal(n_samples)) * 0.03 * np.exp(-t * 10.0)
        raw = 0.72 * np.sin(inst_phase) + 0.26 * np.sin(2.0 * inst_phase) + 0.11 * np.sin(3.0 * inst_phase) + breath
        env = _adsr_envelope(n_samples, sr, 0.015, 0.12, 0.74, 0.08)
        y = raw * env * 0.58
        return y, y

    # ---------------- Non-lead Arp / Pluck / Mallet / Synth Color ----------------

    if instrument == "brass_bell_arp":
        mod = 1.35 * np.exp(-t * 8.5) * np.sin(3.5 * w * t) + 0.55 * np.exp(-t * 4.5) * np.sin(2.0 * w * t)
        sig = np.sin(w * t + mod) * np.exp(-t * 3.4)
        env = _adsr_envelope(n_samples, sr, 0.004, 0.16, 0.30, 0.08)
        y = sig * env * 0.56
        return y * 0.92, y * 1.08

    if instrument == "celesta_harp_arp":
        chime = (0.45 * np.sin(4.0 * w * t) * np.exp(-t * 11.0)) if (freq * 4.0 < 0.45 * sr) else 0.0
        harp = _modal_plucked_string(freq, t, sr, pick_pos=0.25, roll_exp=1.6, stiffness=0.00012, base_decay=2.0, high_damping=0.9, max_harmonics=6)
        env = _adsr_envelope(n_samples, sr, 0.003, 0.18, 0.32, 0.09)
        y = (0.58 * harp + chime) * env * 0.56
        return y * 0.93, y * 1.07

    if instrument == "sparkle_bell_arp":
        # Jazz vibraphone metallic bar (1 : 4 : 10 modes) with motor tremolo
        m4 = (0.36 * np.sin(4.0 * w * t) * np.exp(-t * 9.0)) if (freq * 4.0 < 0.45 * sr) else 0.0
        m10 = (0.14 * np.sin(9.9 * w * t) * np.exp(-t * 28.0)) if (freq * 9.9 < 0.45 * sr) else 0.0
        trem = 0.80 + 0.20 * np.sin(2.0 * math.pi * 5.8 * t)
        bar = (np.sin(w * t) * np.exp(-t * 2.4) + m4 + m10) * trem
        env = _adsr_envelope(n_samples, sr, 0.004, 0.20, 0.36, 0.10)
        y = bar * env * 0.56
        return y * 0.90, y * 1.10

    if instrument == "cyber_pulse_arp":
        sq = np.sign(np.sin(w * t) + 0.28) * 0.5
        filt = signal.sosfilt(rbj_lowpass_sos(min(0.42 * sr, freq * 5.5), 1.25, sr), sq)
        env = _adsr_envelope(n_samples, sr, 0.003, 0.10, 0.42, 0.05)
        y = filt * env * 0.58
        return y * 1.05, y * 0.95

    if instrument == "supersaw_trance_arp":
        s_l = 0.45 * _bandlimited_saw(freq * 0.989, t, sr, 12) + 0.35 * _bandlimited_saw(freq * 0.996, t, sr, 12) + 0.30 * _bandlimited_saw(freq, t, sr, 12)
        s_r = 0.45 * _bandlimited_saw(freq * 1.011, t, sr, 12) + 0.35 * _bandlimited_saw(freq * 1.004, t, sr, 12) + 0.30 * _bandlimited_saw(freq, t, sr, 12)
        lpf = rbj_lowpass_sos(min(0.43 * sr, freq * 6.5 + 900.0), 1.05, sr)
        env = _adsr_envelope(n_samples, sr, 0.004, 0.14, 0.38, 0.07)
        return signal.sosfilt(lpf, s_l) * env * 0.54, signal.sosfilt(lpf, s_r) * env * 0.54

    if instrument == "silk_pluck":
        # Chinese Guzheng: crisp fingernail pluck near bridge + characteristic left-hand micro-bend shimmer
        bend = 0.016 * np.sin(math.pi * np.clip((t - 0.025) / 0.18, 0.0, 1.0)) * w * t * 0.12
        gz = _modal_plucked_string(freq, t, sr, pick_pos=0.11, roll_exp=1.06, stiffness=0.00032, base_decay=1.65, high_damping=0.52, max_harmonics=11, phase_mod=bend)
        nail = (0.12 * np.exp(-t * 160.0) * np.sin(6.2 * w * t)) if (freq * 6.2 < 0.45 * sr) else 0.0
        env = _adsr_envelope(n_samples, sr, 0.002, 0.16, 0.28, 0.08)
        y = (gz + nail) * env * 0.54
        return y * 0.94, y * 1.06

    if instrument == "pipa_jade_pluck":
        # Chinese Pipa: sharp plectrum transient + pear-shaped hardwood cavity resonance
        pipa = _modal_plucked_string(freq, t, sr, pick_pos=0.09, roll_exp=0.98, stiffness=0.00036, base_decay=2.6, high_damping=0.68, max_harmonics=12)
        snap = (0.18 * np.exp(-t * 220.0) * np.sin(7.5 * w * t)) if (freq * 7.5 < 0.45 * sr) else 0.0
        wood_sos = np.vstack([rbj_peaking_sos(680.0, 3.6, 1.5, sr), rbj_peaking_sos(2350.0, 3.2, 1.6, sr)])
        y = signal.sosfilt(wood_sos, pipa + snap) * _adsr_envelope(n_samples, sr, 0.002, 0.12, 0.20, 0.06) * 0.52
        return y * 1.05, y * 0.95

    if instrument == "koto_sakura_pluck":
        # Japanese 13-string Koto: ivory tsume attack + taut silk initial pitch-press inflection
        press = 0.022 * np.exp(-t / 0.032) * w * t * 0.15
        koto = _modal_plucked_string(freq, t, sr, pick_pos=0.13, roll_exp=1.15, stiffness=0.00025, base_decay=2.1, high_damping=0.65, max_harmonics=10, phase_mod=press)
        body = signal.sosfilt(rbj_peaking_sos(430.0, 3.0, 1.3, sr), koto)
        y = body * _adsr_envelope(n_samples, sr, 0.002, 0.15, 0.24, 0.07) * 0.55
        return y * 0.95, y * 1.05

    if instrument == "kalimba_thumb_arp":
        tine = (0.34 * np.sin(5.4 * w * t) * np.exp(-t * 32.0)) if (freq * 5.4 < 0.45 * sr) else 0.0
        box = np.sin(w * t) * np.exp(-t * 2.8) + 0.16 * np.sin(2.0 * w * t) * np.exp(-t * 7.5)
        y = (box + tine) * _adsr_envelope(n_samples, sr, 0.002, 0.16, 0.28, 0.08) * 0.60
        return y * 0.96, y * 1.04

    if instrument == "marimba_wood_arp":
        m4 = (0.38 * np.sin(4.0 * w * t) * np.exp(-t * 18.0)) if (freq * 4.0 < 0.45 * sr) else 0.0
        wood = np.sin(w * t) * np.exp(-t * 5.2) + m4
        y = wood * _adsr_envelope(n_samples, sr, 0.005, 0.11, 0.16, 0.05) * 0.64
        return y * 1.04, y * 0.96

    if instrument == "pizzicato_strings_arp":
        pizz = _modal_plucked_string(freq, t, sr, pick_pos=0.24, roll_exp=1.45, stiffness=0.00014, base_decay=6.5, high_damping=1.8, max_harmonics=7)
        body = signal.sosfilt(rbj_peaking_sos(510.0, 3.2, 1.3, sr), pizz)
        y = body * _adsr_envelope(n_samples, sr, 0.003, 0.08, 0.08, 0.04) * 0.68
        return y * 0.93, y * 1.07

    if instrument == "chiptune_8bit_arp":
        # Authentic quantized 4-bit stepped 25% duty-cycle NES pulse waveform
        duty = np.where((t * freq) % 1.0 < 0.25, 1.0, -1.0)
        quant = np.round(duty * 7.0) / 7.0
        filt = signal.sosfilt(rbj_lowpass_sos(min(0.44 * sr, 6800.0), 0.75, sr), quant)
        env = _adsr_envelope(n_samples, sr, 0.002, 0.09, 0.36, 0.04)
        y = filt * env * 0.42
        return y, y

    # `fingerstyle_pluck` warm nylon-string acoustic guitar default
    nylon = _modal_plucked_string(freq, t, sr, pick_pos=0.28, roll_exp=1.48, stiffness=0.00006, base_decay=1.85, high_damping=0.95, max_harmonics=7)
    env = _adsr_envelope(n_samples, sr, 0.004, 0.16, 0.26, 0.07)
    y = nylon * env * 0.58
    return y * 0.96, y * 1.04


@lru_cache(maxsize=6)
def _build_drum_one_shots(sr: int, kit_name: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(19840808 + sum(ord(c) for c in (kit_name or "")))
    is_gated = kit_name == "gated_80s_drums"
    is_soft = kit_name == "soft_brush_kit"
    is_cinematic = kit_name == "cinematic_toms"
    is_rock = kit_name == "tight_rock_kit"
    is_rnb = kit_name == "rnb_pocket"
    is_808 = kit_name == "tr808_trap_kit"
    is_chip = kit_name == "chiptune_arcade_kit"

    if is_chip:
        # Authentic 8-Bit NES/Arcade triangle pitch-drop & LFSR stepped noise percussion
        def _lfsr_noise(n: int, hold: int) -> np.ndarray:
            raw = np.sign(rng.standard_normal(max(1, n // max(1, hold) + 2)))
            return np.repeat(raw, max(1, hold))[:n]

        nk = int(sr * 0.16)
        tk = np.arange(nk, dtype=np.float64) / sr
        pk = 2.0 * math.pi * np.cumsum(48.0 + 190.0 * np.exp(-tk / 0.020)) / sr
        kick = (2.0 / math.pi) * np.arcsin(np.sin(pk)) * np.exp(-tk / 0.095) * 0.82

        ns = int(sr * 0.16)
        ts = np.arange(ns, dtype=np.float64) / sr
        snare = (0.35 * np.sign(np.sin(2.0 * math.pi * 175.0 * ts)) * np.exp(-ts / 0.035) + 0.55 * _lfsr_noise(ns, max(1, sr // 9000)) * np.exp(-ts / 0.065)) * 0.65

        chh = _lfsr_noise(int(sr * 0.045), max(1, sr // 14000)) * np.exp(-np.arange(int(sr * 0.045)) / (sr * 0.015)) * 0.34
        ohh = _lfsr_noise(int(sr * 0.18), max(1, sr // 12000)) * np.exp(-np.arange(int(sr * 0.18)) / (sr * 0.065)) * 0.38
        clap = _lfsr_noise(int(sr * 0.12), max(1, sr // 7000)) * np.exp(-np.arange(int(sr * 0.12)) / (sr * 0.042)) * 0.42

        nt = int(sr * 0.18)
        tt = np.arange(nt, dtype=np.float64) / sr
        pt = 2.0 * math.pi * np.cumsum(92.0 + 95.0 * np.exp(-tt / 0.035)) / sr
        tom = (2.0 / math.pi) * np.arcsin(np.sin(pt)) * np.exp(-tt / 0.11) * 0.72

        nr = int(sr * 0.04)
        tr_t = np.arange(nr, dtype=np.float64) / sr
        rim = np.sign(np.sin(2.0 * math.pi * 880.0 * tr_t)) * np.exp(-tr_t / 0.014) * 0.42

        ncr = int(sr * 0.42)
        tcr = np.arange(ncr, dtype=np.float64) / sr
        crash = _lfsr_noise(ncr, max(1, sr // 11000)) * np.exp(-tcr / 0.16) * 0.40
        return {"kick": kick, "snare": snare, "chh": chh, "ohh": ohh, "clap": clap, "tom": tom, "rim": rim, "crash": crash}

    # 1. Kick (tailored per acoustic/electronic kit)
    kick_dur = 0.42 if (is_808 or is_cinematic) else (0.22 if is_rnb else 0.25)
    n_k = int(sr * kick_dur)
    tk = np.arange(n_k, dtype=np.float64) / sr
    base_f = 38.0 if is_808 else (42.0 if is_cinematic else (50.0 if is_rock else 46.0))
    sweep_f = 155.0 if is_rock else (85.0 if is_soft else (105.0 if is_rnb else 128.0))
    f_inst = base_f + sweep_f * np.exp(-tk / (0.018 if is_rock else 0.026))
    phase_k = 2.0 * math.pi * np.cumsum(f_inst) / sr
    click_hz = 2200.0 if is_rock else (950.0 if is_cinematic else 1400.0)
    click_amp = 0.38 if is_rock else (0.14 if is_soft else 0.26)
    click = click_amp * np.exp(-tk / 0.0035) * np.sin(2.0 * math.pi * min(0.42 * sr, click_hz) * tk)
    decay_k = 0.24 if is_808 else (0.20 if is_cinematic else (0.095 if is_rnb else 0.115))
    drive_k = 1.15 if is_soft else (1.70 if is_808 else 1.52)
    amp_k = 0.68 if is_soft else (0.90 if (is_808 or is_cinematic) else 0.86)
    kick = np.tanh((np.sin(phase_k) * np.exp(-tk / decay_k) + click) * drive_k) * amp_k

    # 2. Snare (distinct shell tuning & gated/brush/rock/808/pocket snare wires)
    snare_dur = 0.30 if is_gated else (0.24 if is_cinematic else (0.16 if is_rnb else 0.21))
    n_s = int(sr * snare_dur)
    ts = np.arange(n_s, dtype=np.float64) / sr
    shell_hz = 112.0 if is_cinematic else (182.0 if is_rock else (168.0 if is_808 else 142.0))
    tone = np.sin(2.0 * math.pi * (shell_hz + 65.0 * np.exp(-ts / 0.016)) * ts) * np.exp(-ts / (0.085 if is_cinematic else 0.062))
    wire_bp = 3100.0 if is_808 else (2650.0 if is_soft else (1650.0 if is_cinematic else 2150.0))
    noise_s = signal.sosfilt(rbj_bandpass_sos(wire_bp, 0.78, sr), rng.standard_normal(n_s))
    if is_gated:
        snare_env = np.clip(1.28 - (ts / 0.25) ** 2.4, 0.0, 1.0)
    else:
        snare_tau = 0.11 if is_soft else (0.052 if is_rnb else 0.074)
        snare_env = np.exp(-ts / snare_tau)
    wire_gain = 0.35 if is_soft else (0.50 if is_cinematic else 0.64)
    snare = (0.48 * tone + wire_gain * noise_s * snare_env) * (0.56 if is_soft else 0.78)

    # 3. Metallic Hi-Hats (`chh` & `ohh`)
    hat_hp = 7800.0 if is_808 else (5400.0 if is_soft else 6300.0)

    def _hat(dur_s: float, decay_tau: float, amp: float) -> np.ndarray:
        nh = int(sr * dur_s)
        th = np.arange(nh, dtype=np.float64) / sr
        ratios = (317.0, 461.0, 683.0, 947.0, 1321.0)
        metal = sum(np.sign(np.sin(2.0 * math.pi * min(0.43 * sr, f) * th)) for f in ratios) * 0.11
        air = rng.standard_normal(nh) * 0.66
        hp = signal.sosfilt(rbj_highpass_sos(hat_hp, 0.82, sr), metal + air)
        return hp * np.exp(-th / decay_tau) * amp

    chh = _hat(0.065, 0.015 if is_rnb else 0.019, 0.28 if is_soft else 0.41)
    ohh = _hat(0.280, 0.095, 0.32 if is_soft else 0.46)

    # 4. Handclap (~170ms multi-burst)
    n_c = int(sr * 0.17)
    tc = np.arange(n_c, dtype=np.float64) / sr
    burst = (
        np.exp(-np.maximum(0.0, tc) / 0.006) * (tc >= 0.0)
        + 0.85 * np.exp(-np.maximum(0.0, tc - 0.011) / 0.006) * (tc >= 0.011)
        + 0.80 * np.exp(-np.maximum(0.0, tc - 0.022) / 0.008) * (tc >= 0.022)
        + 0.55 * np.exp(-np.maximum(0.0, tc - 0.024) / 0.068) * (tc >= 0.024)
    )
    clap_noise = signal.sosfilt(rbj_bandpass_sos(1650.0, 0.9, sr), rng.standard_normal(n_c))
    clap = clap_noise * burst * (0.36 if is_soft else 0.48)

    # 5. Tom (floor/taiko tom for cinematic_toms, synth tom for 80s/linn, maple rack tom for rock/brush)
    tom_dur = 0.36 if is_cinematic else 0.24
    n_t = int(sr * tom_dur)
    tt = np.arange(n_t, dtype=np.float64) / sr
    tom_f0 = 74.0 if is_cinematic else (108.0 if (is_gated or kit_name == "retro_linn") else 118.0)
    tom_sweep = 62.0 if is_cinematic else (110.0 if is_gated else 72.0)
    tom_ph = 2.0 * math.pi * np.cumsum(tom_f0 + tom_sweep * np.exp(-tt / 0.032)) / sr
    tom_thud = signal.sosfilt(rbj_bandpass_sos(420.0, 1.1, sr), rng.standard_normal(n_t)) * 0.16 * np.exp(-tt / 0.025)
    tom = np.tanh((np.sin(tom_ph) * np.exp(-tt / (0.19 if is_cinematic else 0.12)) + tom_thud) * 1.30) * 0.76

    # 6. Rimshot / Woodblock / Cowbell-style Groove Accent
    n_r = int(sr * 0.075)
    tr_t = np.arange(n_r, dtype=np.float64) / sr
    if is_808:
        # Classic 808 dual-square cowbell/clav accent (540Hz + 800Hz)
        rim_body = 0.5 * np.sign(np.sin(2.0 * math.pi * 540.0 * tr_t)) + 0.5 * np.sign(np.sin(2.0 * math.pi * 800.0 * tr_t))
        rim = signal.sosfilt(rbj_bandpass_sos(720.0, 1.8, sr), rim_body) * np.exp(-tr_t / 0.038) * 0.52
    else:
        rim_tone = np.sin(2.0 * math.pi * 490.0 * tr_t) + 0.65 * np.sin(2.0 * math.pi * 1280.0 * tr_t)
        rim_click = signal.sosfilt(rbj_bandpass_sos(2300.0, 1.6, sr), rng.standard_normal(n_r)) * 0.55
        rim = (rim_tone * np.exp(-tr_t / 0.016) + rim_click * np.exp(-tr_t / 0.012)) * 0.48

    # 7. Crash / Shimmer Ride Cymbal (~620ms)
    n_cr = int(sr * 0.62)
    tcr = np.arange(n_cr, dtype=np.float64) / sr
    cym_freqs = (347.0, 521.0, 769.0, 1103.0, 1597.0, 2281.0)
    cym_metal = sum(np.sign(np.sin(2.0 * math.pi * min(0.43 * sr, f) * tcr)) for f in cym_freqs) * 0.09
    cym_air = rng.standard_normal(n_cr) * 0.62
    cym_sos = np.vstack([rbj_highpass_sos(4200.0 if not is_soft else 3400.0, 0.75, sr), rbj_peaking_sos(6500.0, 2.5, 1.2, sr)])
    cym_att = 1.0 - np.exp(-tcr / (0.018 if is_cinematic else 0.004))
    crash = signal.sosfilt(cym_sos, cym_metal + cym_air) * cym_att * np.exp(-tcr / (0.28 if not is_soft else 0.22)) * (0.34 if is_soft else 0.44)

    return {
        "kick": kick,
        "snare": snare,
        "chh": chh,
        "ohh": ohh,
        "clap": clap,
        "tom": tom,
        "rim": rim,
        "crash": crash,
    }


def _mix_in_mono_hit(buf: np.ndarray, start: int, hit: np.ndarray, gain_l: float, gain_r: float) -> None:
    if start >= buf.shape[0] or start + len(hit) <= 0:
        return
    src_offset = max(0, -start)
    dst_start = max(0, start)
    copy_len = min(len(hit) - src_offset, buf.shape[0] - dst_start)
    if copy_len <= 0:
        return
    seg = hit[src_offset : src_offset + copy_len]
    buf[dst_start : dst_start + copy_len, 0] += seg * gain_l
    buf[dst_start : dst_start + copy_len, 1] += seg * gain_r


def _synthesize_ambience_bed(
    n_samples: int,
    sr: int,
    texture: str,
    loop_lock_samples: int | None = None,
) -> np.ndarray:
    if texture in ("", "none") or n_samples <= 0:
        return np.zeros((n_samples, 2), dtype=np.float64)

    rng = np.random.default_rng(20261207)
    base_len = loop_lock_samples if (loop_lock_samples and loop_lock_samples > 0) else n_samples
    noise_l = rng.standard_normal(base_len)
    noise_r = rng.standard_normal(base_len)
    t = np.arange(base_len, dtype=np.float64) / sr
    dur_s = max(0.5, base_len / sr)

    if texture == "night_rain":
        bp = rbj_bandpass_sos(2400.0, 0.55, sr)
        bed_l = signal.sosfilt(bp, noise_l) * 0.014
        bed_r = signal.sosfilt(bp, noise_r) * 0.014
    elif texture == "ocean_wave":
        lp = rbj_lowpass_sos(750.0, 0.65, sr)
        cycles = max(1, int(round(dur_s * 0.14)))
        swell = 0.55 + 0.45 * np.sin(2.0 * math.pi * cycles * np.arange(base_len) / base_len)
        bed_l = signal.sosfilt(lp, noise_l) * swell * 0.018
        bed_r = signal.sosfilt(lp, noise_r) * swell * 0.018
    else:
        # `vinyl_breeze`: gentle warm tape hiss + soft coastal breeze
        bp = rbj_bandpass_sos(1400.0, 0.50, sr)
        cycles = max(1, int(round(dur_s * 0.20)))
        breeze = 0.65 + 0.35 * np.sin(2.0 * math.pi * cycles * np.arange(base_len) / base_len)
        bed_l = signal.sosfilt(bp, noise_l) * breeze * 0.010
        bed_r = signal.sosfilt(bp, noise_r) * breeze * 0.010

    bed = np.column_stack([bed_l, bed_r])
    if base_len < n_samples:
        reps = int(math.ceil(n_samples / base_len))
        bed = np.tile(bed, (reps, 1))[:n_samples]
    return bed[:n_samples]


# ---------------------------------------------------------------------------
# 4. Full Blueprint Stem & Master Renderer + Seamless Game Loop Engine
# ---------------------------------------------------------------------------


def _find_track_spec(blueprint: WishBlueprint, name: str, default_inst: str) -> TrackMixSpec:
    for t in blueprint.tracks_mix:
        if t.name == name:
            return t
    return TrackMixSpec(name=name, label=name.title(), instrument=default_inst)


def _apply_seamless_loop_fold(
    raw_buf: np.ndarray,
    loop_samples: int,
    xfade_samples: int,
    zero_cross_shift: int = 0,
) -> np.ndarray:
    """Folds spillover reverb/release tail `[L : L+M]` smoothly onto `[0 : M]` and aligns zero-crossing."""
    out = raw_buf[:loop_samples].copy()
    if raw_buf.shape[0] >= loop_samples + xfade_samples and xfade_samples > 64:
        micro_in = min(64, xfade_samples // 4)
        head_ramp = np.linspace(0.0, 1.0, micro_in, dtype=np.float64)[:, None]
        out[:micro_in] *= head_ramp
        tail_fade = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, xfade_samples, dtype=np.float64))))[:, None]
        out[:xfade_samples] += tail_fade * raw_buf[loop_samples : loop_samples + xfade_samples]

    if zero_cross_shift != 0:
        out = np.roll(out, -zero_cross_shift, axis=0)

    # Pin exact stereo zero-crossing over a 12-sample (~0.27ms) micro-collar at the quiet tail seam
    collar = min(12, len(out) // 16)
    if collar >= 4:
        fade_in_c = np.linspace(0.0, 1.0, collar, dtype=np.float64)[:, None]
        fade_out_c = np.linspace(1.0, 0.0, collar, dtype=np.float64)[:, None]
        out[:collar] *= fade_in_c
        out[-collar:] *= fade_out_c
    return out


def find_nearest_upward_zero_crossing(stereo: np.ndarray, search_window: int = 512) -> int:
    """Finds a low-energy upward zero-crossing in the pre-downbeat tail `[L - search_window : L - 16]`."""
    n = len(stereo)
    if n < 64:
        return 0
    start_search = max(1, n - max(64, search_window))
    end_search = max(start_search + 2, n - 16)
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    energy = np.abs(stereo[:, 0]) + np.abs(stereo[:, 1])

    best_idx = start_search
    best_cost = float(energy[start_search])
    for i in range(start_search + 1, end_search):
        cross_bonus = 0.0 if (mono[i - 1] <= 0.0 < mono[i]) else 0.05
        cost = float(energy[i]) + cross_bonus
        if cost < best_cost:
            best_cost = cost
            best_idx = i
    return best_idx


# Same 81-tap Kaiser FIR as 4x resample_poly. Preserve ten source samples
# of context on both sides of every block, including real inter-block peaks.
_PEAK_FIR = 4 * signal.firwin(81, .25, window=("kaiser", 5.0))


def true_peak_4x(stereo: np.ndarray) -> float:
    if not stereo.size:
        return 0.0
    accelerated = vector_peak(stereo, _PEAK_FIR)
    if accelerated is not None:
        return accelerated
    size = 131072
    def peak(pos, tile=size):
        start = max(0, pos - 10)
        end = min(len(stereo), pos + tile)
        offset = 40 + 4 * (pos - start)
        stop = offset + 4 * (end - pos)
        if stereo.ndim == 2 and stereo.shape[1] == 2 and stereo.dtype == np.float64:
            # Contiguous channel samples avoid strided FIR output; preserve
            # the exact taps, per-lane summation and block padding.
            channels = np.ascontiguousarray(stereo[start:end + 10].T)
            raw = signal.upfirdn(_PEAK_FIR, channels, up=4, axis=-1)
            samples = raw[:, offset:stop]
        else:
            raw = signal.upfirdn(_PEAK_FIR, stereo[start:end + 10], up=4, axis=0)
            samples = raw[offset:stop]
        return max(float(samples.max()), -float(samples.min()))
    bounded = bounded_peak(stereo, _PEAK_FIR, peak)
    if bounded is not None:
        return bounded
    if len(stereo) <= size:
        return peak(0)
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="peak") as pool:
        return max(pool.map(peak, range(0, len(stereo), size)))


def normalize_and_limit_master(
    stereo: np.ndarray,
    sr: int,
    target_rms_dbfs: float = -15.5,
    ceiling_dbtp: float = -1.1,
    preserve_loop_boundary: bool = False,
    *,
    reuse_input: bool = False,
    preset: str = "studio_warm",
) -> np.ndarray:
    """Applies clean bus DC block, musical RMS gain staging, soft knee saturation, and 4x True-Peak ceiling."""
    if stereo.size == 0:
        return stereo

    from .studio_fx import glue
    stereo = glue(stereo, sr, preset, reuse_input)
    if preserve_loop_boundary:
        # Periodic FFT DC removal preserves circular loop boundary C1 continuity exactly
        y = stereo - np.mean(stereo, axis=0, keepdims=True)
    else:
        dc_hpf = rbj_highpass_sos(24.0, 0.707, sr)
        y = stereo_filter(dc_hpf, stereo)

    # A private mix bus is dead after the DC filter. Reusing it keeps
    # NumPy's exact reduction order without allocating a second song.
    squares = np.square(y, out=stereo if reuse_input else None)
    rms = float(np.sqrt(np.mean(squares)) + 1e-12)
    del squares
    gain = 1.0
    if rms > 1e-6:
        current_rms_db = 20.0 * math.log10(rms)
        gain_db = float(np.clip(target_rms_dbfs - current_rms_db, -14.0, 16.0))
        gain = db_to_linear(gain_db)

    # Gentle soft-knee bus saturation above 0.65 linear (~ -3.7 dBFS) keeping dynamics intact
    knee = 0.65
    values, mask = drive(y, gain)
    over = values[mask]
    values[mask] = np.copysign(knee + (0.94 - knee) * np.tanh((np.abs(over) - knee) / (0.94 - knee)), over)

    # Measure 4x oversampled inter-sample True Peak and enforce strict ceiling
    true_peak = true_peak_4x(y) + 1e-12
    ceiling_lin = db_to_linear(ceiling_dbtp)
    if true_peak > ceiling_lin:
        y *= ceiling_lin / true_peak

    return y.astype(np.float64, copy=False)


def hybrid(bank, inst, pitch, velocity, n, sr, fallback):
    sample, _ = bank.play(inst,pitch,velocity,sr,n)
    left, right = fallback()
    t = np.arange(n)/sr
    if sample is not None:
        transient = .13*np.exp(-t*14)
        left, right = sample+left*transient, sample+right*transient
    if "piano" in inst:
        hard = velocity/127
        board = signal.lfilter([.012], [1,-.97], left)
        hammer = hard**2*np.exp(-t*65)*np.sin(2*np.pi*midi_to_hz(pitch)*3*t)*.11
        left, right = left+board+hammer, right+board+hammer
    if any(s in inst for s in ("guitar","pluck","koto","pipa")):
        impulse = np.zeros(round(sr*.006))
        impulse[[0,round(sr*.002),-1]] = [1,.16,-.09]
        pick = np.random.default_rng(int(pitch)).normal(size=n)*.04*np.exp(-t*130)*velocity/100
        left, right = (signal.lfilter(impulse,[1],x+pick) for x in (left,right))
    if any(s in inst for s in ("strings","erhu","violin","flute","sax","trumpet")):
        noise = np.random.default_rng(int(pitch)).normal(size=n)*.022*np.exp(-t*34)
        pos = np.arange(n)
        vib = .0001*sr*np.sin(2*np.pi*5.2*t)*np.clip((t-.18)*5,0,1)
        left, right = (np.interp(pos+vib,pos,x)+noise for x in (left,right))
    return left,right


def render_blueprint_stems_and_master(
    blueprint: WishBlueprint,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    prefer_edge_tts: bool = False,
    swing_ratio: float = 0.04,
    *, cache: DryCache | None = None, wide_chord_pocket: bool = False,
) -> dict[str, Any]:
    """Synthesizes white-box stems, mixes via EQ/Sidechain/Reverb/Pan, and handles Game Loop continuity."""
    sr = max(8000, int(sample_rate))
    bpm = max(48, int(blueprint.bpm))
    beats_per_bar = blueprint.beats_per_bar()
    steps_per_bar = beats_per_bar * 4
    sec_per_beat = 60.0 / bpm
    total_bars = max(1, blueprint.total_bars())
    total_beats = float(total_bars * beats_per_bar)
    loop_samples = max(256, int(round(total_beats * sec_per_beat * sr)))

    is_game_loop = bool(blueprint.game_loop_mode)
    xfade_beats = min(2.0, total_beats * 0.25) if is_game_loop else 0.0
    xfade_samples = int(round(xfade_beats * sec_per_beat * sr)) if is_game_loop else 0
    tail_pad_samples = xfade_samples if is_game_loop else int(sr * 0.35)
    render_samples = loop_samples + tail_pad_samples

    # Collect absolute-beat events across sections; natural decay spills into `[loop_samples : render_samples]`
    sections_with_offsets: list[tuple[float, SectionSpec]] = []
    beat_cursor = 0.0
    for sec in blueprint.sections:
        sections_with_offsets.append((beat_cursor, sec))
        beat_cursor += float(sec.bars * beats_per_bar)

    canonical_names = ("vocal", "chords", "bass", "drums", "arp")
    extra_specs: list[TrackMixSpec] = []
    seen_names: set[str] = set(canonical_names)
    for tr in (blueprint.tracks_mix or [])[:MAX_DYNAMIC_TRACKS]:
        tname = (tr.name or "").strip()
        if tname and tname not in seen_names and re.match(r"^[a-zA-Z0-9_-]{1,40}$", tname):
            seen_names.add(tname)
            extra_specs.append(tr)

    all_stem_names = list(canonical_names) + [tr.name for tr in extra_specs]
    restored = cache.restore(all_stem_names, render_samples) if cache else None
    if wide_chord_pocket and not restored:
        raise ValueError("Wide vocal pocket requires verified dry tracks")
    raw_stems: dict[str, np.ndarray] = restored[0] if restored else {
        name: np.zeros((render_samples, 2), dtype=np.float64)
        for name in all_stem_names
    }
    kick_onsets_samples: list[int] = restored[1] if restored else []

    chords_spec = _find_track_spec(blueprint, "chords", "rhodes_ep")
    bass_spec = _find_track_spec(blueprint, "bass", "funky_bass")
    drums_spec = _find_track_spec(blueprint, "drums", "retro_linn")
    arp_spec = _find_track_spec(blueprint, "arp", "brass_bell_arp")
    vocal_spec = _find_track_spec(blueprint, "vocal", "airy_pop")

    kit = _build_drum_one_shots(sr, drums_spec.instrument)
    aux_drum_kits: dict[str, dict[str, np.ndarray]] = {drums_spec.instrument: kit}
    for ex_tr in extra_specs:
        if ex_tr.instrument in DRUM_KIT_IDS or infer_track_role(ex_tr.name, ex_tr.role) in ("drums", "perc"):
            kit_id = ex_tr.instrument if ex_tr.instrument in DRUM_KIT_IDS else "retro_linn"
            if kit_id not in aux_drum_kits:
                aux_drum_kits[kit_id] = _build_drum_one_shots(sr, kit_id)

    max_render_beat = total_beats + xfade_beats + 0.05 if is_game_loop else total_beats + 0.5

    def _track_active_in_sec(spec: TrackMixSpec, section: SectionSpec) -> bool:
        if not spec.active_sections:
            return True
        return (section.id in spec.active_sections) or (section.kind in spec.active_sections)

    sampler = SampleEngine() if not restored else None
    drum_hits = []
    for index, (sec_offset, sec) in enumerate(sections_with_offsets):
        if restored:
            break
        report(.05 + .38 * index / len(sections_with_offsets),
               f"合成第 {index+1}/{len(sections_with_offsets)} 段")
        energy_gain = 0.72 + 0.36 * float(sec.energy)

        # 1. Drums (`kick`, `snare`, `chh`, `ohh`, `clap`, `tom`, `rim`, `crash`) + Final-Bar Transition Fill
        if _track_active_in_sec(drums_spec, sec):
            for bar_i in range(sec.bars):
                use_fill = (
                    bar_i == sec.bars - 1
                    and getattr(sec, "has_drum_fill", True)
                    and bool(getattr(sec, "drum_fill_grid", None))
                )
                active_grid = sec.drum_fill_grid if use_fill else sec.drum_grid
                for step_i in range(steps_per_bar):
                    swing_shift = (swing_ratio * 0.25) if (step_i % 2 == 1) else 0.0
                    abs_beat = sec_offset + bar_i * beats_per_bar + step_i * 0.25 + swing_shift
                    if abs_beat >= max_render_beat:
                        continue
                    s_idx = int(round(abs_beat * sec_per_beat * sr))

                    for lane in DRUM_LANES:
                        row = active_grid.get(lane, ())
                        if step_i >= len(row) or not row[step_i]:
                            continue
                        velocity = drum_velocity(lane, step_i, blueprint.time_sig, row[step_i])
                        hit, r = sampler.play(drums_spec.instrument, GM_DRUM_NOTE_MAP[lane], velocity, sr)
                        if hit is None:
                            hit = kit[lane]
                        if lane == "kick":
                            kick_onsets_samples.append(s_idx)
                        group = r["group"] if r else int(lane in ("ohh","chh"))
                        off_by = r["off_by"] if r else int(lane == "ohh")
                        choke(drum_hits, group, s_idx, sr)
                        drum_hits.append((s_idx, hit*(energy_gain*velocity/108), off_by))

        if _track_active_in_sec(chords_spec, sec):
            inst = chords_spec.instrument
            for ev in comping_events(sec, blueprint, inst):
                start_i = round((sec_offset+ev["beat"])*sec_per_beat*sr)
                n = min(render_samples-start_i, round(ev["duration"]*sec_per_beat*sr))
                if n < 32:
                    continue
                pitch, velocity = ev["pitch"], ev["velocity"]
                vl, vr = hybrid(sampler, inst, pitch, velocity, n, sr,
                                lambda: _synth_chord_voice(midi_to_hz(pitch), n, sr, inst, blueprint.mood_x))
                scale = .16*energy_gain*velocity/90
                raw_stems["chords"][start_i:start_i+n,0] += vl*scale
                raw_stems["chords"][start_i:start_i+n,1] += vr*scale

        # 3. Bass
        if _track_active_in_sec(bass_spec, sec):
            for b_note in sec.bass_notes:
                nb = sec_offset + float(b_note.get("beat", 0.0))
                if nb >= max_render_beat:
                    continue
                ndur = float(b_note.get("duration", 0.5))
                vel_g = (float(b_note.get("velocity", 92)) / 110.0) * energy_gain
                start_i = int(round(nb * sec_per_beat * sr))
                n_samp = min(render_samples - start_i, max(24, int(round(ndur * sec_per_beat * sr))))
                if n_samp <= 0:
                    continue
                pitch = int(b_note.get("pitch", 41))
                b_wave, _ = sampler.play(bass_spec.instrument, pitch, b_note.get("velocity",92), sr, n_samp)
                if b_wave is None:
                    b_wave = _synth_bass_note(midi_to_hz(pitch), n_samp, sr, bass_spec.instrument)
                else:
                    b_wave += .05*_synth_bass_note(midi_to_hz(pitch), n_samp, sr, bass_spec.instrument)
                if b_note.get("slide"):
                    pos = np.arange(n_samp)
                    b_wave = np.interp(pos - sr*.0012*np.sin(np.pi*pos/n_samp), pos, b_wave)
                _mix_in_mono_hit(raw_stems["bass"], start_i, b_wave * vel_g * 0.55, 1.0, 1.0)

        # 4. Arp
        if _track_active_in_sec(arp_spec, sec):
            for a_note in sec.arp_notes:
                ab = sec_offset + float(a_note.get("beat", 0.0))
                if ab >= max_render_beat:
                    continue
                adur = float(a_note.get("duration", 0.25))
                vel_g = (float(a_note.get("velocity", 68)) / 110.0) * energy_gain
                start_i = int(round(ab * sec_per_beat * sr))
                n_samp = min(render_samples - start_i, max(24, int(round(adur * sec_per_beat * sr))))
                if n_samp <= 0:
                    continue
                al, ar = hybrid(sampler, arp_spec.instrument, a_note.get("pitch",72), a_note.get("velocity",68),
                                n_samp, sr, lambda: _synth_arp_or_lead_note(
                    midi_to_hz(int(a_note.get("pitch", 72))),
                    n_samp,
                    sr,
                    arp_spec.instrument,
                    is_lead=False,
                ))
                raw_stems["arp"][start_i : start_i + len(al), 0] += al * vel_g * 0.42
                raw_stems["arp"][start_i : start_i + len(ar), 1] += ar * vel_g * 0.42

        # 5. Instrumental Lead fallback for sections without vocal tokens (only if no dedicated `lead_solo` track has notes)
        has_dedicated_solo = any(
            infer_track_role(t.name, t.role) == "lead_solo" and not t.mute and bool(sec.track_notes.get(t.name))
            for t in extra_specs
        )
        if (_track_active_in_sec(vocal_spec, sec)) and (not sec.lyric_tokens or blueprint.vocal_gender == "instrumental"):
            if blueprint.vocal_gender == "instrumental" or not has_dedicated_solo:
                for m_note in sec.melody_notes:
                    mb = sec_offset + float(m_note.get("beat", 0.0))
                    if mb >= max_render_beat:
                        continue
                    mdur = float(m_note.get("duration", 0.5))
                    vel_g = (float(m_note.get("velocity", 90)) / 110.0) * energy_gain
                    start_i = int(round(mb * sec_per_beat * sr))
                    n_samp = min(render_samples - start_i, max(24, int(round(mdur * sec_per_beat * sr))))
                    if n_samp <= 0:
                        continue
                    ml, mr = hybrid(sampler, vocal_spec.instrument, m_note.get("pitch",65), m_note.get("velocity",90),
                                    n_samp, sr, lambda: _synth_arp_or_lead_note(
                        midi_to_hz(int(m_note.get("pitch", 65))),
                        n_samp,
                        sr,
                        vocal_spec.instrument,
                        is_lead=True,
                    ))
                    raw_stems["vocal"][start_i : start_i + len(ml), 0] += ml * vel_g * 0.45
                    raw_stems["vocal"][start_i : start_i + len(mr), 1] += mr * vel_g * 0.45

        # 6. Dynamic Multi-Track Ensemble Stems (`harmony`, `lead_solo`, `rhythm`, `strings_pad`, `perc_fx`, `custom_*`)
        sec_tnotes = getattr(sec, "track_notes", {}) or {}
        for ex_tr in extra_specs:
            if not _track_active_in_sec(ex_tr, sec):
                continue
            ev_list = sec_tnotes.get(ex_tr.name) or []
            if not ev_list:
                continue
            role = infer_track_role(ex_tr.name, ex_tr.role)
            inst_id = ex_tr.instrument
            target_buf = raw_stems[ex_tr.name]

            if role == "harmony" and blueprint.vocal_gender != "instrumental":
                for ev in ev_list:
                    beat = ev.get("beat",0.)
                    source = min(sec.lyric_tokens, key=lambda t: abs(t.beat_start-beat), default=LyricToken("ooh"))
                    tok = replace(source, midi_pitch=ev["pitch"], technique="airy", breath_before=False)
                    if ex_tr.name == "vocal_adlibs":
                        tok = LyricToken("Ooh", "en", "oo", midi_pitch=ev["pitch"], technique="falsetto", melisma=True)
                    double = ex_tr.name == "vocal_double"
                    i = round(((sec_offset+beat)*sec_per_beat + (.022 if double else 0))*sr)
                    n = min(render_samples-i,round(sr*sec_per_beat*ev.get("duration",.5)))
                    if i < 0 or n <= 16:
                        continue
                    if double:
                        tok.midi_pitch += .065
                    wave = synthesize_formant_note(tok,n,sr,blueprint.vocal_gender)
                    target_buf[i:i+n,0] += wave
                    lag = min(n-1,int(.008*sr))
                    target_buf[i+lag:i+n,1] += wave[:n-lag]
            elif inst_id in DRUM_KIT_IDS or role in ("drums", "perc"):
                akit = aux_drum_kits.get(inst_id if inst_id in DRUM_KIT_IDS else "retro_linn", kit)
                for ev in ev_list:
                    eb = sec_offset + float(ev.get("beat", 0.0))
                    if eb >= max_render_beat:
                        continue
                    s_idx = int(round(eb * sec_per_beat * sr))
                    lane = str(ev.get("lane", "rim"))
                    if lane not in akit:
                        lane = "rim"
                    vel_g = (float(ev.get("velocity", 84)) / 110.0) * energy_gain
                    _mix_in_mono_hit(target_buf, s_idx, akit[lane] * vel_g, 0.96, 1.04)
            elif inst_id in BASS_INSTRUMENT_IDS or role == "bass":
                for ev in ev_list:
                    eb = sec_offset + float(ev.get("beat", 0.0))
                    if eb >= max_render_beat:
                        continue
                    edur = float(ev.get("duration", 1.0))
                    vel_g = (float(ev.get("velocity", 84)) / 110.0) * energy_gain
                    start_i = int(round(eb * sec_per_beat * sr))
                    n_samp = min(render_samples - start_i, max(24, int(round(edur * sec_per_beat * sr))))
                    if n_samp <= 0:
                        continue
                    bw = _synth_bass_note(midi_to_hz(int(ev.get("pitch", 38))), n_samp, sr, inst_id)
                    _mix_in_mono_hit(target_buf, start_i, bw * vel_g * 0.50, 1.0, 1.0)
            elif inst_id in CHORD_INSTRUMENT_IDS or role in ("chords", "rhythm", "pad"):
                voice_scale = 0.20 if role == "pad" else 0.22
                for ev in ev_list:
                    eb = sec_offset + float(ev.get("beat", 0.0))
                    if eb >= max_render_beat:
                        continue
                    edur = float(ev.get("duration", 1.0))
                    vel_g = (float(ev.get("velocity", 76)) / 110.0) * energy_gain
                    start_i = int(round(eb * sec_per_beat * sr))
                    n_samp = min(render_samples - start_i, max(32, int(round(edur * sec_per_beat * sr))))
                    if n_samp <= 0:
                        continue
                    vl, vr = hybrid(sampler, inst_id, ev.get("pitch",64), ev.get("velocity",76), n_samp, sr,
                                    lambda: _synth_chord_voice(midi_to_hz(int(ev.get("pitch", 64))), n_samp, sr, inst_id, blueprint.mood_x))
                    target_buf[start_i : start_i + len(vl), 0] += vl * vel_g * voice_scale
                    target_buf[start_i : start_i + len(vr), 1] += vr * vel_g * voice_scale
            else:
                use_lead_mode = (inst_id in LEAD_INSTRUMENT_IDS) or (role in ("vocal", "harmony", "lead_solo"))
                amp_scale = 0.34 if role == "harmony" else 0.44
                for ev in ev_list:
                    eb = sec_offset + float(ev.get("beat", 0.0))
                    if eb >= max_render_beat:
                        continue
                    edur = float(ev.get("duration", 0.5))
                    vel_g = (float(ev.get("velocity", 82)) / 110.0) * energy_gain
                    start_i = int(round(eb * sec_per_beat * sr))
                    n_samp = min(render_samples - start_i, max(24, int(round(edur * sec_per_beat * sr))))
                    if n_samp <= 0:
                        continue
                    ml, mr = hybrid(sampler, inst_id, ev.get("pitch",67), ev.get("velocity",82),
                                    n_samp, sr, lambda: _synth_arp_or_lead_note(
                        midi_to_hz(int(ev.get("pitch", 67))),
                        n_samp,
                        sr,
                        inst_id,
                        is_lead=use_lead_mode,
                    ))
                    target_buf[start_i : start_i + len(ml), 0] += ml * vel_g * amp_scale
                    target_buf[start_i : start_i + len(mr), 1] += mr * vel_g * amp_scale

    for offset, hit, _ in drum_hits:
        _mix_in_mono_hit(raw_stems["drums"], offset, hit, .91, .95)
    # Synthesize trilingual guide singing voice onto `vocal` stem where lyric tokens exist
    if not restored and blueprint.vocal_gender != "instrumental":
        report(.43, "合成导唱")
        voiced_stem = synthesize_vocal_guide_stem(
            blueprint=blueprint,
            total_samples=render_samples,
            sample_rate=sr,
            prefer_edge_tts=prefer_edge_tts,
        )
        raw_stems["vocal"] += voiced_stem

    # Process each stem through its channel strip: 3-band Biquad EQ -> Stereo Reverb -> Kick Sidechain -> Gain & Pan
    spec_map: dict[str, TrackMixSpec] = {
        "vocal": vocal_spec,
        "chords": chords_spec,
        "bass": bass_spec,
        "drums": drums_spec,
        "arp": arp_spec,
        **{ex_tr.name: ex_tr for ex_tr in extra_specs},
    }
    kick_onsets_sorted = sorted(set(kick_onsets_samples))
    processed_full: dict[str, np.ndarray] = {}

    if cache:
        cache.save(raw_stems, kick_onsets_sorted)
        if cache.digest and not cache.hit:
            raw_stems = {k:v.astype(np.float32) for k,v in raw_stems.items()}

    from .studio_fx import envelope, process_strip
    pocket = envelope(raw_stems["vocal"], sr) if blueprint.vocal_gender != "instrumental" else None
    if wide_chord_pocket and (pocket is None or any(
        not max(float(raw_stems[name].max()), -float(raw_stems[name].min())) >= 1e-6
        for name in ("vocal", "chords")
    )):
        raise ValueError("Wide vocal pocket requires audible verified vocal and chords")

    def mix_channel(name):
        raw_buf = raw_stems.pop(name).astype(np.float64,copy=False)
        spec = spec_map[name]
        wide = wide_chord_pocket and name == "chords"

        def process():
            if max(float(raw_buf.max()), -float(raw_buf.min())) < 1e-9:
                return raw_buf
            if wide:
                return process_strip(raw_buf, sr, spec, kick_onsets_sorted, pocket, blueprint,
                                     wide_chord_pocket=True)
            if cache is not None and name == "chords":
                prefix = cache._chord_prefix_for(raw_buf, spec, pocket)
                if prefix is not None:
                    return process_strip(raw_buf, sr, spec, kick_onsets_sorted, pocket, blueprint,
                                         chord_prefix=prefix)
            return process_strip(raw_buf, sr, spec, kick_onsets_sorted, pocket, blueprint)

        # Never read or populate the shared legacy chord pre-fader FX entry.
        ch = cache.channel(spec, process) if cache and not wide else process()
        from .mix_math import automate_fader
        automate_fader(ch,sr,blueprint,name,copy=False)
        gl, gr = (1.,1.) if blueprint.automation_lanes.get(name,{}).get("pan") else pan_to_stereo_gains(spec.pan)
        lin_gain = db_to_linear(spec.gain_db)
        ch[:, 0] *= lin_gain * gl
        ch[:, 1] *= lin_gain * gr
        return ch

    # Ordered fan-in keeps bus summation deterministic. Bound active buffers on long projects.
    workers = min(4, max(1, (512 << 20) // (render_samples * 8 * 8)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="channel") as mixer:
        jobs = [mixer.submit(mix_channel, name) for name in all_stem_names]
        try:
            for index, (name, pending) in enumerate(zip(all_stem_names, jobs)):
                report(.55 + .18 * index / len(jobs), f"混音 {index+1}/{len(jobs)} · {name}")
                processed_full[name] = pending.result()
        finally:
            for pending in jobs:
                pending.cancel()

    # Sum active tracks according to Solo / Mute matrix
    any_solo = any(spec.solo for spec in spec_map.values())
    def ambience_bed():
        return _synthesize_ambience_bed(render_samples, sr, blueprint.ambience_texture,
                                        loop_lock_samples=loop_samples if is_game_loop else None)

    ambience = cache.ambience(ambience_bed) if cache else ambience_bed()

    report(.74, "总线与真峰值限制")
    master_raw = ambience.copy()
    for name, ch_buf in processed_full.items():
        spec = spec_map[name]
        is_audible = spec.solo if any_solo else (not spec.mute)
        if is_audible:
            master_raw += ch_buf

    from .automation import master_bus
    master_raw = master_bus(master_raw,sr,blueprint)
    if is_game_loop:
        folded_probe = _apply_seamless_loop_fold(master_raw, loop_samples, xfade_samples, zero_cross_shift=0)
        zc_shift = find_nearest_upward_zero_crossing(folded_probe, search_window=min(512, loop_samples // 8))
        master_folded = _apply_seamless_loop_fold(master_raw, loop_samples, xfade_samples, zero_cross_shift=zc_shift)
        stems_out = {
            name: np.clip(
                _apply_seamless_loop_fold(buf, loop_samples, xfade_samples, zero_cross_shift=zc_shift),
                -0.98,
                0.98,
            )
            for name, buf in processed_full.items()
        }
        master = normalize_and_limit_master(master_folded, sr=sr, preserve_loop_boundary=True, preset=blueprint.master_preset)

        # Synchronized vertical game soundtrack layers (identical sample count & loop phase)
        pad_buf = processed_full.get("strings_pad", 0.0)
        rhy_buf = processed_full.get("rhythm", 0.0)
        calm_mix = _apply_seamless_loop_fold(
            processed_full["chords"] + processed_full["arp"] * 0.85 + rhy_buf * 0.55 + ambience,
            loop_samples,
            xfade_samples,
            zero_cross_shift=zc_shift,
        )
        tension_mix = _apply_seamless_loop_fold(
            processed_full["chords"] + processed_full["bass"] + processed_full["arp"] + pad_buf * 0.75 + ambience,
            loop_samples,
            xfade_samples,
            zero_cross_shift=zc_shift,
        )
        combat_mix = master_folded
        game_layers = {
            "calm": normalize_and_limit_master(calm_mix, sr=sr, target_rms_dbfs=-17.5, preserve_loop_boundary=True),
            "tension": normalize_and_limit_master(tension_mix, sr=sr, target_rms_dbfs=-16.0, preserve_loop_boundary=True),
            "combat": normalize_and_limit_master(combat_mix, sr=sr, target_rms_dbfs=-14.5, preserve_loop_boundary=True),
        }
        boundary_delta = float(np.max(np.abs(master[0] - master[-1])))
    else:
        stems_out = processed_full
        for buf in stems_out.values():
            np.clip(buf, -0.98, 0.98, out=buf)
        master = normalize_and_limit_master(master_raw, sr=sr, preserve_loop_boundary=False, preset=blueprint.master_preset)
        game_layers = {}
        boundary_delta = float(np.max(np.abs(master[0] - master[-1]))) if len(master) else 0.0

    return {
        "sample_rate": sr,
        "master": master,
        "stems": stems_out,
        "game_layers": game_layers,
        "kick_count": len(kick_onsets_sorted),
        "loop_seamless_boundary_delta": round(boundary_delta, 6),
        "acoustic_sample_packs": list(sampler.used.values()) if sampler else [],
        "duration_seconds": round(master.shape[0] / sr, 3),
    }


def _channel_gains(spec):
    left, right = pan_to_stereo_gains(spec.pan)
    gain = db_to_linear(spec.gain_db)
    return left * gain, right * gain


def pcm16_header(sr, size):
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", size + 36, b"WAVE", b"fmt ",
                       16, 1, 2, sr, sr * 4, 4, 16, b"data", size)


def canonical_pcm16_info(head):
    """Recognize only the exact stereo WAV envelope emitted here."""
    if len(head) == 44:
        rate, size = struct.unpack_from("<I12xI", head, 24)
        if (0 < rate <= 0x3fffffff and 0 < size <= 0xffffffff - 36
                and not size % 4 and head == pcm16_header(rate, size)):
            return rate, size
    return None


def encode_stereo_wav(samples, sr, *, stem_gain=None):
    """Canonical PCM16 WAV, with the same float32 rounding as libsndfile."""
    pcm = pcm16(samples, stem_gain)
    header = pcm16_header(sr, pcm.nbytes)
    return b"".join((header, memoryview(pcm).cast("B")))


def _write_stereo_pcm16(directory, name, samples, sr):
    raw = encode_stereo_wav(samples, sr)
    write_session_file(directory, name, lambda stream: stream.write(raw))


def render_blueprint_to_files(
    blueprint: WishBlueprint,
    output_dir: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    prefer_edge_tts: bool = False,
    swing_ratio: float = 0.04,
    *, replacement=None, wide_chord_pocket: bool = False,
) -> dict[str, Any]:
    """Renders `master.wav`, `stems/*.wav`, and optional `game_layers/*.wav` to `output_dir` via safe handles."""
    if wide_chord_pocket and replacement is not None:
        raise ValueError("Wide vocal pocket cannot replace its verified source")
    out_root = Path(os.path.abspath(output_dir))
    with ExitStack() as paths:
        output = paths.enter_context(directory_session(out_root, create=True))
        stems = paths.enter_context(output.directory(("stems",), create=True))
        layers = paths.enter_context(output.directory(("game_layers",), create=True)) if blueprint.game_loop_mode else None
        cache = DryCache(output, blueprint, sample_rate, swing_ratio, prefer_edge_tts)
        sr = max(8000, int(sample_rate))

        def write_wav(directory, name, samples):
            _write_stereo_pcm16(directory, name, samples, sr)

        cache.replacement = replacement
        plan = None if replacement or wide_chord_pocket else cache.hot_master(stems)
        if plan is not None:
            delta = plan.master.result()[1]
            rendered = {"duration_seconds": round(plan.frames / sr, 3), "loop_seamless_boundary_delta": delta}
            stem_paths = {name: str(out_root / "stems" / f"{name}.wav") for name in plan.specs}
        else:
            rendered = render_blueprint_stems_and_master(
                cache=cache, blueprint=blueprint, sample_rate=sample_rate,
                prefer_edge_tts=prefer_edge_tts, swing_ratio=swing_ratio,
                **({"wide_chord_pocket": True} if wide_chord_pocket else {}),
            )
            stem_paths = {}
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix="stem") as pool:
                pending = {name: pool.submit(write_wav, stems, f"{name}.wav", samples)
                           for name, samples in rendered["stems"].items()}
                for i, (name, work) in enumerate(pending.items()):
                    report(.78 + i * .05 / len(pending), f"写入分轨 {name}")
                    work.result()
                    stem_paths[name] = str(out_root / "stems" / f"{name}.wav")
            write_wav(output, "master.wav", rendered["master"])

        game_layer_paths = {}
        if layers is not None:
            for name, samples in rendered["game_layers"].items():
                write_wav(layers, f"{name}.wav", samples)
                game_layer_paths[name] = str(out_root / "game_layers" / f"{name}.wav")

    return {
        "engine": "symbolic_whitebox",
        "acoustic_sample_packs": rendered.get("acoustic_sample_packs",[]),
        "dry_digest": cache.digest,
        "dry_key": cache.key,
        "dry_generation": cache.dry_generation,
        "remixed": cache.hit,
        "sample_rate": sr,
        "duration_seconds": rendered["duration_seconds"],
        "master_wav": str(out_root / "master.wav"),
        "stem_wavs": stem_paths,
        "game_layer_wavs": game_layer_paths,
        "loop_seamless_boundary_delta": rendered["loop_seamless_boundary_delta"],
    }
