"""Linked stereo detection and gain control."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import signal
from .mix_math import _library, _real_stereo, _stereo, stereo_filter


def _rms_blocks(audio, sr, release):
    # Smooth RMS in 5 ms blocks, then interpolate the detector voltage.
    step = max(1, sr//200)
    y = .5*(audio[:,0].astype(float,copy=False)+audio[:,1]) if audio.ndim == 2 else audio
    rms = np.sqrt(np.add.reduceat(y*y,np.arange(0,len(y),step))/step)
    a = np.exp(-step/(sr*release))
    smooth = signal.lfilter([1-a],[1,-a],rms)
    return smooth, step


def envelope(audio, sr, release=.065):
    smooth, step = _rms_blocks(audio, sr, release)
    return np.interp(np.arange(len(audio)), np.arange(len(smooth))*step, smooth)


def _apply_gain(x, blocks, step):
    # The compressor and de-esser use a linked detector at 200 Hz.
    # Interpolate gain at audio rate so block edges never click.
    gain = np.pad(blocks, (0,1), mode="edge")
    lib = _library() if _stereo(x) else None
    if lib:
        lib.mix_glue(x.ctypes.data, len(x), gain.ctypes.data, step)
    else:
        _apply_portable_gain(x, gain, step)


def _apply_portable_gain(x, gain, step):
    # Absolute frame coordinates preserve the interpolator's rounding;
    # use a bounded buffer rather than two arrays of whole-song length.
    knots = np.arange(len(gain), dtype=np.float64) * step
    tile = 65536
    for start in range(0, len(x), tile):
        stop = min(start + tile, len(x))
        value = np.interp(np.arange(start, stop, dtype=np.float64), knots, gain)
        x[start:stop] *= value[:, None]


def pocket_eq(x, sr, env, amount):
    if env is None or not amount:
        return x
    band = signal.butter(1, [1200,3200], btype="bandpass",fs=sr,output="sos")
    depth = (1-10**(-(1.5+2*amount)/20))*np.clip(env*18,0,1)
    return x-stereo_filter(band,x)*depth[:,None]


# The wider band is an isolated opt-in DSP primitive. Legacy pocket_eq and
# process_strip deliberately do not call it.
_WIDE_POCKET_TILE = 1 << 16
_WIDE_POCKET_MAX_BYTES = 192 << 20


def wide_pocket_eq(x: np.ndarray, sr: int, env: np.ndarray | None, amount: float) -> np.ndarray:
    """Attenuate 1–3.5 kHz during voiced frames without changing input or length.

    One bounded output plus fixed-size scratch. The causal SOS starts at rest
    and carries its state through every frame, including detector silence.
    """
    if (type(sr) is not int or not 8000 <= sr <= 96000
            or type(amount) not in (int, float) or not 0 <= amount <= 1
            or type(x) is not np.ndarray or x.ndim != 2 or x.shape[1] != 2
            or x.dtype != np.float64 or x.nbytes > _WIDE_POCKET_MAX_BYTES):
        raise ValueError("Invalid wide vocal pocket settings or stereo buffer")
    if env is None or amount == 0:
        return x
    if type(env) is not np.ndarray or env.shape != (len(x),) or env.dtype != np.float64:
        raise ValueError("Wide vocal pocket requires a matching detector")
    if not len(x):
        return x

    sos = signal.butter(1, [1000, 3500], btype="bandpass", fs=sr, output="sos")
    state = np.zeros((len(sos), 2, 2), dtype=np.float64)
    max_depth = 1 - 10**(-(1.5 + 2*amount)/20)
    out = np.empty_like(x, order="K")
    for start in range(0, len(x), _WIDE_POCKET_TILE):
        stop = min(start + _WIDE_POCKET_TILE, len(x))
        src, detector = x[start:stop], env[start:stop]
        # Reject non-audio magnitudes before the filter can overflow. Normal
        # FLOAT input/linked-EQ gain stays far below this fail-closed bound.
        if not np.abs(src).max() <= 1e6 or not np.isfinite(detector).all() or np.any(detector < 0):
            raise ValueError("Invalid wide vocal pocket samples or detector")
        band, state = signal.sosfilt(sos, src, axis=0, zi=state)
        depth = np.clip(detector, 0., 1/18.)
        depth *= 18*max_depth
        # Preserve exact bypass samples (including a negative zero) rather
        # than performing subtraction on an inactive frame.
        dst = out[start:stop]
        dst[:] = src
        band *= depth[:, None]
        np.subtract(src, band, out=dst, where=depth[:, None] != 0)
    return out


@dataclass(frozen=True, slots=True)
class _ChordPrefix:
    channel: np.ndarray | None
    band: np.ndarray | None

    @property
    def nbytes(self) -> int:
        return sum(x.nbytes for x in (self.channel, self.band) if x is not None)


_ChordPrefixLookup = Callable[[Callable[[], _ChordPrefix]], _ChordPrefix]


def _pre_pocket_strip(raw,sr,spec):
    from .offline_synth import apply_three_band_eq
    ch = apply_three_band_eq(raw,sr,spec.eq_low_db,spec.eq_mid_db,spec.eq_high_db)
    if spec.role in ("vocal","harmony") and sr > 12500 and spec.deesser_amount:
        band = signal.butter(1,[5500,min(9000,sr*.46)],btype="bandpass",fs=sr,output="sos")
        hiss = stereo_filter(band,ch)
        rms, step = _rms_blocks(hiss,sr,.012)
        _apply_gain(hiss, np.clip((rms-.006)*35,0,1)*spec.deesser_amount, step)
        ch = ch-hiss
    if spec.comp_amount:
        rms, step = _rms_blocks(ch,sr,.045)
        gain = (1+np.maximum(rms-.07,0)*7)**(-spec.comp_amount*.68)
        if ch is raw:
            ch = raw.copy()
        _apply_gain(ch, gain, step)
    return ch


def _chord_band(ch, sr):
    coefficients = signal.butter(1, [1200,3200], btype="bandpass",fs=sr,output="sos")
    return stereo_filter(coefficients, ch)


def process_strip(raw,sr,spec,kicks,pocket,bp=None, *, wide_chord_pocket=False, chord_prefix: _ChordPrefixLookup | None = None):
    from .offline_synth import apply_sidechain_ducking
    if wide_chord_pocket:
        if spec.name != "chords" or spec.role != "chords":
            raise ValueError("Wide vocal pocket is restricted to canonical chords")
        ch = wide_pocket_eq(_pre_pocket_strip(raw, sr, spec), sr, pocket, spec.vocal_pocket_duck)
    elif chord_prefix is not None and spec.name == spec.role == "chords" and pocket is not None and spec.vocal_pocket_duck:
        def build():
            ch = _pre_pocket_strip(raw,sr,spec)
            return _ChordPrefix(ch, _chord_band(ch,sr))

        cached = chord_prefix(build)
        ch = cached.channel if cached.channel is not None else _pre_pocket_strip(raw,sr,spec)
        b = cached.band if cached.band is not None else _chord_band(ch,sr)
        depth = (1-10**(-(1.5+2*spec.vocal_pocket_duck)/20))*np.clip(pocket*18,0,1)
        ch = ch-b*depth[:,None]
    else:
        ch = _pre_pocket_strip(raw,sr,spec)
        if spec.role in ("chords","rhythm","arp"):
            ch = pocket_eq(ch,sr,pocket,spec.vocal_pocket_duck)
    from .automation import effects
    ch = effects(ch,sr,bp,spec.name,spec.reverb_send,spec.reverb_predelay_ms)
    if spec.role not in ("drums","perc") and spec.sidechain_duck > 0:
        ch = apply_sidechain_ducking(ch,kicks,sr=sr,duck_amount=spec.sidechain_duck)
    return ch


def glue(x,sr,preset,reuse=False):
    width,ratio = {"studio_warm":(1.06,.16), "airy_streaming":(1.15,.13),
                   "punchy_band":(1.04,.09), "lofi_analog":(.91,.25)}[preset]
    y = x if reuse else x.copy()
    pole = np.exp(-2*np.pi*110/sr)
    lib = _library() if _stereo(y) else None
    step = sr//200
    if lib:
        blocks = np.empty((len(y)+step-1)//step)
        lib.mix_width(y.ctypes.data,len(y),pole,width,blocks.ctypes.data,step)
    elif _real_stereo(y):
        mid = y.mean(axis=1)
        np.abs(mid, out=mid)
        blocks = np.maximum.reduceat(mid, np.arange(0, len(y), step))
        del mid
        side = np.subtract(y[:, 0], y[:, 1])
        side *= .5
        low = signal.lfilter([1-pole], [1,-pole], side)
        side *= width-1
        low *= width
        np.subtract(side, low, out=side)
        y[:, 0] += side
        y[:, 1] -= side
        del side, low
    else:
        blocks = np.maximum.reduceat(abs(y.mean(axis=1)),np.arange(0,len(y),step))
        side = (y[:,0]-y[:,1])*.5
        delta = (width-1)*side - width*signal.lfilter([1-pole],[1,-pole],side)
        y[:,0] += delta
        y[:,1] -= delta
    detector = signal.lfilter([.058],[1,-.942],blocks)
    gain = np.pad((1+np.maximum(detector-.28,0)*1.8)**(-ratio),(0,1),mode="edge")
    if lib:
        lib.mix_glue(y.ctypes.data,len(y),gain.ctypes.data,step)
    else:
        _apply_portable_gain(y, gain, step)
    if preset == "lofi_analog":
        y = signal.lfilter([.65],[1,-.35],y,axis=0)
    return y
