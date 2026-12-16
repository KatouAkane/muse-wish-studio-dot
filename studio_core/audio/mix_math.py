"""Deterministic stereo math. NumPy/SciPy work without a compiler or native build."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from threading import Lock

import numpy as np
from scipy import signal


# Only leaf kernels run here. Reuse a bounded set of threads across the
# mix and both FIR passes, including across consecutive fader requests.
_vectors = ThreadPoolExecutor(max_workers=6, thread_name_prefix="mix-vector")

# Bound portable scratch to cache-sized tiles, independent of song length.
_PCM_TILE_FRAMES = 65536
_BUS_TILE_FRAMES = 16384


# Linux uses only the trusted system compiler and this installed package's C source.
# Its private, one-use build dir is removed after loading; no loadable files are
# put in a shared cache or the source tree. Memoization is process-local.
_LINUX_BUILD_LOCK = Lock()


class _LinuxBus:
    """Retain the DSO, but dispatch only its ordered stereo sum on Linux."""

    __slots__ = ("_dso", "mix_bus", "workers")

    def __init__(self, dso):
        self._dso = dso
        self.mix_bus = dso.mix_bus
        ptr, n = ct.c_void_p, ct.c_int
        self.mix_bus.argtypes = [ptr, ptr, n, ptr, n]
        self.mix_bus.restype = None
        # Independent frame tiles preserve input track order; keep the pool
        # small while Python QA and synchronous artifact publication overlap.
        self.workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mix-bus")


def _linux_avx2() -> bool:
    if os.uname().machine not in {"x86_64", "amd64"}:
        return False
    saw_flags = False
    with open("/proc/cpuinfo", encoding="ascii", errors="ignore") as info:
        for line in info:
            name, _, items = line.partition(":")
            if name.strip() != "flags":
                continue
            if not {"avx", "avx2"}.issubset(items.split()):
                return False
            saw_flags = True
    return saw_flags


def _safe_system_dir(path: Path, *, sticky: bool = False) -> bool:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0:
        return False
    if sticky:
        return bool(info.st_mode & stat.S_ISVTX)
    return not bool(info.st_mode & (stat.S_IWGRP | stat.S_IWOTH))


@lru_cache(maxsize=1)
def _linux_library():
    compiler_dir, system_tmp = Path("/usr/bin"), Path("/tmp")
    try:
        if not (_linux_avx2() and _safe_system_dir(compiler_dir)
                and _safe_system_dir(system_tmp, sticky=True)):
            return None
        compiler = (compiler_dir / "cc").resolve(strict=True)
        if compiler.parent != compiler_dir:
            return None
        tool = compiler.lstat()
        if (not stat.S_ISREG(tool.st_mode) or tool.st_uid != 0
                or tool.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            return None

        source = Path(__file__).resolve().with_name("mix_kernels.c")
        with os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as f:
            original = os.fstat(f.fileno())
            if (not stat.S_ISREG(original.st_mode) or original.st_uid not in {0, os.geteuid()}
                    or not 0 < original.st_size <= 128 * 1024):
                return None
            body = f.read(original.st_size + 1)
            after = os.fstat(f.fileno())
            if (len(body) != original.st_size
                    or (original.st_mtime_ns, original.st_ctime_ns)
                       != (after.st_mtime_ns, after.st_ctime_ns)):
                return None

        with tempfile.TemporaryDirectory(prefix="musewish-dsp-", dir=system_tmp) as name:
            tmp = Path(name)
            info = tmp.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o700):
                return None
            local_source, library = tmp / "mix_kernels.c", tmp / "mix_kernels.so"
            with local_source.open("xb") as f:
                f.write(body)
            subprocess.run(
                [str(compiler), "-O2", "-shared", "-fPIC", "-mavx2", "-mno-fma",
                 "-fno-fast-math", "-ffp-contract=off", "-fvisibility=hidden",
                 '-D__declspec(x)=__attribute__((visibility("default")))',
                 "-Wl,-z,noexecstack,-z,relro,-z,now", str(local_source), "-o", str(library)],
                cwd=tmp, env={"PATH": "/usr/bin", "LC_ALL": "C", "TMPDIR": name},
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=20, check=True, shell=False, close_fds=True,
            )
            output = library.lstat()
            if not stat.S_ISREG(output.st_mode) or output.st_uid != os.geteuid():
                return None
            library.chmod(0o500)
            return _LinuxBus(ct.CDLL(str(library), mode=ct.RTLD_LOCAL))
    except (AttributeError, OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=1)
def _library():
    if ct.sizeof(ct.c_void_p) != 8 or os.environ.get("MUSEWISH_PORTABLE_DSP") == "1":
        return None
    if os.name != "nt":
        if sys.platform != "linux" or os.environ.get("MUSEWISH_NATIVE_DSP") != "1":
            return None
        with _LINUX_BUILD_LOCK:
            return _linux_library()
    try:
        if not ct.windll.kernel32.IsProcessorFeaturePresent(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
            return None
        src = Path(__file__).with_name("mix_kernels.c")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        lib = ct.CDLL(str(src.with_name(f"_mix_avx2_{digest}.dll").resolve()))
        ptr, n = ct.c_void_p, ct.c_int
        lib.mix_width.argtypes = [ptr,n,ct.c_double,ct.c_double,ptr,n]
        lib.mix_width.restype = None
        lib.mix_glue.argtypes = [ptr,n,ptr,n]
        lib.mix_glue.restype = None
        lib.mix_fader.argtypes = [ptr,ptr,ptr,ptr,n]
        lib.mix_fader.restype = None
        lib.mix_bus.argtypes = [ptr, ptr, n, ptr, n]
        lib.mix_bus.restype = None
        lib.mix_sos.argtypes = [ptr, ptr, n, ptr, n]
        lib.mix_sos.restype = None
        lib.mix_peak.argtypes = [ptr, n, ptr]
        lib.mix_peak.restype = ct.c_double
        lib.mix_pcm.argtypes = [ptr, ptr, n, ptr]
        lib.mix_pcm.restype = n
        lib.mix_levels.argtypes = [ptr, n, ptr]
        lib.mix_levels.restype = n
        lib.mix_drive.argtypes = [ptr, n, ct.c_double, ptr]
        lib.mix_drive.restype = n
        lib.mix_energy.argtypes = [ptr, ptr, n, ptr]
        lib.mix_energy.restype = None
        lib.mix_pcm_stats.argtypes = [ptr, n, ptr]
        lib.mix_pcm_stats.restype = n
        return lib
    except (AttributeError, OSError):
        return None


def _windows_library():
    # Linux opt-in is intentionally only for the ordered mix bus. All other
    # Linux effects, automation, true peak, QA and PCM retain the portable path.
    return _library() if os.name == "nt" else None


def _real_stereo(a):
    return a.ndim == 2 and a.shape[1] == 2 and a.dtype == np.float64


def _stereo(a):
    return _real_stereo(a) and a.flags.c_contiguous and a.size < 2**30


def pcm16(samples, stem_gain=None):
    gains = None if stem_gain is None else (ct.c_double * 2)(*stem_gain)
    lib = _windows_library()
    if lib and _stereo(samples):
        pcm = np.empty(samples.shape, dtype="<i2")
        if not lib.mix_pcm(samples.ctypes.data, pcm.ctypes.data, samples.size, gains):
            raise ValueError("Non-finite output samples")
        return pcm
    if _real_stereo(samples) and len(samples) > _PCM_TILE_FRAMES:
        frames = _PCM_TILE_FRAMES
        pcm = np.empty(samples.shape, dtype="<i2")
        floating = np.empty((frames, 2), dtype=np.float32)
        scaled = np.empty((frames, 2), dtype=np.float64) if stem_gain is not None else None
        for start in range(0, len(samples), frames):
            part = samples[start:start + frames]
            block = floating[:len(part)]
            if scaled is not None:
                wet = scaled[:len(part)]
                np.multiply(part, stem_gain, out=wet)
                np.clip(wet, -.98, .98, out=wet)
                part = wet
            np.copyto(block, part, casting="unsafe")
            _pcm16_round_in_place(block)
            pcm[start:start + frames] = block
        return pcm
    if stem_gain is not None:
        samples = np.multiply(samples, stem_gain)
        np.clip(samples, -.98, .98, out=samples)
    data = samples.astype(np.float32)
    _pcm16_round_in_place(data)
    return data.astype("<i2", order="C")


def _pcm16_round_in_place(data):
    # Float32 conversion before flooring is part of the WAV byte contract.
    if not np.isfinite(data).all():
        raise ValueError("Non-finite output samples")
    data *= 32768
    np.floor(data, out=data)
    np.clip(data, -32768, 32767, out=data)


def levels(x):
    """Finite check, sample peak, count above the clipping threshold and per-channel DC."""
    lib = _windows_library()
    if not x.size:
        return None
    if lib and _stereo(x):
        values = np.empty(4)
        count = lib.mix_levels(x.ctypes.data, len(x), values.ctypes.data)
        if count < 0:
            return None
        return float(max(values[2:])), count, float(max(abs(values[:2])) / len(x))
    if not np.all(np.isfinite(x)):
        return None
    magnitude = np.abs(x)
    return (float(magnitude.max()), int(np.count_nonzero(magnitude >= .999)),
            float(np.max(np.abs(np.mean(x, axis=0)))))


def drive(x, gain):
    lib = _windows_library()
    if lib and _stereo(x) and x.flags.writeable:
        indices = np.empty(x.size, dtype=np.int32)
        count = lib.mix_drive(x.ctypes.data, x.size, gain, indices.ctypes.data)
        return x.reshape(-1), indices[:count]
    x *= gain
    return x, np.abs(x) > .65


def stereo_energy(sos, x):
    lib = _windows_library()
    coeff = np.ascontiguousarray(sos, dtype=np.float64)
    if lib and _stereo(x) and coeff.shape == (2, 6) and np.all(coeff[:, 3] == 1):
        out = np.empty(len(x))
        lib.mix_energy(x.ctypes.data, out.ctypes.data, len(x), coeff.ctypes.data)
        return out
    y = stereo_filter(sos, x)
    return np.einsum("ij,ij->i", y, y)


def power_peak(x):
    lib = _windows_library()
    if lib and _stereo(x) and x.size:
        stats = np.empty(2)
        if lib.mix_pcm_stats(x.ctypes.data, x.size, stats.ctypes.data):
            return float(stats[0]), float(stats[1])
    return float(np.mean(x * x)), float(np.max(np.abs(x)))


def stereo_filter(sos, x):
    lib = _windows_library()
    if not lib or not _stereo(x):
        return signal.sosfilt(sos, x, axis=0)
    coeff = np.ascontiguousarray(sos, dtype=np.float64)
    if coeff.ndim != 2 or coeff.shape[1] != 6 or not len(coeff) or not np.all(coeff[:, 3] == 1):
        return signal.sosfilt(sos, x, axis=0)
    out = np.empty_like(x)
    lib.mix_sos(x.ctypes.data, out.ctypes.data, len(x), coeff.ctypes.data, len(coeff))
    return out


def automate_fader(x, rate, bp, name, copy=True):
    lanes = bp.automation_lanes.get(name, {})
    volume, pan = lanes.get("volume"), lanes.get("pan")
    if not volume and not pan:
        return x
    def positions(points):
        return [p["beat"]*60*rate/bp.bpm for p in points or ()]
    def values(points):
        return [p["value"] for p in points]
    # Include both sides of fractional-frame knots, even on very short ramps.
    knots = np.asarray(positions(volume)+positions(pan))
    steps = np.arange(0,len(x),32) if pan else []
    at = np.unique(np.clip(np.r_[0, steps, np.floor(knots), np.ceil(knots), len(x)],
                           0,len(x)).astype(np.int32))
    gains = np.ones((len(at),2))
    if pan:
        angle = (1+np.interp(at,positions(pan),values(pan)))*(np.pi/4)
        gains[:,0],gains[:,1] = np.cos(angle),np.sin(angle)
        if name=="master":
            gains *= 2**.5
    if volume:
        gains *= np.interp(at,positions(volume),values(volume))[:,None]
    y = np.empty_like(x) if copy else x
    lib = _windows_library()
    if lib and _stereo(x) and _stereo(y) and y.flags.writeable:
        # Independent groups of knots share one endpoint but no output frames.
        # Keep absolute frame numbers to preserve fractional ramp rounding.
        def ramp(start):
            count = min(8193, len(at)-start)
            lib.mix_fader(x.ctypes.data, y.ctypes.data, at.ctypes.data+4*start,
                          gains.ctypes.data+16*start, count)
        if len(at) <= 8193:
            ramp(0)
        else:
            list(_vectors.map(ramp, range(0,len(at)-1,8192)))
    else:
        shared_volume = not pan and _real_stereo(x)
        # Cast ramp coordinates and pack gain lanes once. Each interpolation
        # receives the exact original neighbouring knots, not a resampled grid.
        ramp_frames = at.astype(np.float64)
        curves = np.ascontiguousarray(gains.T)
        for start in range(0, len(x), 65536):
            stop = min(start + 65536, len(x))
            frames = np.arange(start, stop, dtype=np.float64)
            a = max(0, int(np.searchsorted(ramp_frames, start, side="right")) - 1)
            b = int(np.searchsorted(ramp_frames, stop - 1, side="left")) + 1
            knots = ramp_frames[a:b]
            if shared_volume:
                # VOL-only uses identical knots on both sides. Calculate
                # that exact interpolation once and broadcast it to L/R.
                volume_gain = np.interp(frames, knots, curves[0, a:b])
                np.multiply(x[start:stop], volume_gain[:, None], out=y[start:stop])
            else:
                for side in range(2):
                    y[start:stop, side] = x[start:stop, side] * np.interp(frames, knots, curves[side, a:b])
    return y


def sum_channels(bed, channels):
    """Accumulate unclipped pre-fader data in track order with per-side gains."""
    lib = _library()
    if isinstance(lib, _LinuxBus) and (not isinstance(channels, (list, tuple)) or not channels):
        # Do not consume arbitrary iterables while validating the Linux path.
        lib = None
    if not lib or not _stereo(bed) or any(not _stereo(x) or x.shape != bed.shape for x, _, _ in channels):
        portable_stereo = (isinstance(channels, (list, tuple)) and _real_stereo(bed) and all(
            _real_stereo(x) and x.shape == bed.shape for x, _, _ in channels
        ))
        if not portable_stereo or len(bed) <= _BUS_TILE_FRAMES or not channels:
            out = bed.copy()
            tmp = np.empty_like(out)
            for x, l, r in channels:
                np.multiply(x, (l, r), out=tmp)
                out += tmp
            return out
        # Reuse one small scratch tile alongside its output slice. Keep an
        # explicit multiply and the original per-frame track addition order.
        out = np.empty_like(bed)
        scratch = np.empty((_BUS_TILE_FRAMES, 2), dtype=bed.dtype)
        gains = [np.array((l, r), dtype=bed.dtype) for _, l, r in channels]
        for start in range(0, len(bed), _BUS_TILE_FRAMES):
            stop = start + _BUS_TILE_FRAMES
            dest = out[start:stop]
            temp = scratch[:len(dest)]
            np.copyto(dest, bed[start:stop])
            for (source, _, _), gain in zip(channels, gains):
                np.multiply(source[start:stop], gain, out=temp)
                np.add(dest, temp, out=dest)
        return out
    sources = np.array([bed.ctypes.data, *(x.ctypes.data for x, _, _ in channels)], dtype=np.uintp)
    gains = np.array([(l, r) for _, l, r in channels], dtype=np.float64)
    out = np.empty_like(bed)
    def accumulate(start):
        offset = start * 16
        addresses = sources + offset
        lib.mix_bus(addresses.ctypes.data, gains.ctypes.data, len(channels),
                    out.ctypes.data + offset, min(262144, len(out)-start) * 2)

    if len(out) < 262144:
        accumulate(0)
    else:
        workers = lib.workers if isinstance(lib, _LinuxBus) else _vectors
        list(workers.map(accumulate, range(0, len(out), 262144)))
    return out


def vector_peak(x, fir):
    """Reduce all four FIR phases without allocating the 4x expanded signal."""
    lib = _windows_library()
    if not lib or not _stereo(x) or len(fir) != 81 or len(x) < 128:
        return None
    taps = np.zeros((4, 21), dtype=np.float64)
    for phase in range(4):
        part = fir[phase::4]
        taps[phase, -len(part):] = part[::-1]

    # Split the interior only. Edge samples get the exact zero extension.
    def scan(start):
        count = min(131072, len(x) - 20 - start)
        return lib.mix_peak(x.ctypes.data + 16 * start, count, taps.ctypes.data)

    left = np.pad(x[:20], ((10, 0), (0, 0)))
    right = np.pad(x[-20:], ((0, 10), (0, 0)))
    edge = max(lib.mix_peak(a.ctypes.data, 10, taps.ctypes.data) for a in (left, right))
    if len(x) <= 131072:
        return max(edge, scan(0))
    return max(edge, *_vectors.map(scan, range(0, len(x) - 20, 131072)))
