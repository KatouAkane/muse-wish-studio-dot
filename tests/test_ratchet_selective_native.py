"""Verify the selective Linux C bus visits a real, committed HTTP remix."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest


_PROBE = r"""
from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import runpy
import sys
from threading import Lock
from unittest.mock import patch

repo = Path(sys.argv[1])
scratch = Path(sys.argv[2])
sys.path.insert(0, str(repo))
from studio_core.audio import mix_math, remix, studio_fx

native = mix_math._library()
if native is None:
    raise SystemExit(77)
if (not isinstance(native, mix_math._LinuxBus) or mix_math._windows_library() is not None
        or studio_fx._library() is not None):
    raise RuntimeError("Unexpected native selection outside the Linux ordered bus")

native_calls, accepted, witnessed = 0, [], []
lock = Lock()
real_sum, real_hot = native.mix_bus, remix.DryCache.hot_master

def observe_sum(*args):
    global native_calls
    result = real_sum(*args)
    with lock:
        native_calls += 1
    return result

def observe_hot(self, *args, **kwargs):
    result = real_hot(self, *args, **kwargs)
    if result is not None and result.accepted:
        with lock:
            accepted.append(native_calls)
    return result

benchmark = runpy.run_path(str(repo / "scripts" / "benchmark_remix.py"))["benchmark"]

real_loopback = benchmark.__globals__["loopback"]

@contextmanager
def observe_loopback(app):
    with real_loopback(app) as send:
        def request(method, target, body):
            before = None
            if method == "POST" and target.endswith("/render"):
                with lock:
                    before = native_calls, len(accepted)
            response, elapsed = send(method, target, body)
            if before is not None and response["render_result"]["remixed"]:
                with lock:
                    calls, starts_at = before
                    witnessed.append(native_calls > calls and any(
                        count > calls for count in accepted[starts_at:]))
            return response, elapsed
        request.base_url = send.base_url
        yield request
# No replacement render path: use the real HTTP fader edit and committed render,
# including its independently forced portable master/stem WAV and QA recheck.
with (
    redirect_stdout(io.StringIO()),
    patch.object(native, "mix_bus", new=observe_sum),
    patch.object(remix.DryCache, "hot_master", new=observe_hot),
    patch.dict(benchmark.__globals__, {"loopback": observe_loopback}),
):
    evidence = benchmark(scratch / "data" / "projects", 1)
if not (evidence["runtime"]["native_dsp"] and evidence["hot_runs"] == 1 and witnessed == [True]):
    raise RuntimeError("No accepted hot remix called the real Linux ordered C sum")
print("MUSEWISH_SELECTIVE_NATIVE_PROOF ordered-C-sum=used accepted-hot-render=yes portable-WAV-QA=exact")
"""


class SelectiveNativeBusProof(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "isolated Linux AVX2 proof")
    def test_real_hot_render_uses_only_the_ordered_native_bus(self):
        repo = Path(__file__).resolve().parents[1]
        keys = ("PATH", "LANG", "LC_ALL", "TZ", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "VIRTUAL_ENV",
                "LD_LIBRARY_PATH", "ImageOS", "ImageVersion", "RUNNER_OS", "RUNNER_ARCH")
        with tempfile.TemporaryDirectory(prefix="musewish-selective-proof-") as directory:
            root = Path(directory)
            env = {key: os.environ[key] for key in keys if key in os.environ}
            env.update(HOME=directory, TMPDIR=directory, PYTHONHASHSEED="42",
                       PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                       MUSEWISH_NATIVE_DSP="1", MUSEWISH_DATA_ROOT=str(root / "data"),
                       MUSEWISH_PROJECTS_DIR=str(root / "data" / "projects"),
                       MUSEWISH_CONTROL_DIR=str(root / "control"))
            result = subprocess.run(
                [sys.executable, "-B", "-c", _PROBE, str(repo), directory],
                cwd=root, env=env, capture_output=True, text=True, timeout=150, check=False,
            )
        if result.returncode == 77:
            self.skipTest("approved Linux AVX2 toolchain unavailable; portable fallback retained")
        # Emit only a fixed proof marker. The synthetic test's private temp
        # paths and any environment details are not forwarded to CI logs.
        marker = ("MUSEWISH_SELECTIVE_NATIVE_PROOF ordered-C-sum=used "
                  "accepted-hot-render=yes portable-WAV-QA=exact")
        self.assertEqual(result.returncode, 0, "isolated HTTP selective native proof failed")
        self.assertIn(marker, result.stdout.splitlines())
        print(marker, flush=True)
