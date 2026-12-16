"""Exercise the stdlib watchdog and the unchanged isolated commit worker."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend import DEFAULT_PROJECTS_DIR, DEFAULT_WORKSPACE_ROOT, ProjectStore
from backend import _commit_supervisor as watchdog
from backend import project_store
from studio_core.wish_composer import compose_wish_blueprint


class CommitWatchdogImportTests(unittest.TestCase):
    def test_public_exports_and_isolated_watchdog_launch(self):
        self.assertIs(ProjectStore, project_store.ProjectStore)
        self.assertIs(DEFAULT_PROJECTS_DIR, project_store.DEFAULT_PROJECTS_DIR)
        self.assertIs(DEFAULT_WORKSPACE_ROOT, project_store.DEFAULT_WORKSPACE_ROOT)
        command = watchdog._posix_watchdog_command()
        self.assertEqual(command[:3], [sys.executable, "-B", "-S"])
        direct = os.name == "posix" and sys.version_info >= (3, 11)
        if direct:
            self.assertEqual(command[3:], ["-P", str(Path(watchdog.__file__).resolve())])
        else:
            self.assertEqual(command[3:], ["-m", "backend._commit_supervisor"])

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, {"MUSEWISH_CONTROL_DIR": str(root / "control")}):
                store = ProjectStore(root / "projects", bind_root=True)
                blueprint = compose_wish_blueprint("Synthetic watchdog fixture", genre_pack_id="citypop_1984")
                project = store.create_project(blueprint, project_id="watchdog_fixture")
                request = store._project_request("prepare", project)
                if direct:
                    # Measure imports only in the watchdog. The worker has its own captured stderr.
                    traced = [*command[:-1], "-X", "importtime", command[-1]]
                    completed = subprocess.run(
                        traced, cwd=watchdog.WORKSPACE, close_fds=True,
                        input=json.dumps(request).encode("utf-8"), capture_output=True,
                        timeout=45, check=False,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", "replace"))
                    self.assertIn(b"import time:", completed.stderr)
                    self.assertNotIn(b"backend.project_store", completed.stderr)
                    self.assertNotIn(b"studio_core.safe_fs", completed.stderr)
                    result = json.loads(completed.stdout)
                else:
                    result = watchdog.run_commit(request)
                self.assertEqual(result["result"]["token"], request["tx"])
                self.assertGreater(result["result"]["epoch"], 0)
                self.assertEqual(store.load_project(project.project_id).revision, project.revision)

    def test_watchdog_keeps_the_same_timeout_and_transport(self):
        python = [sys.executable, "-B", "-S", "-c"]
        echo = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
        request = b"synthetic commit transport\x00fixture"
        self.assertEqual(watchdog.supervise(request, [*python, echo], timeout=10), request)

        sleepy = [*python, "import time; time.sleep(3)"]
        failure = json.loads(watchdog.supervise(request, sleepy, timeout=0.1))
        self.assertEqual(failure["error"], "busy")
