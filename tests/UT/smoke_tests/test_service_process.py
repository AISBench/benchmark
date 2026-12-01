"""Linux process ownership regressions, using only disposable local fixtures."""
from contextlib import contextmanager, suppress
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPTS = Path(__file__).resolve().parents[3] / "smoke_tests/scripts"
HEADER = ("import os,signal,socket,subprocess,sys,time\nfrom pathlib import Path\n"
          "ready=Path(sys.argv[1])\n"
          "ready.with_suffix('.pids').write_text(str(os.getpid()))\n")


def tree(exit_leader=False, stubborn=False):
    worker = ("import signal,time; " +
              ("signal.signal(signal.SIGTERM,signal.SIG_IGN); " if stubborn else "") +
              "print('ready',flush=True); time.sleep(60)")
    return (f"child=subprocess.Popen([sys.executable,'-c',{worker!r}],stdout=subprocess.PIPE)\n"
            "ready.with_suffix('.pids').write_text(str(os.getpid())+' '+str(child.pid))\n"
            "child.stdout.readline()\nready.touch()\n" +
            ("sys.exit(23)\n" if exit_leader else "time.sleep(60)\n"))


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "requires Linux Bash")
class TestServiceProcess(unittest.TestCase):
    @contextmanager
    def fixture(self, body, supervised=True, shell=False, exit_code=0):
        with tempfile.TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            command = [sys.executable, "-c", HEADER + body, str(ready)]
            if supervised and not shell:
                command = [sys.executable, str(SCRIPTS / "service_process.py"), *command]
            if shell:
                command = ["bash", "-c", f'''source "$1"; SCRIPTS_PATH=${{1%/*}}; shift
                    AISBENCH_SMOKE_PYTHON=$1; shift
                    start_service "$@" || exit 90
                    read -r
                    service_is_owned || exit 91
                    register_cleanup_functions trap_service_cleanup
                    exit {exit_code}
                    ''', "fixture", str(SCRIPTS / "utils_funcs.sh"), sys.executable, *command]
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, start_new_session=True, text=True,
                                       cwd=directory)
            try:
                self.eventually(ready.exists, "fixture did not become ready")
                pids = [int(pid) for pid in ready.with_suffix(".pids").read_text().split()]
                yield process, ready, pids
            finally:
                # Only fixture-recorded groups; skip reaped roots and already-dead trees.
                groups = [process.pid] if process.poll() is None else []
                if ready.with_suffix(".pids").exists():
                    members = list(map(int, ready.with_suffix(".pids").read_text().split()))
                    if not all(map(self.terminated, members)):
                        groups.append(members[0])
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    for group in set(groups):
                        with suppress(ProcessLookupError):
                            os.killpg(group, sig)
                    if sig == signal.SIGTERM:
                        with suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=1)
                        if process.returncode is not None:
                            groups = [group for group in groups if group != process.pid]
                process.wait(timeout=5)
                process.stdin.close()

    def eventually(self, predicate, message):
        deadline = time.monotonic() + 8
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(predicate(), message)

    @staticmethod
    def terminated(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0] == "Z"
        except FileNotFoundError:
            return True

    def bash(self, body, *arguments):
        result = subprocess.run(["bash", "-c", 'source "$1"; shift; ' + body,
                                 "fixture", str(SCRIPTS / "utils_funcs.sh"), *map(str, arguments)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_bind_failure_cleanup_preserves_competing_listener(self):
        listener = ("s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen()\n"
                    "ready.with_suffix('.port').write_text(str(s.getsockname()[1]))\n"
                    "ready.touch(); time.sleep(60)\n")
        with self.fixture(listener, supervised=False) as (competitor, ready, _):
            port = int(ready.with_suffix(".port").read_text())
            failing = f"ready.touch(); s=socket.socket(); s.bind(('127.0.0.1',{port}))\n"
            with self.fixture(failing) as (service, _, _):
                self.assertNotEqual(service.wait(timeout=8), 0)
                self.bash('''VIRTUAL_SERVICE_PID=$1; AISBENCH_SMOKE_SERVICE_PORT=$2
                    SERVICE_STATUS=0; competitor=$3
                    lsof() { printf '%s\\n' "$competitor"; }
                    stop_service
                    ''', service.pid, port, competitor.pid)
                self.assertIsNone(competitor.poll(), "cleanup killed the competing listener")
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    pass

    def test_owned_supervisor_stops_real_worker_tree(self):
        for exit_code in (0, 7):
            with self.subTest(exit_code=exit_code), \
                    self.fixture(tree(), shell=True, exit_code=exit_code) as (shell, _, pids):
                shell.communicate("stop\n", timeout=10)
                self.assertEqual(shell.returncode, exit_code, "cleanup replaced the original exit code")
                self.eventually(lambda: all(map(self.terminated, pids)), "service tree survived cleanup")

    def test_supervisor_signals_clean_only_its_worker_tree(self):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(signal=sig), self.fixture(tree()) as (supervisor, _, pids):
                supervisor.send_signal(sig)
                supervisor.wait(timeout=8)
                self.eventually(lambda: all(map(self.terminated, pids)), "signal left a worker alive")

    def test_exited_leader_leaves_no_stubborn_worker(self):
        with self.fixture(tree(exit_leader=True, stubborn=True)) as (supervisor, _, pids):
            self.assertEqual(supervisor.wait(timeout=8), 23)
            self.eventually(lambda: all(map(self.terminated, pids)), "orphan worker survived cleanup")

    def test_nonowned_and_stale_pids_receive_no_signal(self):
        with self.fixture("ready.touch(); time.sleep(60)\n", supervised=False) as (other, _, _):
            output = self.bash('''kill() { printf 'UNEXPECTED_SIGNAL:%s\\n' "$*"; }
                for pid in "$1" 99999999; do
                    VIRTUAL_SERVICE_PID=$pid; SERVICE_STATUS=0
                    if service_is_owned; then exit 92; fi
                    stop_service || exit 93
                done
                ''', other.pid)
            self.assertNotIn("UNEXPECTED_SIGNAL", output)
            self.assertIsNone(other.poll())


if __name__ == "__main__":
    unittest.main()
