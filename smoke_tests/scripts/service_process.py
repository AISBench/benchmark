#!/usr/bin/env python3
"""Supervise one simulator in a private session; never kill by listening port."""
import os
import select
import signal
import subprocess
import sys
import time


def supervise(command, grace_period=5.0, control_stdin=False):
    if not command or not hasattr(os, 'WNOWAIT'):
        raise ValueError('service supervision requires a command and POSIX waitid/WNOWAIT')
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    stop_signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    previous = {sig: signal.getsignal(sig) for sig in (*stop_signals, signal.SIGCHLD)}
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    for sig in stop_signals:
        signal.signal(sig, request_stop)
    child = None
    result = 1
    try:
        child = subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL)
        # Do not poll()/reap the leader: its PID must stay reserved until all
        # signals to the original private process group have been sent.
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        while not stopping and os.waitid(os.P_PID, child.pid, flags) is None:
            if control_stdin:
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    os.read(sys.stdin.fileno(), 4096)  # A message or owner EOF requests cleanup.
                    stopping = True
            else:
                time.sleep(0.05)
    finally:
        try:
            if child is not None:
                # A running or unreaped direct child proves ownership. If that
                # identity was lost, fail closed instead of signaling a reused ID.
                os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + grace_period
                while (time.monotonic() < deadline and
                       os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None):
                    time.sleep(0.05)
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                result = child.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return result


if __name__ == '__main__':
    try:
        command = sys.argv[1:]
        controlled = bool(command and command[0] == '--control-stdin')
        code = supervise(command[1:] if controlled else command, control_stdin=controlled)
        sys.exit(code if code >= 0 else 128 - code)
    except (OSError, ValueError) as error:
        print('service supervisor failed: ' + str(error), file=sys.stderr)
        sys.exit(1)
