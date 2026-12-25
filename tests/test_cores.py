"""Sharing work out over processes must not change the result, and helpers must not outlive the program."""
import os
import subprocess
import sys
import time

import numpy as np

from stonemaker import cores
from stonemaker.engines import marble
from stonemaker.presets import load_preset


def test_processes_give_the_same_pattern(monkeypatch):
    monkeypatch.setattr(marble, "PIECE", 2000)
    monkeypatch.setattr(cores.os, "cpu_count", lambda: 2)
    P = np.random.default_rng(1).uniform(0, 30, (7000, 3))
    p = dict(load_preset("marble/statuary").params)
    plain = marble._assign(marble._pattern(P, p), np.full(len(P), 0.5), p)
    cores.allow_processes()
    try:
        with cores.crew():
            assert cores._crew is not None
            shared = marble._assign(marble._pattern(P, p), np.full(len(P), 0.5), p)
        assert cores._crew is None
    finally:
        cores.allow_processes(False)
    assert (plain == shared).all()


def test_a_library_user_gets_no_extra_processes():
    with cores.crew():
        assert cores._crew is None


def test_a_dead_helper_falls_back(monkeypatch):
    monkeypatch.setattr(cores.os, "cpu_count", lambda: 2)
    cores.allow_processes()
    try:
        with cores.crew():
            cores._crew.submit(os.getpid).result()
            for q in list(cores._crew._processes.values()):
                q.terminate()
            time.sleep(0.5)
            assert cores.share(divmod, [(7, 2), (9, 4)]) == [(3, 1), (2, 1)]
    finally:
        cores.allow_processes(False)


CHILD = """
import os, sys, time
from stonemaker import cores
if __name__ == "__main__":
    cores.os.cpu_count = lambda: 2
    cores.allow_processes()
    with cores.crew():
        print(cores._crew.submit(os.getpid).result(), flush=True)
        time.sleep(60)
"""


def test_helpers_end_when_the_program_is_ended(tmp_path):
    f = tmp_path / "child.py"
    f.write_text(CHILD)
    root = os.path.dirname(os.path.dirname(os.path.abspath(cores.__file__)))
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    c = subprocess.Popen([sys.executable, str(f)], stdout=subprocess.PIPE, text=True, env=env)
    helper = int(c.stdout.readline())
    c.kill()                                       # as the app does on Cancel
    c.wait()
    c.stdout.close()

    def alive():
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", "PID eq %d" % helper], capture_output=True, text=True).stdout
            return str(helper) in out
        try:
            with open("/proc/%d/stat" % helper) as fh:
                return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False
    for _ in range(40):
        if not alive():
            return
        time.sleep(0.25)
    raise AssertionError("the helper is still running")
