"""Sharing heavy maths out over the processor's cores.

Threads barely help here: Python lets one run at a time between numpy calls, so with many of them they mostly wait
for each other (16 threads were slower than one). Separate processes don't, but each takes a second to start and some
memory, so a crew is only started for a big job and sent home right after it.

Starting processes re-imports the main program, which would surprise a script that uses StoneMaker as a library. So
only StoneMaker's own programs turn it on (allow_processes); anything else gets two threads.
"""
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager

MOST = 8                   # processes at most: more mainly cost memory
_allowed = False
_crew = None


def allow_processes(yes=True):
    global _allowed
    _allowed = yes


def exit_with_parent():
    """If the program that started this process is gone (closed, cancelled, crashed), don't keep running."""
    parent = multiprocessing.parent_process()
    while parent is None or parent.is_alive():
        time.sleep(1)
    os._exit(0)


def _start():
    threading.Thread(target=exit_with_parent, daemon=True).start()


@contextmanager
def crew(wanted=True):
    """While this is open, share() uses processes (if they are allowed, wanted, and there is more than one core)."""
    global _crew
    n = min(os.cpu_count() or 1, MOST)
    if not (_allowed and wanted and n > 1) or _crew is not None:
        yield
        return
    _crew = ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=_start)
    try:
        yield
    finally:
        done, _crew = _crew, None
        if done is not None:
            done.shutdown(wait=True, cancel_futures=True)


def share(fn, jobs):
    """[fn(*job) for job in jobs], on several cores. fn must be a plain function of a module."""
    global _crew
    jobs = list(jobs)
    if len(jobs) < 2 or (os.cpu_count() or 1) == 1:
        return [fn(*j) for j in jobs]
    if _crew is not None:
        try:
            return list(_crew.map(fn, *zip(*jobs)))
        except (BrokenProcessPool, OSError):          # couldn't start, or out of memory: do it the slow way
            _crew.shutdown(wait=False, cancel_futures=True)
            _crew = None
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(fn, *zip(*jobs)))


def _who(_):
    time.sleep(0.05)
    return os.getpid()


def check(log=print):
    """For the bundled app's self-test: helper processes really start and answer. True if so."""
    with crew():
        ids = share(_who, [(i,) for i in range(8)])
        return _crew is not None and os.getpid() not in ids
