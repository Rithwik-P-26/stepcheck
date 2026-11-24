"""Engine guarantees for check_step: hard time cap, thread safety, no leaked processes, speed, cache."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import stepcheck.mathcore.equivalence as eqmod
from stepcheck.mathcore.equivalence import check_step, clear_cache, shutdown, warm_up
from test_equivalence_helpers import P

# Exact real-root isolation of this degree-149 polynomial takes several seconds of pure sympy work
# (about 8 s measured on the dev machine), far beyond the 2 s cap.
PATHOLOGICAL = ("(3x+1)^50*(x-2)^50*(5x-7)^49 + x^13 - 7 = 0", "x = 1")
REPO = Path(__file__).resolve().parents[2]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_dead(pids: list[int], timeout_s: float = 10.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.05)
    return not any(_alive(p) for p in pids)


# ---- hard wall-clock cap -------------------------------------------------------------------------


def test_pathological_input_times_out_within_default_cap() -> None:
    assert warm_up(60.0)
    clear_cache()
    before = eqmod._POOL.pids()
    cap = eqmod.get_settings().step_check_timeout_s
    t0 = time.monotonic()
    res = check_step(P(PATHOLOGICAL[0]), P(PATHOLOGICAL[1]))
    elapsed = time.monotonic() - t0
    assert (res.status, res.method) == ("unknown", "timeout"), res
    assert elapsed < cap + 0.75, elapsed
    # The worker that was stuck in sympy is killed, not left running.
    stuck = [p for p in before if p not in eqmod._POOL.pids()]
    assert stuck and _wait_dead(stuck)


def test_timeout_respects_configured_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_STEP_TIMEOUT_S", "0.5")
    assert warm_up(60.0)
    clear_cache()
    t0 = time.monotonic()
    res = check_step(P(PATHOLOGICAL[0]), P(PATHOLOGICAL[1]))
    assert res.method == "timeout" and time.monotonic() - t0 < 1.25


def test_timeouts_are_not_cached_and_engine_recovers() -> None:
    clear_cache()
    assert check_step(P(PATHOLOGICAL[0]), P(PATHOLOGICAL[1])).method == "timeout"
    assert all(v.method != "timeout" for v in eqmod._CACHE.values())
    # After the kill the pool restarts a worker and worker-path steps work again.
    assert warm_up(60.0)
    res = check_step(P("sqrt(x+3)=x-3"), P("x+3=(x-3)^2"))
    assert (res.status, res.relation) == ("ok", "gains_solutions"), res


def test_in_process_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    # A budget too small for even the fast path: the in-process deadline check must fire.
    monkeypatch.setenv("STEPCHECK_STEP_TIMEOUT_S", "0.000001")
    clear_cache()
    t0 = time.monotonic()
    res = check_step(P("(x+1)^6"), P("x^6+6x^5+15x^4+20x^3+15x^2+6x+1"))
    assert res.method == "timeout" and time.monotonic() - t0 < 0.5


# ---- thread safety -------------------------------------------------------------------------------

MIXED = [
    ("2x+3x", "5x"), ("2(x+3)", "2x+3"), ("x^2=3x", "x=3"), ("x^2-5x+6=0", "x=2 or x=3"),
    ("-2x>6", "x<-3"), ("-2x>6", "x>-3"), ("2x+3y=6", "y=(6-2x)/3"), ("2x+3y=6", "3y=6+2x"),
    ("sqrt(x+3)=x-3", "x+3=(x-3)^2"), ("abs(x-1)=3", "x=4 or x=-2"), ("2^x=8", "x=3"),
    ("sqrt(x^2)", "x"), ("1/x>2", "1>2x"), ("x/(x-2)=2/(x-2)", "x=2"), ("0.1+0.2", "0.3"),
    ("(x^2-1)/(x-1)", "x+1"), ("x^2+2x-1=0", "x=-1+-sqrt(2)"), ("3+4*2", "14"),
]


def _sig(prev: str, nxt: str) -> tuple:
    r = check_step(P(prev), P(nxt))
    return (r.status, r.relation, r.method, r.detail, tuple(sorted((r.witness or {}).items())))


def test_concurrent_calls_match_sequential(monkeypatch: pytest.MonkeyPatch) -> None:
    # Generous budget: this test is about correctness under concurrency, not latency on a busy machine.
    monkeypatch.setenv("STEPCHECK_STEP_TIMEOUT_S", "30")
    assert warm_up(60.0)
    clear_cache()
    expected = {case: _sig(*case) for case in MIXED}
    clear_cache()
    monkeypatch.setattr(eqmod, "_CACHE_SIZE", 0)  # every concurrent call really computes
    work = MIXED * 6
    with ThreadPoolExecutor(max_workers=16) as pool:
        got = list(pool.map(lambda c: _sig(*c), work))
    for case, sig in zip(work, got):
        assert sig == expected[case], case


async def test_asyncio_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_STEP_TIMEOUT_S", "30")
    clear_cache()
    results = await asyncio.gather(*(asyncio.to_thread(check_step, P(a), P(b)) for a, b in MIXED))
    assert [r.status for r in results].count("error") >= 4
    assert all(r.status in ("ok", "error", "unknown") for r in results)


# ---- no leaked processes -------------------------------------------------------------------------


def test_shutdown_stops_every_worker() -> None:
    assert warm_up(60.0)
    pids = eqmod._POOL.pids()
    assert pids
    shutdown()
    assert eqmod._POOL.pids() == []
    assert _wait_dead(pids)
    # The engine still works afterwards (fast path needs no worker; workers restart on demand).
    assert check_step(P("2x"), P("x+x")).status == "ok"


_CHILD = textwrap.dedent(
    """
    import json, sys, time
    sys.path[:0] = {paths!r}
    from stepcheck.mathcore import equivalence as eq
    from test_equivalence_helpers import P
    if __name__ == "__main__":
        assert eq.warm_up(60.0)
        res = eq.check_step(P("sqrt(x+3)=x-3"), P("x=6"))
        print(json.dumps({{"pids": eq._POOL.pids(), "status": res.status}}), flush=True)
        if "{mode}" == "hang":
            time.sleep(120)
    """
)


def _child(mode: str) -> subprocess.Popen:
    paths = [str(REPO / "src"), str(REPO / "tests" / "mathcore")]
    code = _CHILD.format(paths=paths, mode=mode)
    return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=REPO)


def test_workers_exit_with_normal_interpreter_exit() -> None:
    proc = _child("exit")
    out, _ = proc.communicate(timeout=120)
    info = json.loads(out.strip().splitlines()[-1])
    assert info["status"] == "ok" and info["pids"]
    assert proc.returncode == 0
    assert _wait_dead(info["pids"])


def test_workers_exit_when_parent_is_killed() -> None:
    proc = _child("hang")
    assert proc.stdout is not None
    info = json.loads(proc.stdout.readline())
    assert info["pids"] and all(_alive(p) for p in info["pids"])
    proc.send_signal(signal.SIGKILL)  # no atexit: the orphan watchdog must notice
    proc.wait(timeout=10)
    assert _wait_dead(info["pids"], timeout_s=10.0)


def test_failed_worker_boot_backs_off(monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown()
    monkeypatch.setattr(eqmod, "_WORKER_BOOT", "import sys; sys.exit(3)")  # a worker that cannot start
    started = []
    real_init = eqmod._Worker.__init__

    def counting_init(self: eqmod._Worker) -> None:
        started.append(1)
        real_init(self)

    monkeypatch.setattr(eqmod._Worker, "__init__", counting_init)
    clear_cache()
    res = check_step(P("sqrt(x+3)=x-3"), P("x=6"))  # needs the worker
    assert (res.status, res.method) == ("unknown", "timeout")
    assert len(started) <= 3  # no spawn storm while the budget runs out
    monkeypatch.undo()
    shutdown()
    assert warm_up(60.0)  # an explicit warm-up retries immediately and recovers


# ---- speed ---------------------------------------------------------------------------------------

TYPICAL = [
    ("2x+3=7", "2x=4"), ("2x=4", "x=2"), ("3(x-2)=12", "3x-6=12"), ("x^2-5x+6=0", "(x-2)(x-3)=0"),
    ("(x-2)(x-3)=0", "x=2 or x=3"), ("2x+3x", "5x"), ("(x+1)^2", "x^2+2x+1"), ("2(x+3)", "2x+3"),
    ("x^2=3x", "x=3"), ("-2x>6", "x<-3"), ("3x-7>=2", "x>=3"), ("1/x+1/2=1", "2+x=2x"),
    ("(x^2-1)/(x-1)", "x+1"), ("x^2+2x-1=0", "x=-1+-sqrt(2)"), ("2x+3y=6", "y=(6-2x)/3"),
    ("1/2+1/3", "5/6"), ("x^2*x^3", "x^6"), ("x/3+1=2", "x+3=6"), ("x+7=3", "x=4"), ("x^2=9", "x=+-3"),
]


def test_typical_step_is_fast() -> None:
    check_step(P("x+1=2"), P("x=1"))  # first call pays one-off sympy warm-up
    clear_cache()
    times = []
    for prev, nxt in TYPICAL:
        a, b = P(prev), P(nxt)
        t0 = time.perf_counter()
        check_step(a, b)
        times.append(time.perf_counter() - t0)
    assert statistics.median(times) < 0.050, times
    assert max(times) < 0.5, times


# ---- cache ---------------------------------------------------------------------------------------


def test_cache_hit_and_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_cache()
    check_step(P("2x+3=7"), P("2x=4"))
    assert len(eqmod._CACHE) == 1
    t0 = time.perf_counter()
    check_step(P("2x+3=7"), P("2x=4"))
    assert time.perf_counter() - t0 < 0.005
    monkeypatch.setattr(eqmod, "_CACHE_SIZE", 5)
    for k in range(12):
        check_step(P(f"x+{k}=0"), P(f"x={-k}"))
    assert len(eqmod._CACHE) == 5
