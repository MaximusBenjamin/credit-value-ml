"""The supervisor, with real worker processes that die on command."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml import supervise as supervisor
from cvml.checkpoint import DISTRUSTED, MARK, Key, load_unit, write_unit
from cvml.supervise import (
    CRASH_LIMIT,
    NO_PROGRESS_LIMIT,
    TRUST_TOLERANCE,
    Unit,
    _difference,
    _same,
    pool_map,
    supervise,
)

KEY = Key("c0ffee", "settings-1", "inputs-1")

# Its plan says, for each launch of each kind, how that worker behaves:
#   die: how it ends after `after` units ("abort", "kill", "error", "exit0", "exit134")
#   unmark: the unit whose mark it removes
#   torn: the death happens while the next unit is being written
#   at_exit: it aborts while Python shuts down
#   shift: added, relative, to every value it computes
#   add: added, absolute, to every value it computes
# The plan's "values", if given, replaces the values of every unit.
#   always: applies to every launch that has no entry of its own
WORKER = """
import atexit, hashlib, json, os, resource, signal, sys
from pathlib import Path
import polars as pl
from cvml import checkpoint
from cvml.supervise import read_task

# No core dumps from the aborts made here (1, not 0: see scripts/box).
hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))

home = Path(sys.argv[1])
task = read_task(sys.argv[-1])
kind = "check" if task.out != task.root else "compute"
plan = json.loads((home / "plan.json").read_text())
with (home / kind).open("a") as handle:
    handle.write("x")
launch = (home / kind).stat().st_size - 1
steps = plan.get(kind, [])
step = steps[launch] if launch < len(steps) else plan.get(kind + "_always")
step = step or {}

def die(how):
    if how == "abort":
        os.abort()
    if how == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    if how == "error":
        raise RuntimeError("planned failure")
    sys.exit(int(how.removeprefix("exit")))

if step.get("at_exit"):
    atexit.register(os.abort)

if "unmark" in step:
    (task.root / step["unmark"] / checkpoint.MARK).unlink()
for number, unit in enumerate(task.units):
    die_here = "die" in step and "die_at" not in step and number == step.get("after", 0)
    if die_here and not step.get("torn"):
        die(step["die"])
    if step.get("die_at") == unit.name:
        die(step["die"])
    digest = hashlib.sha256(unit.name.encode()).digest()
    values = plan.get("values") or [(byte + 1) / 7 for byte in digest[:4]]
    values = [v * (1 + step.get("shift", 0.0)) + step.get("add", 0.0) for v in values]
    if die_here:
        checkpoint._flush = lambda path: die(step["die"])
    checkpoint.write_unit(task.out / unit.name, unit.key, {"t": pl.DataFrame({"v": values})})
    with (home / "computed").open("a") as handle:
        handle.write(f"{kind} {unit.name}\\n")
if "die" in step and step.get("after", 0) >= len(task.units):
    die(step["die"])
"""


class Job:
    def __init__(self, home: Path, units: int = 4, **plan: object) -> None:
        self.home, self.root = home, home / "out"
        self.units = [Unit(f"m/{i:02d}", KEY) for i in range(units)]
        self.messages: list[str] = []
        (home / "worker.py").write_text(WORKER)
        self.plan(**plan)

    def plan(self, **plan: object) -> None:
        (self.home / "plan.json").write_text(json.dumps(plan))
        for counter in ("compute", "check"):
            (self.home / counter).unlink(missing_ok=True)

    def run(self, absolute_tolerance: float = 0.0) -> int:
        command = [sys.executable, str(self.home / "worker.py"), str(self.home)]
        return supervise(
            self.units,
            command,
            self.root,
            log=self.messages.append,
            absolute_tolerance=absolute_tolerance,
        )

    @property
    def log(self) -> str:
        return "\n".join(self.messages)

    def record(self) -> dict:
        return json.loads((self.root / "run.json").read_text())

    def computed(self, kind: str = "compute") -> list[str]:
        path = self.home / "computed"
        lines = path.read_text().splitlines() if path.exists() else []
        return [line.split()[1] for line in lines if line.startswith(kind)]

    def launches(self, kind: str = "compute") -> int:
        path = self.home / kind
        return path.stat().st_size if path.exists() else 0

    def results(self) -> dict[str, pl.DataFrame]:
        return {u.name: load_unit(self.root / u.name, u.key)["t"] for u in self.units}

    def assert_as_unbroken(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            unbroken = Job(Path(temp), units=len(self.units))
            assert unbroken.run() == 0
            for name, table in unbroken.results().items():
                assert_frame_equal(self.results()[name], table)

    def assert_tidy(self) -> None:
        left = [p.name for p in self.root.iterdir() if p.name.startswith(".")]
        assert left == []


def test_an_unbroken_run_uses_one_worker(tmp_path: Path) -> None:
    job = Job(tmp_path)
    assert job.run() == 0
    assert job.launches() == 1
    record = job.record()
    (worker,) = record["workers"]
    assert worker["outcome"] == "complete"
    assert worker["exit_code"] == 0
    assert worker["signal"] is None
    assert worker["start"] <= worker["end"]
    assert worker["units_finished"] == [u.name for u in job.units]
    assert record["crashed_before_complete"] == record["aborted_at_exit"] == record["retries"] == 0
    job.assert_tidy()
    assert job.run() == 0
    assert job.launches() == 1, "a finished job starts no worker"


def test_C93_a_crash_at_exit_after_all_units_is_success(tmp_path: Path) -> None:
    job = Job(tmp_path, compute=[{"at_exit": True}])
    assert job.run() == 0
    assert job.launches() == 1
    assert job.launches("check") == 0
    assert job.computed() == [u.name for u in job.units]
    assert "complete, aborted at exit (SIGABRT)" in job.log
    record = job.record()
    assert record["aborted_at_exit"] == 1
    assert record["crashed_before_complete"] == 0
    assert record["workers"][0]["signal"] == "SIGABRT"


def test_a_worker_that_fails_after_its_last_unit_is_success(tmp_path: Path) -> None:
    job = Job(tmp_path, compute=[{"die": "error", "after": 4}])
    assert job.run() == 0
    assert "complete, aborted at exit (exit code 1)" in job.log


@pytest.mark.parametrize("torn", [False, True])
def test_C94_a_abort_in_the_middle_computes_only_the_missing_units(
    tmp_path: Path, torn: bool
) -> None:
    job = Job(tmp_path, compute=[{"die": "abort", "after": 2, "torn": torn}])
    assert job.run() == 0
    assert job.computed() == ["m/00", "m/01", "m/02", "m/03"]
    assert job.launches() == 2
    assert job.computed("check") == ["m/01"], "the last finished unit is recomputed"
    assert "trust check: m/01 agrees" in job.log
    record = job.record()
    assert [w["kind"] for w in record["workers"]] == ["compute", "check", "compute"]
    assert record["workers"][0]["units_finished"] == ["m/00", "m/01"]
    assert record["workers"][2]["retry"] == 1
    assert record["workers"][2]["units_requested"] == 2
    assert record["crashed_before_complete"] == 1
    assert record["unchecked"] == []
    job.assert_as_unbroken()


def test_C94_b_the_same_crash_every_time_stops_after_three(tmp_path: Path) -> None:
    job = Job(tmp_path, compute_always={"die": "abort", "die_at": "m/01"})
    assert job.run() == 1
    # One worker that finished m/00, then three that finished nothing.
    assert NO_PROGRESS_LIMIT == 3
    assert job.launches() == 1 + NO_PROGRESS_LIMIT
    assert job.launches("check") == 1
    assert "finished no unit" in job.log and "m/01" in job.log
    assert job.computed() == ["m/00"]


def test_crashes_with_progress_stop_at_the_limit_of_ten(tmp_path: Path) -> None:
    job = Job(tmp_path, units=14, compute_always={"die": "kill", "after": 1})
    assert job.run() == 1
    assert job.launches() == CRASH_LIMIT
    assert job.launches("check") == CRASH_LIMIT
    assert f"{CRASH_LIMIT} workers crashed" in job.log and "m/10" in job.log
    assert job.record()["crashed_before_complete"] == CRASH_LIMIT
    # The next run has its own limits and keeps the record of this one.
    job.plan()
    assert job.run() == 0
    assert job.record()["runs"] == 2
    assert job.record()["crashed_before_complete"] == CRASH_LIMIT


@pytest.mark.parametrize(
    ("die", "says"),
    [
        ("exit0", "exited with code 0 but left units unfinished"),
        ("error", "exit code 1"),
        # What a shell reports for an abort is an exit code like any other, not success.
        ("exit134", "exit code 134"),
    ],
)
def test_C94_c_d_an_ordinary_exit_with_a_unit_missing_fails_at_once(
    tmp_path: Path, die: str, says: str
) -> None:
    job = Job(tmp_path, compute=[{"die": die, "after": 3}])
    assert job.run() == 1
    assert job.launches() == 1
    assert job.launches("check") == 0
    assert says in job.log and "m/03" in job.log
    assert job.record()["workers"][0]["outcome"] == "failed"
    assert job.record()["retries"] == 0


def test_a_unit_unmarked_by_a_worker_is_not_success(tmp_path: Path) -> None:
    job = Job(tmp_path)
    write_unit(job.root / "m" / "00", KEY, job_table())
    job.plan(compute=[{"unmark": "m/00"}])
    assert job.run() == 1
    assert "lost their mark" in job.log and "m/00" in job.log


def test_C94_e_a_result_that_differs_when_recomputed_stops_the_run(tmp_path: Path) -> None:
    job = Job(tmp_path, compute=[{"die": "abort", "after": 2}], check=[{"shift": 1e-5}])
    assert job.run() == 1
    assert job.launches() == 1
    assert "trust check of m/01: recomputed result differs" in job.log
    assert (job.root / "m" / "01" / DISTRUSTED).exists()
    # Running again must not quietly accept the unit it distrusted.
    job.plan()
    assert job.run() == 1
    assert job.launches() == 0
    assert "m/01" in job.messages[-1]


def test_a_recomputation_within_the_tolerance_agrees(tmp_path: Path) -> None:
    job = Job(tmp_path, compute=[{"die": "abort", "after": 2}], check=[{"shift": 1e-8}])
    assert job.run() == 0


def test_a_check_worker_that_crashes_at_exit_still_counts(tmp_path: Path) -> None:
    job = Job(tmp_path, compute=[{"die": "abort", "after": 2}], check=[{"at_exit": True}])
    assert job.run() == 0
    assert job.record()["aborted_at_exit"] == 1
    job.assert_tidy()


def test_a_check_that_never_ran_is_done_on_the_next_run(tmp_path: Path) -> None:
    job = Job(
        tmp_path,
        compute=[{"die": "abort", "after": 2}],
        check_always={"die": "abort"},
    )
    assert job.run() == 1
    assert job.launches("check") == NO_PROGRESS_LIMIT
    assert job.record()["unchecked"] == ["m/01"]
    job.plan(check=[{"shift": 1e-5}])
    assert job.run() == 1
    assert job.launches() == 0, "the pending check comes before new work"
    assert "recomputed result differs" in job.log


@pytest.mark.parametrize("die", ["error", "exit0"])
def test_a_check_worker_that_fails_stops_the_run(tmp_path: Path, die: str) -> None:
    job = Job(tmp_path, compute=[{"die": "abort", "after": 2}], check=[{"die": die}])
    assert job.run() == 1
    assert job.launches() == 1
    assert "without recomputing it" in job.log and "m/01" in job.log


def spoil_mark(job: Job) -> None:
    (job.root / "m" / "01" / MARK).unlink()


def spoil_cut(job: Job) -> None:
    path = job.root / "m" / "01" / "t.parquet"
    path.write_bytes(path.read_bytes()[:-7])


def spoil_byte(job: Job) -> None:
    path = job.root / "m" / "01" / "t.parquet"
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(bytes(content))


def spoil_key(job: Job) -> None:
    path = job.root / "m" / "01" / MARK
    mark = json.loads(path.read_text())
    mark["key"]["commit"] = "another"
    path.write_text(json.dumps(mark))


@pytest.mark.parametrize(
    ("spoil", "code", "says"),
    [
        (spoil_mark, 0, "3 already complete"),
        (spoil_cut, 1, "bytes"),
        (spoil_byte, 1, "SHA-256"),
        (spoil_key, 1, "refusing"),
    ],
)
def test_C95_damaged_units_are_never_read_as_valid(
    tmp_path: Path, spoil, code: int, says: str
) -> None:
    job = Job(tmp_path)
    assert job.run() == 0
    spoil(job)
    job.plan()
    assert job.run() == code
    assert says in job.log and "m/01" in job.log + str(job.computed())
    if code:
        assert job.launches() == 0
    else:
        assert job.computed()[4:] == ["m/01"]
        job.assert_as_unbroken()


def test_C95_other_settings_are_refused_before_any_worker(tmp_path: Path) -> None:
    job = Job(tmp_path)
    write_unit(job.root / "m" / "02", Key("c0ffee", "settings-2", "inputs-1"), job_table())
    assert job.run() == 1
    assert job.launches() == 0
    assert "settings_hash" in job.log


def job_table() -> dict[str, pl.DataFrame]:
    return {"t": pl.DataFrame({"v": [1.0]})}


# For each compute worker in turn: after how many new units it dies (None: it does not).
schedules = st.lists(
    st.tuples(st.one_of(st.none(), st.integers(0, 3)), st.booleans(), st.booleans()),
    max_size=13,
)


@settings(deadline=None, max_examples=25)
@given(units=st.integers(1, 12), schedule=schedules)
def test_C94_any_crash_schedule_ends_as_the_rules_say(units: int, schedule: list) -> None:
    missing, streak, crashes, succeeds = units, 0, 0, True
    plan = []
    ran = [*schedule, (None, False, False)]
    for after, torn, at_exit in ran:
        step: dict = {"at_exit": at_exit}
        if after is not None:
            step.update(die="kill", after=after, torn=torn)
        plan.append(step)
    for launches, (after, _, _) in enumerate(ran, start=1):  # noqa: B007
        if after is None or after >= missing:
            missing = 0
            break
        missing -= after
        crashes += 1  # noqa: SIM113
        streak = 0 if after else streak + 1
        if streak == NO_PROGRESS_LIMIT or crashes == CRASH_LIMIT:
            succeeds = False
            break
    with tempfile.TemporaryDirectory() as temp:
        job = Job(Path(temp), units=units, compute=plan)
        assert job.run() == (0 if succeeds else 1)
        assert job.launches() == launches
        # No unit is computed twice, and success means every one of them exactly once.
        done = job.computed()
        assert done == [u.name for u in job.units][: units - missing]
        if succeeds:
            job.assert_as_unbroken()
            job.assert_tidy()


def test_units_that_cannot_be_told_apart_are_refused(tmp_path: Path) -> None:
    for names in (["a", "a"], ["a", "a/b"], [".a"], ["a/../b"], ["run.json"], [""]):
        with pytest.raises(ValueError):
            supervise([Unit(name, KEY) for name in names], ["false"], tmp_path)


def test_recomputed_results_are_compared_value_by_value() -> None:
    def table(**columns: object) -> dict[str, pl.DataFrame]:
        return {"t": pl.DataFrame(columns)}

    base = table(k=["a", "b"], v=[1.0, None], nested=[[1e-9, 2.0], [3.0]])
    assert _difference(base, base) is None
    close = table(k=["a", "b"], v=[1.0 + 9e-7, None], nested=[[1e-9, 2.0], [3.0]])
    assert _difference(base, close) is None
    for other, column in (
        (table(k=["a", "c"], v=[1.0, None], nested=[[1e-9, 2.0], [3.0]]), "k"),
        (table(k=["a", "b"], v=[1.0 + 3e-6, None], nested=[[1e-9, 2.0], [3.0]]), "v"),
        (table(k=["a", "b"], v=[1.0, 0.0], nested=[[1e-9, 2.0], [3.0]]), "v"),
        (table(k=["a", "b"], v=[1.0, None], nested=[[1.1e-9, 2.0], [3.0]]), "nested"),
        (table(k=["a", "b"], v=[1.0, None], nested=[[1e-9], [2.0, 3.0]]), "nested"),
        (table(k=["a", "b"], v=[1.0, None]), "columns"),
    ):
        assert column in _difference(base, other)
    assert "tables" in _difference(base, {})


# The two columns near zero are 1e-9 apart, the two near one 1e-3.
@pytest.mark.parametrize(
    ("values", "add", "code_with_floor"),
    [([2e-9, 2e-9], 1e-9, 0), ([1.0, 1.0], 1e-3, 1)],
    ids=["near zero", "near one"],
)
def test_C99_the_floor_forgives_rounding_near_zero_only(
    tmp_path: Path, values: list[float], add: float, code_with_floor: int
) -> None:
    for floor, code in ((0.0, 1), (1e-6, code_with_floor)):
        home = tmp_path / str(floor)
        home.mkdir()
        job = Job(home, values=values, compute=[{"die": "abort", "after": 2}], check=[{"add": add}])
        assert job.run(absolute_tolerance=floor) == code, job.log
        assert job.launches("check") == 1
        if code:
            assert "recomputed result differs: table t, column v" in job.log
            assert (job.root / "m" / "01" / DISTRUSTED).exists()
        else:
            assert "trust check: m/01 agrees" in job.log
            assert not (job.root / "m" / "01" / DISTRUSTED).exists()


finite = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e12, max_value=1e12)
# A second number that is often close to the first, at any size.
pairs = st.one_of(
    st.tuples(finite, finite),
    st.tuples(finite, st.floats(-3e-6, 3e-6)).map(lambda p: (p[0], p[0] * (1 + p[1]))),
    st.tuples(st.floats(-1e-5, 1e-5), st.floats(-1e-5, 1e-5)),
)


@settings(max_examples=2000)
@given(pair=pairs, floor=st.one_of(st.just(0.0), st.just(1e-6), st.floats(0.0, 1e3)))
def test_C99_two_numbers_agree_exactly_by_the_rule(pair: tuple[float, float], floor: float) -> None:
    x, y = pair
    agree = abs(x - y) <= max(TRUST_TOLERANCE * max(abs(x), abs(y)), floor)
    for a, b in ((x, y), (y, x)):
        assert _same(pl.Series([a]), pl.Series([b]), floor) == agree


# A worker whose units are computed by pool_map. plan.json names the unit at which
# one pool child dies (how: "kill" or "abort", at most "times" times) or raises
# (how: "raise", or "raise-odd" for an error that cannot be rebuilt from a pickle).
# With "stubborn", the other children ignore SIGTERM and stay busy.
POOL_WORKER = """
import hashlib, json, os, resource, signal, sys, time
from pathlib import Path
import polars as pl
from cvml.checkpoint import write_unit
from cvml.supervise import pool_map, read_task

# No core dumps, here and in the pool children.
hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))


class Odd(Exception):
    def __init__(self, what, where):
        super().__init__(f"{what} {where}")


def compute(item):
    home, unit, index, payload = item
    home = Path(home)
    plan = json.loads((home / "plan.json").read_text())
    with (home / "children").open("a") as handle:
        handle.write(f"{os.getpid()}\\n")
    deaths = plan.get("deaths", {}).get(unit, 0)
    mark = home / ("died-" + unit.replace("/", "-"))
    died = mark.stat().st_size if mark.exists() else 0
    if deaths and index == 0:
        if plan["how"] == "raise":
            raise ValueError("planned failure in a pool child")
        if plan["how"] == "raise-odd":
            raise Odd("planned failure", "in a pool child")
        if died < deaths:
            while plan.get("stubborn") and not (home / "stubborn").exists():
                time.sleep(0.01)
            with mark.open("a") as handle:
                handle.write("x")
            if plan["how"] == "abort":
                os.abort()
            os.kill(os.getpid(), signal.SIGKILL)
    elif deaths and plan.get("stubborn") and index == 1 and not died:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        (home / "stubborn").write_text(str(os.getpid()))
        time.sleep(600)
    digest = hashlib.sha256(f"{unit} {index}".encode()).digest()
    return (digest[0] + 1) / 7


if __name__ == "__main__":
    home, task = sys.argv[1], read_task(sys.argv[-1])
    payload = json.loads((Path(home) / "plan.json").read_text()).get("payload", 0)
    for unit in task.units:
        items = [(home, unit.name, index, bytes(payload)) for index in range(6)]
        values = pool_map(compute, items, processes=2)
        write_unit(task.out / unit.name, unit.key, {"t": pl.DataFrame({"v": values})})
        if task.out == task.root:
            with (Path(home) / "computed").open("a") as handle:
                handle.write(f"compute {unit.name}\\n")
"""

# The job itself: the parent process that supervises and exits with the result.
POOL_JOB = """
import sys
from pathlib import Path
from cvml.checkpoint import Key
from cvml.supervise import Unit, supervise

home, units = Path(sys.argv[1]), int(sys.argv[2])
key = Key("c0ffee", "settings-1", "inputs-1")
command = [sys.executable, str(home / "worker.py"), str(home)]
sys.exit(supervise([Unit(f"m/{i:02d}", key) for i in range(units)], command, home / "out"))
"""

# C98: every case ends within this many seconds.
TIME_LIMIT = 60


class PoolJob(Job):
    def __init__(self, home: Path, units: int = 4, **plan: object) -> None:
        super().__init__(home, units, **plan)
        (home / "worker.py").write_text(POOL_WORKER)
        (home / "job.py").write_text(POOL_JOB)
        self.output = ""

    def start(self) -> subprocess.Popen[bytes]:
        command = [sys.executable, str(self.home / "job.py"), str(self.home), str(len(self.units))]
        with (self.home / "job.log").open("w") as handle:
            return subprocess.Popen(
                command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
            )

    def wait(self, job: subprocess.Popen[bytes]) -> int:
        try:
            return job.wait(timeout=TIME_LIMIT)
        finally:
            self.output = (self.home / "job.log").read_text()
            if job.poll() is None:
                # The workers have sessions of their own: SIGTERM makes the
                # supervisor end them before it goes.
                job.terminate()
                try:
                    job.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid, signal.SIGKILL)
                    job.wait()

    def run(self) -> int:
        return self.wait(self.start())

    def outcomes(self) -> list[tuple[str, str, str | None]]:
        return [(w["kind"], w["outcome"], w["signal"]) for w in self.record()["workers"]]

    def survivors(self) -> list[int]:
        """Pool children still alive; they are killed, so that no test leaves any."""
        alive = []
        for pid in {int(line) for line in (self.home / "children").read_text().split()}:
            deadline = time.monotonic() + 5
            while _alive(pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            if _alive(pid):
                alive.append(pid)
                os.kill(pid, signal.SIGKILL)
        return alive

    def assert_as_unbroken(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            unbroken = PoolJob(Path(temp), units=len(self.units))
            assert unbroken.run() == 0, unbroken.output
            for name, table in unbroken.results().items():
                assert_frame_equal(self.results()[name], table)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize(
    ("how", "payload"),
    [("kill", 0), ("abort", 0), ("kill", 4_000_000)],
    ids=["kill", "abort", "big"],
)
def test_C98_a_pool_child_that_dies_once_is_retried(tmp_path: Path, how: str, payload: int) -> None:
    job = PoolJob(tmp_path, how=how, deaths={"m/01": 1}, payload=payload)
    assert job.run() == 0, job.output
    assert job.outcomes() == [
        ("compute", "crashed before complete", "SIGABRT"),
        ("check", "complete", None),
        ("compute", "complete", None),
    ]
    assert job.computed() == ["m/00", "m/01", "m/02", "m/03"]
    assert "pool_map: a child process died" in job.output
    assert job.survivors() == []
    job.assert_as_unbroken()
    job.assert_tidy()


def test_C98_a_pool_child_that_dies_every_time_stops_after_three(tmp_path: Path) -> None:
    job = PoolJob(tmp_path, how="kill", deaths={"m/01": 99})
    assert job.run() == 1, job.output
    compute = [w for w in job.outcomes() if w[0] == "compute"]
    assert compute == [("compute", "crashed before complete", "SIGABRT")] * (1 + NO_PROGRESS_LIMIT)
    assert job.computed() == ["m/00"]
    assert "finished no unit" in job.output and "m/01" in job.output
    assert job.survivors() == []


@pytest.mark.parametrize(
    ("how", "shown"),
    [
        ("raise", "ValueError: planned failure in a pool child"),
        ("raise-odd", "RuntimeError: Odd: planned failure in a pool child"),
    ],
)
def test_C98_an_error_in_the_function_fails_at_once_and_is_shown(
    tmp_path: Path, how: str, shown: str
) -> None:
    job = PoolJob(tmp_path, how=how, deaths={"m/01": 1})
    assert job.run() == 1, job.output
    assert job.outcomes() == [("compute", "failed", None)]
    assert job.record()["workers"][0]["exit_code"] == 1
    assert shown in job.output
    assert "failed with exit code 1" in job.output
    assert "pool_map: a child process died" not in job.output
    assert job.survivors() == []


def test_C98_no_pool_child_outlives_the_aborted_worker(tmp_path: Path) -> None:
    job = PoolJob(tmp_path, units=1, how="kill", deaths={"m/00": 1}, stubborn=True)
    assert job.run() == 0, job.output
    assert int((tmp_path / "stubborn").read_text()) > 0
    assert job.survivors() == []


def test_C98_each_worker_leads_a_process_group_of_its_own(tmp_path: Path) -> None:
    job = Job(tmp_path, units=1)
    with (tmp_path / "worker.py").open("a") as handle:
        handle.write("(home / 'group').write_text(f'{os.getpgrp()} {os.getpid()}')\n")
    assert job.run() == 0
    group, pid = (tmp_path / "group").read_text().split()
    assert group == pid and int(group) != os.getpgrp()


# A pool worker that is killed with SIGKILL while its pool is at work. plan.json:
#   when: "busy" (the other children are in their task) or "idle" (they are done)
#   stubborn: the children that stay ignore SIGTERM
#   times: how many workers are killed this way
# Each worker first writes down which processes of earlier workers are alive.
KILLED_WORKER = """
import json, os, signal, subprocess, sys, time
from pathlib import Path
import polars as pl
from cvml.checkpoint import write_unit
from cvml.supervise import pool_map, read_task


def alive_in(groups):
    listed = subprocess.run(
        ["ps", "-A", "-o", "pid=,pgid=,stat=,command="], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [line for line in listed if line.split()[1] in groups]


def compute(item):
    home, index, stays, busy, stubborn = item
    home = Path(home)
    with (home / "children").open("a") as handle:
        handle.write(f"{os.getpid()}\\n")
    if stays:
        if index == 0:
            # Once both children are at work (or done), kill the worker.
            while not (home / "ready").exists():
                time.sleep(0.01)
            if not busy:
                time.sleep(0.5)
            os.kill(os.getppid(), signal.SIGKILL)
        else:
            if stubborn:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            (home / "ready").write_text("")
        if busy:
            time.sleep(600)
    return index


if __name__ == "__main__":
    home, task = Path(sys.argv[1]), read_task(sys.argv[-1])
    plan = json.loads((home / "plan.json").read_text())
    workers = home / "workers"
    earlier = workers.read_text().split() if workers.exists() else []
    with (home / "seen").open("a") as handle:
        handle.write(json.dumps(alive_in(set(earlier))) + "\\n")
    with workers.open("a") as handle:
        handle.write(f"{os.getpid()}\\n")
    kill = task.out == task.root and len(earlier) < plan["times"]
    if not kill and Path("/proc/self/cgroup").exists():
        # On the box: every process of the job while this worker runs.
        cgroup = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        procs = Path("/sys/fs/cgroup" + cgroup) / "cgroup.procs"
        if procs.exists() and ".service" in cgroup:
            pids = ",".join(procs.read_text().split())
            ps = ["ps", "-o", "pid=,ppid=,pgid=,rss=,stat=,command=", "-p", pids]
            print(f"processes of {cgroup} as worker {os.getpid()} runs:", flush=True)
            subprocess.run(ps, check=False)
    for unit in task.units:
        (home / "ready").unlink(missing_ok=True)
        items = [(str(home), i, kill, plan["when"] == "busy", plan["stubborn"]) for i in range(2)]
        values = [float(v) for v in pool_map(compute, items, processes=2)]
        write_unit(task.out / unit.name, unit.key, {"t": pl.DataFrame({"v": values})})
"""


class KilledJob(PoolJob):
    def __init__(self, home: Path, units: int = 2, **plan: object) -> None:
        super().__init__(home, units, **plan)
        (home / "worker.py").write_text(KILLED_WORKER)

    def seen(self) -> list[list[str]]:
        """For every worker: the processes of earlier workers alive as it started."""
        return [json.loads(line) for line in (self.home / "seen").read_text().splitlines()]


@pytest.mark.parametrize(
    ("when", "stubborn"),
    [("idle", False), ("busy", False), ("busy", True), ("idle", True)],
    ids=["idle", "busy", "busy-ignores-SIGTERM", "idle-ignores-SIGTERM"],
)
def test_C98_d_a_killed_worker_leaves_no_process_behind(
    tmp_path: Path, when: str, stubborn: bool
) -> None:
    job = KilledJob(tmp_path, when=when, stubborn=stubborn, times=1)
    assert job.run() == 0, job.output
    assert job.outcomes() == [
        ("compute", "crashed before complete", "SIGKILL"),
        ("compute", "complete", None),
    ]
    assert job.seen() == [[], []]
    assert "ending the processes the worker left behind" in job.output
    # The resource tracker was not killed before it could clean up.
    assert "Traceback" not in job.output
    assert job.survivors() == []
    print(job.output)


def test_C98_d_a_worker_killed_every_time_leaves_nothing_behind(tmp_path: Path) -> None:
    job = KilledJob(tmp_path, when="busy", stubborn=False, times=99)
    assert job.run() == 1, job.output
    assert job.outcomes() == [("compute", "crashed before complete", "SIGKILL")] * 3
    assert job.seen() == [[], [], []]
    assert job.survivors() == []


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_an_interrupted_supervisor_ends_the_whole_group(tmp_path: Path, number: int) -> None:
    job = PoolJob(tmp_path, units=1, how="kill", deaths={"m/00": 1}, stubborn=True)
    # The child that would die waits for a file nobody writes: the pool stays busy.
    (tmp_path / "worker.py").write_text(
        POOL_WORKER.replace('(home / "stubborn").exists()', '(home / "never").exists()')
    )
    running = job.start()
    deadline = time.monotonic() + TIME_LIMIT
    while not (tmp_path / "stubborn").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert (tmp_path / "stubborn").exists()
    running.send_signal(number)
    assert job.wait(running) != 0
    assert job.survivors() == []
    assert not job.computed()


# A worker that leaves processes behind, however it ends. plan.json lists for each
# launch how many of them ignore SIGTERM or not, and how the worker ends.
LEAVING_WORKER = """
import json, os, resource, signal, subprocess, sys
from pathlib import Path
import polars as pl
from cvml.checkpoint import write_unit
from cvml.supervise import read_task

hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
resource.setrlimit(resource.RLIMIT_CORE, (0 if hard == 0 else 1, hard))


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def ignore_term():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


home, task = Path(sys.argv[1]), read_task(sys.argv[-1])
plan = json.loads((home / "plan.json").read_text())["launches"]
left = home / "left"
earlier = [int(pid) for pid in left.read_text().split()] if left.exists() else []
with (home / "seen").open("a") as handle:
    handle.write(f"{sum(map(alive, earlier))}\\n")
launch = (home / "seen").read_text().count("\\n") - 1
# Only compute workers follow the plan; a trust check just computes.
step = {"leave": [], "end": "done"}
if task.out == task.root:
    with (home / "computes").open("a") as handle:
        handle.write("x")
    number = (home / "computes").stat().st_size - 1
    if number < len(plan):
        step = plan[number]
for stubborn in step["leave"]:
    child = subprocess.Popen(["sleep", "600"], preexec_fn=ignore_term if stubborn else None)
    with left.open("a") as handle:
        handle.write(f"{child.pid}\\n")
end = step["end"]
for number, unit in enumerate(task.units):
    if number == 1 and end in ("abort", "kill"):
        break
    write_unit(task.out / unit.name, unit.key, {"t": pl.DataFrame({"v": [1.0]})})
if end == "abort":
    os.abort()
if end == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
if end == "error":
    raise RuntimeError("planned failure")
"""


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supervisor, "SETTLE_SECONDS", 0.05)
    monkeypatch.setattr(supervisor, "TERM_SECONDS", 0.3)


@pytest.mark.parametrize("end", ["done", "abort", "kill", "error"])
def test_C98_whatever_ends_the_worker_its_processes_are_ended_first(
    tmp_path: Path, quick: None, end: str
) -> None:
    job = Job(tmp_path, units=3, launches=[{"leave": [False, True], "end": end}])
    (tmp_path / "worker.py").write_text(LEAVING_WORKER)
    assert job.run() == 0, job.log
    pids = [int(pid) for pid in (tmp_path / "left").read_text().split()]
    assert len(pids) == 2 and not any(map(_alive, pids))
    # No later worker saw one of them alive.
    assert set((tmp_path / "seen").read_text().split()) == {"0"}


endings = st.lists(
    st.fixed_dictionaries(
        {
            "leave": st.lists(st.booleans(), max_size=3),
            "end": st.sampled_from(["done", "abort", "kill"]),
        }
    ),
    max_size=4,
)


@settings(deadline=None, max_examples=25)
@given(units=st.integers(1, 5), launches=endings)
def test_C98_no_worker_starts_beside_a_process_of_an_earlier_one(
    units: int, launches: list
) -> None:
    with tempfile.TemporaryDirectory() as temp, pytest.MonkeyPatch.context() as patch:
        patch.setattr(supervisor, "SETTLE_SECONDS", 0.05)
        patch.setattr(supervisor, "TERM_SECONDS", 0.2)
        home = Path(temp)
        job = Job(home, units=units, launches=launches)
        (home / "worker.py").write_text(LEAVING_WORKER)
        job.run()
        assert set((home / "seen").read_text().split()) == {"0"}
        left = home / "left"
        assert not left.exists() or not any(_alive(int(pid)) for pid in left.read_text().split())


# How many times a pool child dies at each unit.
death_counts = st.lists(st.sampled_from([0, 0, 0, 1, 2, 3]), min_size=1, max_size=6)


@settings(deadline=None, max_examples=20)
@given(deaths=death_counts)
def test_C98_any_schedule_of_pool_crashes_ends_as_the_rules_say(deaths: list[int]) -> None:
    left, done, streak, crashes, succeeds = list(deaths), 0, 0, 0, True
    while True:
        finished = 0
        while done < len(left) and not left[done]:
            done, finished = done + 1, finished + 1
        if done == len(left):
            break
        left[done] -= 1
        crashes += 1
        streak = 0 if finished else streak + 1
        if streak == NO_PROGRESS_LIMIT or crashes == CRASH_LIMIT:
            succeeds = False
            break
    with tempfile.TemporaryDirectory() as temp:
        plan = {f"m/{i:02d}": count for i, count in enumerate(deaths)}
        job = PoolJob(Path(temp), units=len(deaths), how="kill", deaths=plan)
        assert job.run() == (0 if succeeds else 1), job.output
        assert job.record()["crashed_before_complete"] == crashes
        assert job.computed() == [u.name for u in job.units][:done]
        assert job.survivors() == []
        if succeeds:
            job.assert_as_unbroken()


def test_pool_map_keeps_the_order_of_the_items() -> None:
    assert pool_map(abs, range(-20, 0), processes=3) == list(range(20, 0, -1))
    assert pool_map(abs, [], processes=2) == []


def test_pool_map_passes_the_error_of_the_function_on() -> None:
    with pytest.raises(ValueError, match="invalid literal for int"):
        pool_map(int, ["1", "x", "3"], processes=2)


def test_the_supervisor_imports_no_torch() -> None:
    code = "import sys, cvml.supervise; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# One short GPU job: a tiny net on the card, its predictions kept as the unit.
GPU_WORKER = """
import os, sys
import polars as pl
import torch
from cvml.checkpoint import write_unit
from cvml.supervise import read_task

torch.cuda.set_per_process_memory_fraction(float(os.environ["CVML_GPU_FRACTION"]))
torch.set_num_threads(int(os.environ.get("CVML_THREADS", "4")))
task = read_task(sys.argv[-1])
for unit in task.units:
    torch.manual_seed(int(unit.name.split("/")[-1]))
    x = torch.randn(4096, 16, device="cuda")
    y = x[:, :4].sum(dim=1, keepdim=True)
    net = torch.nn.Sequential(
        torch.nn.Linear(16, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)
    ).cuda()
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for _ in range(100):
        loss = torch.nn.functional.mse_loss(net(x), y)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        values = net(x).squeeze(1).cpu().numpy()
    write_unit(task.out / unit.name, unit.key, {"prediction": pl.DataFrame({"v": values})})
"""


@pytest.mark.skipif(
    "CVML_GPU_FRACTION" not in os.environ, reason="needs the GPU: box run <task> --gpu"
)
def test_C96_sixty_short_gpu_workers_in_a_row(tmp_path: Path) -> None:
    root = Path(os.environ.get("CVML_OUT", tmp_path)) / "c96" / tmp_path.name
    worker = tmp_path / "gpu_worker.py"
    worker.write_text(GPU_WORKER)
    units = [Unit(f"gpu/{i:02d}", KEY) for i in range(60)]
    codes = [supervise([unit], [sys.executable, str(worker)], root) for unit in units]
    record = json.loads((root / "run.json").read_text())
    print(
        f"C96: {len(record['workers'])} workers, aborted at exit {record['aborted_at_exit']}, "
        f"crashed before complete {record['crashed_before_complete']}, "
        f"retries {record['retries']}, exit codes of the supervisor {sorted(set(codes))}, "
        f"record {root / 'run.json'}"
    )
    assert codes == [0] * 60
    for unit in units:
        assert load_unit(root / unit.name, unit.key)["prediction"].height == 4096
