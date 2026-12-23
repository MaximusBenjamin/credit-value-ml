"""The supervisor, with real worker processes that die on command."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from cvml.checkpoint import DISTRUSTED, MARK, Key, load_unit, write_unit
from cvml.supervise import CRASH_LIMIT, NO_PROGRESS_LIMIT, Unit, _difference, supervise

KEY = Key("c0ffee", "settings-1", "inputs-1")

# Its plan says, for each launch of each kind, how that worker behaves:
#   die: how it ends after `after` units ("abort", "kill", "error", "exit0", "exit134")
#   unmark: the unit whose mark it removes
#   torn: the death happens while the next unit is being written
#   at_exit: it aborts while Python shuts down
#   shift: added, relative, to every value it computes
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
    values = [(byte + 1) / 7 * (1 + step.get("shift", 0.0)) for byte in digest[:4]]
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

    def run(self) -> int:
        command = [sys.executable, str(self.home / "worker.py"), str(self.home)]
        return supervise(self.units, command, self.root, log=self.messages.append)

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
