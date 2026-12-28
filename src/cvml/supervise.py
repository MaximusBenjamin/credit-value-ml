"""Run a long job as worker processes and judge it by its completion marks.

The GPU stack can abort while Python shuts down, after the work is done, so an
exit code alone proves nothing. :func:`supervise` starts one worker for the
units that have no mark, waits, and looks at the marks. It never imports PyTorch
and never touches the GPU.

A worker is a Python program. It is run directly, not through a shell, with the
path of a task file as its last argument::

    task = read_task(sys.argv[-1])
    for unit in task.units:
        tables = compute(unit.name, task.root)  # earlier units are under root
        write_unit(task.out / unit.name, unit.key, tables)

It computes every unit it is given and writes under ``task.out``, which differs
from ``task.root`` only when a unit is recomputed for the trust check. A worker
that uses several processes does so with :func:`pool_map`, so that a crash of
one of them is a crash of the worker.

Every worker runs in its own process group. Once it has ended, for whatever
reason, whatever is left of the group is ended before the marks are read or
another worker starts: the idle pool processes of a killed worker would otherwise
live on and keep their memory beside the next one. A process that leaves the
group (with a session of its own) is not found.

===================  ============  ==============================================
Worker ended         Marks         Supervisor
===================  ============  ==============================================
any way              all valid     success
by a signal          some missing  new worker for the missing units
with exit code 0     some missing  fails: a bug
with another code    some missing  fails: it would fail again
===================  ============  ==============================================
"""

import contextlib
import json
import multiprocessing
import os
import pickle
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import polars as pl

from cvml.checkpoint import (
    NAME,
    CheckpointError,
    Key,
    distrust,
    leaves,
    load_unit,
    read_mark,
)

RUN_LOG = "run.json"
# Stop after this many workers in a row that finished no new unit, ...
NO_PROGRESS_LIMIT = 3
# ... or after this many workers in one run that crashed before they were done.
CRASH_LIMIT = 10
TRUST_TOLERANCE = 1e-6
# Seconds for what a worker started: to end by itself, then after SIGTERM, then
# after SIGKILL.
SETTLE_SECONDS = 1.0
TERM_SECONDS = 5.0
KILL_SECONDS = 30.0

COMPLETE = "complete"
ABORTED_AT_EXIT = "complete, aborted at exit"
CRASHED = "crashed before complete"
FAILED = "failed"


@dataclass(frozen=True)
class Unit:
    """One unit of work: its folder below the root (may contain ``/``) and its key."""

    name: str
    key: Key


@dataclass(frozen=True)
class Task:
    """What one worker is asked to do."""

    root: Path
    out: Path
    units: tuple[Unit, ...]


def read_task(path: str | Path) -> Task:
    """The task of a worker, from the file named by its last argument.

    ``path`` is that JSON file. Returns a :class:`Task`. Raises :class:`OSError`,
    :class:`ValueError` or :class:`KeyError` for a file that is not a task.
    """
    raw = json.loads(Path(path).read_text())
    units = tuple(Unit(unit["name"], Key(**unit["key"])) for unit in raw["units"])
    return Task(Path(raw["root"]), Path(raw["out"]), units)


class _Stop(Exception):
    """The run cannot succeed."""


def _say(message: str) -> None:
    print(message, flush=True)


def pool_map[T, R](function: Callable[[T], R], items: Iterable[T], processes: int) -> list[R]:
    """``function`` of every item, in order, on up to ``processes`` spawned processes.

    ``items`` are passed to ``function`` one at a time, so ``function`` must be
    importable by name, and a script that calls this needs the
    ``if __name__ == "__main__":`` guard. Returns a list of the results.

    If a process dies, this one ends with SIGABRT, which the supervisor counts as a
    crash and retries. An error that ``function`` raises comes out unchanged; one
    that cannot be sent back from a child arrives as a ``RuntimeError`` naming it.
    """
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=processes, mp_context=spawn) as pool:
        try:
            return list(pool.map(partial(_call, function), items))
        except BrokenProcessPool as error:
            # Abort inside the ``with``: leaving it first would wait for the pool.
            _say(f"pool_map: a child process died, aborting this worker: {error}")
            sys.stderr.flush()
            # The others must not live on beside the next worker.
            for child in multiprocessing.active_children():
                child.kill()
            os.abort()


def _call[T, R](function: Callable[[T], R], item: T) -> R:
    """In a pool child: an error the parent could not rebuild would look like a crash."""
    try:
        return function(item)
    except BaseException as error:
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:
            raise RuntimeError(f"{type(error).__qualname__}: {error}") from error
        raise


def supervise(
    units: Sequence[Unit],
    command: Sequence[str],
    root: Path,
    log: Callable[[str], None] = _say,
    *,
    absolute_tolerance: float = 0.0,
) -> int:
    """Finish every unit under ``root``; 0 only when all their marks are valid.

    ``units`` lists what has to be done and ``command`` starts a worker, which gets
    the path of a task file as one more argument. ``log`` takes each line of
    progress. Every worker of every run is recorded in ``root/run.json``, with the
    totals a result needs to report. Returns 0 on success and 1 when the run cannot
    succeed. Raises :class:`ValueError` for unit names that are repeated, unusable or
    nested.

    In the trust check two numbers agree when their difference is at most the larger
    of ``TRUST_TOLERANCE`` times their size and ``absolute_tolerance``. Raise the
    latter only for columns where so small a difference cannot matter, never for
    returns or portfolio weights.
    """
    _check_names(units)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        _Run(tuple(units), tuple(command), root, log, absolute_tolerance).work()
    except (_Stop, CheckpointError) as error:
        log(f"supervise: failed: {error}")
        return 1
    log(f"supervise: success, all {len(units)} units are complete")
    return 0


class _Run:
    def __init__(
        self,
        units: tuple[Unit, ...],
        command: tuple[str, ...],
        root: Path,
        log: Callable[[str], None],
        absolute_tolerance: float,
    ) -> None:
        self.units, self.command, self.root, self.log = units, command, root, log
        self.absolute_tolerance = absolute_tolerance
        path = root / RUN_LOG
        self.record: dict[str, Any] = (
            json.loads(path.read_text()) if path.exists() else {"runs": 0, "workers": []}
        )
        # Units a crashed worker finished last, not yet recomputed. Kept on disk, so
        # that a run that stops before the check does it the next time.
        self.record.setdefault("unchecked", [])
        self.record["runs"] += 1
        self.crashes = 0
        self.started = 0

    def work(self) -> None:
        missing = self.unfinished(self.units, self.root)
        self.log(
            f"supervise: {len(self.units)} units, {len(self.units) - len(missing)} already complete"
        )
        self.save()
        for unit in self.units:
            if unit.name in self.record["unchecked"]:
                if unit in missing:
                    self.record["unchecked"].remove(unit.name)
                    self.save()
                else:
                    self.trust_check(unit)

        no_progress, retry = 0, 0
        while missing:
            code, entry = self.start(missing, self.root, "compute", retry)
            still = self.unfinished(missing, self.root)
            finished = sorted((unit for unit in missing if unit not in still), key=self.finished_ns)
            entry["units_finished"] = [unit.name for unit in finished]
            if not still:
                self.complete(entry, code)
                break
            if code >= 0:
                entry["outcome"] = FAILED
                self.save()
                how = (
                    "exited with code 0 but left units unfinished, which is a bug"
                    if code == 0
                    else f"failed with exit code {code}"
                )
                raise _Stop(f"the worker {how}: {_names(still)}")
            last = finished[-1] if finished else None
            if last:
                self.record["unchecked"].append(last.name)
            self.crashed(entry, code, still)
            if last:
                self.trust_check(last)
            no_progress = 0 if finished else no_progress + 1
            if no_progress == NO_PROGRESS_LIMIT:
                raise _Stop(
                    f"{NO_PROGRESS_LIMIT} workers in a row finished no unit; "
                    f"unfinished: {_names(still)}"
                )
            self.check_crash_limit(still)
            missing, retry = still, retry + 1
        # Every unit once more, also those that were finished before the last worker.
        lost = self.unfinished(self.units, self.root)
        if lost:
            raise _Stop(f"units lost their mark during the run: {_names(lost)}")

    def trust_check(self, unit: Unit) -> None:
        """Recompute ``unit`` in a new process and compare it with what is on disk."""
        scratch = self.root / f".check-{os.getpid()}-{self.started}"
        shutil.rmtree(scratch, ignore_errors=True)
        self.log(f"supervise: trust check: recomputing {unit.name}")
        for retry in range(NO_PROGRESS_LIMIT):
            code, entry = self.start((unit,), scratch, "check", retry)
            if read_mark(scratch / unit.name, unit.key) is not None:
                entry["units_finished"] = [unit.name]
                self.complete(entry, code)
                break
            if code >= 0:
                entry["outcome"] = FAILED
                self.save()
                raise _Stop(
                    f"trust check of {unit.name}: the worker ended with exit code {code} "
                    "without recomputing it"
                )
            self.crashed(entry, code, (unit,))
            self.check_crash_limit((unit,))
        else:
            raise _Stop(
                f"trust check of {unit.name}: {NO_PROGRESS_LIMIT} workers in a row finished no unit"
            )
        difference = _difference(
            load_unit(self.root / unit.name, unit.key),
            load_unit(scratch / unit.name, unit.key),
            self.absolute_tolerance,
        )
        if difference:
            distrust(self.root / unit.name)
            raise _Stop(
                f"trust check of {unit.name}: recomputed result differs: {difference}. "
                f"The unit is marked as distrusted; the recomputed one is in {scratch}"
            )
        shutil.rmtree(scratch)
        self.record["unchecked"].remove(unit.name)
        self.save()
        self.log(f"supervise: trust check: {unit.name} agrees")

    def start(
        self, units: Sequence[Unit], out: Path, kind: str, retry: int
    ) -> tuple[int, dict[str, Any]]:
        """Run one worker to its end. A negative code is the signal that ended it."""
        self.started += 1
        task = self.root / f".task-{os.getpid()}-{self.started}.json"
        task.write_text(
            json.dumps(
                {
                    "root": str(self.root),
                    "out": str(out),
                    "units": [asdict(unit) for unit in units],
                }
            )
        )
        entry: dict[str, Any] = {
            "run": self.record["runs"],
            "kind": kind,
            "start": _now(),
            "end": None,
            "exit_code": None,
            "signal": None,
            "retry": retry,
            "units_requested": len(units),
            "units_finished": [],
            "outcome": None,
        }
        self.record["workers"].append(entry)
        self.save()
        self.log(f"supervise: starting a {kind} worker for {len(units)} units")
        with (
            _interruptible(),
            subprocess.Popen([*self.command, str(task)], start_new_session=True) as worker,
        ):
            try:
                code = worker.wait()
                self.end_group(worker.pid)
            except BaseException:
                # Also when this process is interrupted: the worker's session does
                # not get the terminal's signals.
                _signal_group(worker.pid, signal.SIGKILL)
                raise
        task.unlink(missing_ok=True)
        entry["end"] = _now()
        entry["signal" if code < 0 else "exit_code"] = _signal_name(-code) if code < 0 else code
        self.save()
        return code, entry

    def end_group(self, group: int) -> None:
        """Leave no process of the ended worker's group alive.

        SIGTERM comes first: Python's resource tracker ignores it, and removes the
        semaphores of a killed worker once the processes that hold them are gone.
        """
        if _group_ends(group, SETTLE_SECONDS):
            return
        self.log("supervise: ending the processes the worker left behind")
        _signal_group(group, signal.SIGTERM)
        if _group_ends(group, TERM_SECONDS):
            return
        _signal_group(group, signal.SIGKILL)
        if not _group_ends(group, KILL_SECONDS):
            raise _Stop(f"processes of the ended worker are still alive (process group {group})")

    def complete(self, entry: dict[str, Any], code: int) -> None:
        entry["outcome"] = COMPLETE if code == 0 else ABORTED_AT_EXIT
        self.save()
        if code:
            self.log(f"supervise: {ABORTED_AT_EXIT} ({_ending(code)})")

    def crashed(self, entry: dict[str, Any], code: int, still: Sequence[Unit]) -> None:
        self.crashes += 1
        entry["outcome"] = CRASHED
        self.save()
        self.log(f"supervise: worker {CRASHED} ({_ending(code)}); unfinished: {_names(still)}")

    def check_crash_limit(self, still: Sequence[Unit]) -> None:
        if self.crashes >= CRASH_LIMIT:
            raise _Stop(f"{self.crashes} workers crashed in this run; unfinished: {_names(still)}")

    def unfinished(self, units: Sequence[Unit], root: Path) -> list[Unit]:
        """The units without a mark. Damage and another key raise at once."""
        return [unit for unit in units if read_mark(root / unit.name, unit.key) is None]

    def finished_ns(self, unit: Unit) -> int:
        mark = read_mark(self.root / unit.name, unit.key)
        assert mark is not None
        return mark.finished_ns

    def save(self) -> None:
        workers = self.record["workers"]
        self.record["crashed_before_complete"] = sum(w["outcome"] == CRASHED for w in workers)
        self.record["aborted_at_exit"] = sum(w["outcome"] == ABORTED_AT_EXIT for w in workers)
        self.record["retries"] = sum(w["retry"] > 0 for w in workers)
        partial_file = self.root / f".{RUN_LOG}.{os.getpid()}"
        with partial_file.open("w") as handle:
            json.dump(self.record, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        partial_file.replace(self.root / RUN_LOG)


def _difference(
    first: dict[str, pl.DataFrame],
    second: dict[str, pl.DataFrame],
    absolute_tolerance: float = 0.0,
) -> str | None:
    """What differs between two results: floats beyond the tolerance, anything else at all."""
    if first.keys() != second.keys():
        return f"tables {sorted(first)} against {sorted(second)}"
    for name, table in first.items():
        other = second[name]
        if table.schema != other.schema or table.height != other.height:
            return f"table {name}: other columns or number of rows"
        for column in table.columns:
            pairs = zip(leaves(table[column], column), leaves(other[column], column), strict=True)
            for (label, a), (_, b) in pairs:
                if len(a) != len(b) or not _same(a, b, absolute_tolerance):
                    return f"table {name}, column {label}"
    return None


def _same(a: pl.Series, b: pl.Series, absolute_tolerance: float) -> bool:
    if not a.dtype.is_float():
        return a.equals(b)
    if not a.is_null().equals(b.is_null()):
        return False
    x, y = a.drop_nulls().cast(pl.Float64), b.drop_nulls().cast(pl.Float64)
    scale = pl.DataFrame({"x": x.abs(), "y": y.abs()}).max_horizontal()
    allowed = (TRUST_TOLERANCE * scale).clip(lower_bound=absolute_tolerance)
    return bool(((x - y).abs() <= allowed).all())


def _signal_group(group: int, number: int) -> bool:
    """Send ``number`` to a process group, 0 to only ask; False if it is empty."""
    try:
        os.killpg(group, number)
    except ProcessLookupError:
        return False
    except PermissionError:
        # macOS answers this for a group of processes that ended and are not yet reaped.
        pass
    return True


def _group_ends(group: int, seconds: float) -> bool:
    """Wait up to ``seconds`` for the last process of ``group`` to be gone."""
    deadline = time.monotonic() + seconds
    while _signal_group(group, 0):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


@contextlib.contextmanager
def _interruptible() -> Iterator[None]:
    """Make SIGINT, SIGTERM and SIGHUP raise at once, so that the group is ended too.

    SIGTERM and SIGHUP only where they would otherwise kill this process outright,
    and only in the main thread, the one that may set handlers. Ctrl-C already
    raises, but polars installs a handler for it that restarts system calls: the
    wait for the worker would not return until the worker had ended by itself.
    """

    def stop(number: int, frame: FrameType | None) -> None:
        raise SystemExit(128 + number)

    previous = []
    if threading.current_thread() is threading.main_thread():
        signal.siginterrupt(signal.SIGINT, True)
        for number in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(number) == signal.SIG_DFL:
                previous.append((number, signal.signal(number, stop)))
    try:
        yield
    finally:
        for number, handler in previous:
            signal.signal(number, handler)


def _check_names(units: Sequence[Unit]) -> None:
    names = [unit.name for unit in units]
    if len(set(names)) != len(names):
        raise ValueError("a unit is listed twice")
    folders: set[str] = set()
    for name in names:
        parts = name.split("/")
        if not all(NAME.fullmatch(part) for part in parts) or parts[0] == RUN_LOG:
            raise ValueError(f"not a unit name: {name!r}")
        folders.update("/".join(parts[:i]) for i in range(1, len(parts)))
    if folders & set(names):
        raise ValueError(f"a unit lies inside another: {sorted(folders & set(names))}")


def _names(units: Sequence[Unit]) -> str:
    shown = ", ".join(unit.name for unit in units[:5])
    return shown if len(units) <= 5 else f"{shown} and {len(units) - 5} more"


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _ending(code: int) -> str:
    return _signal_name(-code) if code < 0 else f"exit code {code}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
