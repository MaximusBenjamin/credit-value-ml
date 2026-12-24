"""scripts/box against a fake compute box.

The fake is an ``ssh`` that runs the command on this machine with another home
folder, plus stand-ins for systemd and uv. Everything else is real: git, the
tar transfer, the file locks and the job wrapper. Memory and CPU limits need
the real box; here only the values passed to systemd are checked.
"""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
BOX = ROOT / "scripts" / "box"
GPU_SMOKE = ROOT / "scripts" / "gpu_smoke.py"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

FAKE_SSH = """
import os, sys
args = sys.argv[1:]
while args[0] == "-o":
    args = args[2:]
host, command = args
state = os.environ["FAKE_STATE"]
with open(os.path.join(state, "hosts"), "a") as log:
    log.write(host + "\\n")
env = {
    "HOME": os.environ["FAKE_HOME"],
    "FAKE_STATE": state,
    "PATH": os.environ["FAKE_BIN"] + ":/usr/bin:/bin",
    "PYTHONPATH": os.environ["FAKE_SITE"],
}
os.execve("/bin/sh", ["sh", "-c", command], env)
"""

# Runs a unit detached, as the user manager does: the command, then ExecStopPost.
FAKE_SYSTEMD_RUN = """
import json, os, subprocess, sys
state = os.environ["FAKE_STATE"]
args = sys.argv[1:]
with open(os.path.join(state, "calls"), "a") as log:
    log.write(json.dumps(["systemd-run", *args]) + "\\n")
split = args.index("--")
options, command = args[:split], args[split + 1:]
# Each of these ties the job to the caller, so that it would end with the SSH session.
attached = {"--wait", "--pipe", "--pty", "--scope"} & set(options)
if attached:
    sys.exit(f"not detached: {sorted(attached)}")
unit = options[options.index("--unit") + 1]
props = dict(options[i + 1].split("=", 1) for i, a in enumerate(options) if a == "-p")
supervisor = '''
import json, os, subprocess, sys
unit, command, post, cwd, log, marker = json.loads(sys.argv[1])
with open(log, "a") as out:
    code = subprocess.run(command, cwd=cwd, stdout=out, stderr=out).returncode
    env = dict(os.environ, SERVICE_RESULT="success" if code == 0 else "exit-code",
               EXIT_CODE="exited", EXIT_STATUS=str(code))
    subprocess.run(post, env=env, stdout=out, stderr=out)
os.remove(marker)
'''
marker = os.path.join(state, "units", unit + ".service")
open(marker, "w").close()
log = props["StandardOutput"].removeprefix("append:")
job = [unit, command, props["ExecStopPost"].split(), props["WorkingDirectory"], log, marker]
subprocess.Popen([sys.executable, "-c", supervisor, json.dumps(job)], start_new_session=True,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
"""

FAKE_SYSTEMCTL = """
import fnmatch, json, os, sys
state = os.environ["FAKE_STATE"]
args = sys.argv[1:]
with open(os.path.join(state, "calls"), "a") as log:
    log.write(json.dumps(["systemctl", *args]) + "\\n")
assert args[0] == "--user"
verb, rest = args[1], args[2:]
units = sorted(os.listdir(os.path.join(state, "units")))
if verb == "list-units":
    patterns = [a for a in rest if not a.startswith("-")]
    for unit in units:
        if any(fnmatch.fnmatch(unit, p) for p in patterns):
            print(unit, "loaded active running job")
elif verb == "is-active":
    print("active" if rest[0] in units else "inactive")
    sys.exit(0 if rest[0] in units else 3)
elif verb == "show":
    print("MemoryMax=47244640256")
"""

FAKE_UV = """
import json, os, sys
state = os.environ["FAKE_STATE"]
with open(os.path.join(state, "uv"), "a") as log:
    log.write(json.dumps({"args": sys.argv[1:], "env": dict(os.environ)}) + "\\n")
if os.path.exists(os.path.join(state, "uv-fails")):
    sys.exit(1)
env = os.environ["UV_PROJECT_ENVIRONMENT"]
os.makedirs(os.path.join(env, "bin"))
os.symlink(sys.executable, os.path.join(env, "bin", "python"))
"""

# Lets a test choose the free disk space the box reports (100 GB by default).
FAKE_DISK = """
import collections, os, shutil
def disk_usage(path):
    try:
        with open(os.path.join(os.environ["FAKE_STATE"], "free_gb")) as handle:
            free = float(handle.read())
    except FileNotFoundError:
        free = 100.0
    return collections.namedtuple("usage", "total used free")(0, 0, int(free * 1024**3))
shutil.disk_usage = disk_usage
"""


def write_tool(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)


class FakeBox:
    def __init__(self, base: Path) -> None:
        self.home = base / "home"
        self.state = base / "state"
        self.repo = base / "repo"
        self.root = self.home / "projects" / "credit-value-ml"
        bin_dir, site = base / "bin", base / "site"
        (self.state / "units").mkdir(parents=True)
        write_tool(bin_dir / "ssh", FAKE_SSH)
        write_tool(bin_dir / "systemd-run", FAKE_SYSTEMD_RUN)
        write_tool(bin_dir / "systemctl", FAKE_SYSTEMCTL)
        write_tool(self.home / ".local" / "bin" / "uv", FAKE_UV)
        (bin_dir / "python3").symlink_to(sys.executable)
        site.mkdir()
        (site / "sitecustomize.py").write_text(FAKE_DISK)
        self.env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(base),
            "FAKE_HOME": str(self.home),
            "FAKE_STATE": str(self.state),
            "FAKE_BIN": str(bin_dir),
            "FAKE_SITE": str(site),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        self.repo.mkdir()
        self.git("init", "--quiet")
        self.write("scripts/box", BOX.read_text())
        self.write(".gitignore", "*.ignored\n")
        for name in ("pyproject.toml", "uv.lock", "README.md"):
            self.write(name, f"{name}\n")
        self.write("src/demo.py", "VALUE = 1\n")
        self.write("results/committed.csv", "from the commit\n")
        self.commit()

    def write(self, name: str, text: str) -> None:
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def git(self, *args: str) -> str:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        command = ["git", "-C", str(self.repo), *identity, *args]
        done = subprocess.run(command, env=self.env, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    def commit(self) -> str:
        self.git("add", "--all")
        self.git("commit", "--quiet", "--allow-empty", "-m", "change")
        return self.git("rev-parse", "HEAD")

    @property
    def short(self) -> str:
        return self.git("rev-parse", "HEAD")[:12]

    def box(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(self.repo / "scripts" / "box"), *args],
            env={**self.env, **env},
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def ok(self, *args: str, **env: str) -> str:
        done = self.box(*args, **env)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    def ready(self, *tasks: str) -> None:
        self.ok("env")
        for task in tasks or ("t1",):
            self.ok("sync", task)

    def py(self, task: str, code: str, *flags: str, **env: str) -> str:
        """Start a Python job and return its unit name."""
        output = self.ok("run", task, *flags, "--", "python", "-c", code, **env)
        return output.split("box: started ")[1].split()[0]

    def wait(self, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        while any((self.state / "units").iterdir()):
            assert time.monotonic() < deadline, "jobs did not finish"
            time.sleep(0.05)

    def log(self, unit: str) -> str:
        return next(self.root.glob(f"out/*/*/{unit}.log")).read_text()

    def calls(self) -> list[list[str]]:
        path = self.state / "calls"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def fake(tmp_path: Path) -> Iterator[FakeBox]:
    box = FakeBox(tmp_path)
    yield box
    box.wait()


def files_under(path: Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob("*") if not p.is_dir()}


# -- sync and env -------------------------------------------------------------


@pytest.mark.parametrize("change", ["modified", "staged", "untracked"])
def test_C70_sync_refuses_uncommitted_changes(fake: FakeBox, change: str) -> None:
    fake.write("src/demo.py" if change != "untracked" else "src/new.py", "VALUE = 2\n")
    if change == "staged":
        fake.git("add", "--all")
    done = fake.box("sync", "t1")
    assert done.returncode == 1
    assert "not syncing" in done.stderr
    assert not (fake.state / "hosts").exists(), "nothing may be sent"


def test_sync_sends_exactly_the_commit(fake: FakeBox) -> None:
    fake.write("local.ignored", "never sent\n")
    commit = fake.commit()
    fake.ok("sync", "t1")
    work = fake.root / "work" / "t1" / commit[:12]
    assert files_under(work) == {*fake.git("ls-files").splitlines(), ".commit"}
    assert (work / ".commit").read_text().strip() == commit
    assert "already there" in fake.ok("sync", "t1")


def test_host_comes_from_the_environment(fake: FakeBox) -> None:
    fake.ok("status")
    fake.ok("status", CVML_BOX_HOST="other-host")
    assert (fake.state / "hosts").read_text().split() == ["box", "other-host"]


def remote(fake: FakeBox, verb: str, payload: dict[str, object], data: bytes) -> str:
    """The box side alone, fed the given bytes."""
    env = {"HOME": str(fake.home), "PATH": "/usr/bin:/bin", "FAKE_STATE": str(fake.state)}
    command = [sys.executable, str(BOX), "__remote__", verb, json.dumps(payload)]
    done = subprocess.run(command, input=data, env=env, check=False, capture_output=True)
    assert done.returncode == 1
    return done.stderr.decode()


def test_C74_interrupted_sync_leaves_no_folder(fake: FakeBox) -> None:
    commit = fake.git("rev-parse", "HEAD")
    command = ["git", "-C", str(fake.repo), "archive", "--format=tar", commit]
    tar = subprocess.run(command, check=True, capture_output=True).stdout
    payload: dict[str, object] = {
        "task": "t1",
        "commit": commit,
        "size": len(tar),
        "sha256": hashlib.sha256(tar).hexdigest(),
    }
    # Cut at a block boundary, where a tar reader alone would not notice.
    for length in (0, 512, 1024, len(tar) - 512):
        assert "cut short" in remote(fake, "sync", payload, tar[:length])
        assert list((fake.root / "work" / "t1").iterdir()) == []


def test_C74_failed_env_build_is_not_used_and_is_rebuilt(fake: FakeBox) -> None:
    (fake.state / "uv-fails").touch()
    assert fake.box("env").returncode == 1
    assert not list(fake.root.glob("envs/*/.ready"))
    fake.ok("sync", "t1")
    done = fake.box("run", "t1", "--", "true")
    assert done.returncode == 1 and "box env" in done.stderr
    (fake.state / "uv-fails").unlink()
    fake.ok("env")
    assert len(list(fake.root.glob("envs/*/.ready"))) == 1


def test_env_is_built_once_per_lock_inside_the_project(fake: FakeBox) -> None:
    fake.ok("env")
    fake.ok("env")
    (call,) = [json.loads(line) for line in (fake.state / "uv").read_text().splitlines()]
    assert call["args"] == ["sync", "--locked", "--extra", "gpu", "--no-install-project"]
    for name in ("UV_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "UV_PROJECT_ENVIRONMENT"):
        assert Path(call["env"][name]).is_relative_to(fake.root), name
    fake.write("uv.lock", "new lock\n")
    fake.commit()
    fake.ok("env")
    assert len(list(fake.root.glob("envs/*/.ready"))) == 2


# -- jobs ---------------------------------------------------------------------

PROBE = """
import json, os, demo
names = ["CVML_THREADS", "CVML_GPU_FRACTION", "CVML_ROOT", "CVML_OUT", "CVML_COMMIT",
         "CUDA_VISIBLE_DEVICES", "UV_CACHE_DIR", "CUDA_CACHE_PATH", "TRITON_HOME", "PYTHONPATH",
         "TMPDIR"]
print("probe", json.dumps({**{n: os.environ.get(n) for n in names}, "value": demo.VALUE}))
"""


def probe(fake: FakeBox, unit: str) -> dict[str, str]:
    fake.wait()
    line = next(x for x in fake.log(unit).splitlines() if x.startswith("probe "))
    result: dict[str, str] = json.loads(line.removeprefix("probe "))
    return result


def test_job_environment(fake: FakeBox) -> None:
    fake.ready()
    commit = fake.git("rev-parse", "HEAD")
    plain = probe(fake, fake.py("t1", PROBE))
    work = fake.root / "work" / "t1" / commit[:12]
    assert plain["PYTHONPATH"] == str(work / "src") and plain["value"] == 1
    assert plain["CVML_COMMIT"] == commit
    assert plain["CVML_ROOT"] == str(fake.root)
    assert plain["CVML_OUT"] == str(fake.root / "out" / "t1" / commit[:12])
    assert plain["CVML_THREADS"] == "14"
    assert plain["CVML_GPU_FRACTION"] is None and plain["CUDA_VISIBLE_DEVICES"] == ""
    for name in ("UV_CACHE_DIR", "CUDA_CACHE_PATH", "TRITON_HOME"):
        assert Path(plain[name]).is_relative_to(fake.root), name
    assert Path(plain["TMPDIR"]).is_relative_to(fake.root)
    assert not Path(plain["TMPDIR"]).exists(), "removed after the job"
    gpu = probe(fake, fake.py("t1", PROBE, "--gpu"))
    assert gpu["CVML_GPU_FRACTION"] == "0.8" and gpu["CUDA_VISIBLE_DEVICES"] is None


def test_arguments_reach_the_command_unchanged(fake: FakeBox) -> None:
    fake.ready()
    words = ["a b", "it's", '"quoted"', "$HOME", "x;y", "--gpu", "--", ""]
    code = "import json, sys; print('argv', json.dumps(sys.argv[1:]))"
    output = fake.ok("run", "t1", "--", "python", "-c", code, *words)
    fake.wait()
    log = fake.log(output.split("box: started ")[1].split()[0])
    assert f"argv {json.dumps(words)}" in log
    assert f"command {shlex.join(['python', '-c', code, *words])}" in log


THREADS = """
import json, os
names = ["CVML_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS"]
print("probe", json.dumps({n: os.environ.get(n) for n in names}))
"""


def limits(threads: str, **changed: str) -> dict[str, str]:
    one = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    return {"CVML_THREADS": threads, **one, "POLARS_MAX_THREADS": threads, **changed}


def test_maths_libraries_get_the_thread_limits(fake: FakeBox) -> None:
    fake.ready()
    unit = fake.py("t1", THREADS)
    assert probe(fake, unit) == limits("14")
    line = " ".join(f"{name}={value}" for name, value in limits("14").items())
    assert f"box: {line} (no GPU)\n" in fake.log(unit)


def test_a_thread_limit_set_by_the_command_wins(fake: FakeBox) -> None:
    fake.ready()
    chosen = ["env", "OPENBLAS_NUM_THREADS=3", "POLARS_MAX_THREADS=2"]
    output = fake.ok("run", "t1", "--", *chosen, "python", "-c", THREADS)
    unit = output.split("box: started ")[1].split()[0]
    assert probe(fake, unit) == limits("14", OPENBLAS_NUM_THREADS="3", POLARS_MAX_THREADS="2")


def test_four_threads_when_another_job_runs(fake: FakeBox) -> None:
    fake.ready("t1", "t2")
    first = fake.py("t1", "import time; time.sleep(3)")
    second = fake.py("t2", THREADS)
    assert probe(fake, second) == limits("4")
    assert "CVML_THREADS=14" in fake.log(first)
    assert "CVML_THREADS=4 " in fake.log(second)


def test_C71_two_tasks_run_at_once_in_separate_folders(fake: FakeBox) -> None:
    fake.ready("t1", "t2")
    code = (
        "import os, pathlib, time; r = pathlib.Path('results'); r.mkdir(exist_ok=True);"
        "(r / 'who.txt').write_text(os.environ['CVML_OUT']); time.sleep(1)"
    )
    units = [fake.py(task, code) for task in ("t1", "t2")]
    fake.wait()
    for task, unit in zip(("t1", "t2"), units, strict=True):
        assert unit == f"cvml-{task}-{fake.short}-1"
        written = fake.root / "work" / task / fake.short / "results" / "who.txt"
        assert written.read_text() == str(fake.root / "out" / task / fake.short)


def test_each_job_of_a_commit_gets_its_own_number_and_log(fake: FakeBox) -> None:
    fake.ready()
    units = [fake.py("t1", f"print('job', {n})") for n in (1, 2)]
    assert [u.rsplit("-", 1)[1] for u in units] == ["1", "2"]
    fake.wait()
    assert "job 1\n" in fake.log(units[0]) and "job 2\n" in fake.log(units[1])


def test_C72_limits_passed_to_systemd(fake: FakeBox) -> None:
    fake.ready()
    fake.ok("run", "t1", "--", "true")
    fake.ok("run", "t1", "--heavy", "--", "true")
    fake.wait()
    calls = fake.calls()
    slices = [c for c in calls if "set-property" in c]
    set_slice = "systemctl --user set-property --runtime cvml.slice MemoryMax=44G CPUQuota=1400%"
    assert [" ".join(c) for c in slices] == [set_slice, set_slice]
    for call, memory in zip(
        [c for c in calls if c[0] == "systemd-run"], ("16G", "40G"), strict=True
    ):
        props = [call[i + 1] for i, a in enumerate(call) if a == "-p"]
        assert call[1:4] == ["--user", "--collect", "--slice=cvml.slice"]
        assert {"Nice=10", "MemorySwapMax=0", f"MemoryMax={memory}"} <= set(props)
        assert "LimitCORE=1" in props, "a crash must not write outside the project folder"
    order = [c[0] + " " + c[1] for c in calls if "set-property" in c or c[0] == "systemd-run"]
    assert order == 2 * ["systemctl --user", "systemd-run --user"], "set before each start"


def test_C72_a_memory_kill_is_written_to_the_log(tmp_path: Path) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"memory": "16G", "tmp": str(tmp_path / "none")}))
    env = {"SERVICE_RESULT": "oom-kill", "EXIT_CODE": "killed", "EXIT_STATUS": "KILL"}
    command = [sys.executable, str(BOX), "__end__", str(spec)]
    done = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    assert "out of memory" in done.stdout and "MemoryMax=16G" in done.stdout
    assert "result=oom-kill" in done.stdout


# Records when the job started and stopped running (after any wait for a lock).
TIMED = """
import os, pathlib, time
start = time.time(); time.sleep({seconds})
out = pathlib.Path(os.environ["CVML_OUT"])
(out / "{name}.times").write_text(f"{{start}} {{time.time()}}")
"""


def check_locks(flags: list[tuple[bool, bool]]) -> None:
    """Start one job per (gpu, heavy) pair together; no lock may have two holders."""
    with tempfile.TemporaryDirectory() as base:
        fake = FakeBox(Path(base))
        fake.ready()
        for index, (gpu, heavy) in enumerate(flags):
            chosen = ["--gpu"] * gpu + ["--heavy"] * heavy
            fake.py("t1", TIMED.format(seconds=0.4, name=index), *chosen)
        fake.wait()
        out = fake.root / "out" / "t1" / fake.short
        spans = [
            tuple(map(float, (out / f"{i}.times").read_text().split())) for i in range(len(flags))
        ]
        for (i, a), (j, b) in combinations(enumerate(spans), 2):
            for lock in (0, 1):
                if flags[i][lock] and flags[j][lock]:
                    assert a[1] <= b[0] or b[1] <= a[0], f"jobs {i} and {j} overlapped: {flags}"


@pytest.mark.parametrize("flags", [(True, False), (False, True)], ids=["gpu", "heavy"])
def test_C72_the_second_job_waits_then_runs(flags: tuple[bool, bool]) -> None:
    check_locks([flags, flags])


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=2, max_size=5))
def test_C72_no_lock_ever_has_two_holders(flags: list[tuple[bool, bool]]) -> None:
    # Also shows there is no deadlock: every job finishes.
    check_locks(flags)


def test_C73_job_outlives_the_ssh_call(fake: FakeBox) -> None:
    fake.ready()
    unit = fake.py("t1", "import time; time.sleep(2); print('finished')")
    # `box run` has returned, so its SSH session is over; the job is not.
    assert (fake.state / "units" / f"{unit}.service").exists()
    fake.wait()
    log = fake.log(unit)
    assert "finished\n" in log and "result=success" in log


@pytest.mark.parametrize(("code", "status"), [("print('done')", 0), ("raise SystemExit(3)", 1)])
def test_logs_follow_ends_with_the_job(fake: FakeBox, code: str, status: int) -> None:
    fake.ready()
    unit = fake.py("t1", f"import time; time.sleep(1.5); {code}")
    done = fake.box("logs", "t1", "--follow")
    assert done.returncode == status
    assert f"== {unit}" in done.stdout and "box: end " in done.stdout


def test_logs_defaults_to_the_latest_job(fake: FakeBox) -> None:
    fake.ready()
    first = fake.py("t1", "print('one')")
    fake.wait()
    second = fake.py("t1", "print('two')")
    fake.wait()
    assert f"== {second}" in fake.ok("logs", "t1")
    assert "\none\n" in fake.ok("logs", "t1", first)
    assert fake.box("logs", "t9").returncode == 1


def test_C76_refuses_to_start_below_the_disk_floor(fake: FakeBox) -> None:
    fake.ready()
    (fake.state / "free_gb").write_text("27.9")
    done = fake.box("run", "t1", "--", "true")
    assert done.returncode == 1 and "28 GB required" in done.stderr
    assert not [c for c in fake.calls() if c[0] == "systemd-run"]
    (fake.state / "free_gb").write_text("28.1")
    fake.ok("run", "t1", "--", "true")


def test_C76_the_floor_can_be_raised_but_not_lowered(fake: FakeBox) -> None:
    fake.ready()
    raised = fake.box("run", "t1", "--", "true", CVML_MIN_FREE_GB="1000")
    assert raised.returncode == 1 and "1000 GB required" in raised.stderr
    (fake.state / "free_gb").write_text("5")
    lowered = fake.box("run", "t1", "--", "true", CVML_MIN_FREE_GB="1")
    assert lowered.returncode == 1 and "28 GB required" in lowered.stderr


# -- limits on what is touched ------------------------------------------------


def test_C75_only_cvml_units_and_the_project_folder_are_touched(fake: FakeBox) -> None:
    before = files_under(fake.home)
    fake.ready()
    fake.ok("run", "t1", "--gpu", "--heavy", "--", "true")
    fake.ok("status")
    fake.ok("logs", "t1", "--follow")
    fake.ok("fetch", "t1")
    fake.wait()
    for name in files_under(fake.home) - before:
        assert name.startswith("projects/credit-value-ml/"), name
    calls = fake.calls()
    assert {c[0] for c in calls} == {"systemctl", "systemd-run"}
    for call in calls:
        if call[0] == "systemd-run":
            assert call[call.index("--unit") + 1].startswith("cvml-t1-")
            continue
        verb, rest = call[2], call[3:]
        assert verb in {"set-property", "list-units", "is-active", "show"}, call
        targets = [a for a in rest if not a.startswith("-") and "=" not in a]
        if verb == "show":
            targets = targets[:1]
        assert targets, f"{verb} without a target would reach every unit"
        assert all(t == "cvml.slice" or t.startswith("cvml-") for t in targets), call
    source = BOX.read_text()
    assert "sudo" not in source and "pueue" not in source


@pytest.mark.parametrize("name", ["../t1", "T1", "-x", "a b", "a.b", ""])
def test_bad_task_names_are_refused(fake: FakeBox, name: str) -> None:
    assert fake.box("sync", name).returncode != 0
    assert not (fake.state / "hosts").exists()


# -- fetch --------------------------------------------------------------------

WRITE_RESULTS = """
import os, pathlib
work, out = pathlib.Path("results"), pathlib.Path(os.environ["CVML_OUT"]) / "results"
(work / "dev").mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
(work / "dev" / "table.csv").write_text("a,b\\n")
(out / "from_out.csv").write_text("c\\n")
(work / "just_under.bin").write_bytes(b"x" * 999_999)
(work / "too_big.bin").write_bytes(b"x" * 1_000_000)
(out / "checkpoint.bin").parent.joinpath("..", "model.bin").write_bytes(b"not a result")
(work / "link.csv").symlink_to("/etc/hosts")
"""


def test_fetch_copies_only_small_new_results(fake: FakeBox) -> None:
    fake.ready()
    fake.py("t1", WRITE_RESULTS)
    fake.wait()
    # A later local edit of a committed file must not be overwritten by the old copy.
    commit = fake.git("rev-parse", "HEAD")
    fake.write("results/committed.csv", "edited since\n")
    done = fake.box("fetch", "t1", "--commit", commit[:12])
    assert done.returncode == 0, done.stderr
    assert "too_big.bin" in done.stderr
    assert files_under(fake.repo / "results") == {
        "committed.csv",
        "dev/table.csv",
        "from_out.csv",
        "just_under.bin",
    }
    assert (fake.repo / "results" / "committed.csv").read_text() == "edited since\n"


def test_fetch_says_when_the_commit_never_reached_the_box(fake: FakeBox) -> None:
    fake.ready()
    fake.commit()
    done = fake.box("fetch", "t1")
    assert done.returncode == 1 and "not on the box" in done.stderr


def test_fetch_does_not_follow_a_local_symlink(fake: FakeBox, tmp_path: Path) -> None:
    fake.ready()
    fake.py("t1", "import pathlib; pathlib.Path('results/new.csv').write_text('box')")
    fake.wait()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    (fake.repo / "results" / "new.csv").symlink_to(outside)
    done = fake.box("fetch", "t1")
    assert done.returncode == 1 and "refusing" in done.stderr
    assert outside.read_text() == "keep"


# -- the GPU smoke test -------------------------------------------------------


def smoke(path: Path | None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if path is not None:
        env["PYTHONPATH"] = os.pathsep.join([str(path), str(ROOT / "src")])
    command = [sys.executable, str(GPU_SMOKE)]
    return subprocess.run(command, env=env, check=False, capture_output=True, text=True)


@pytest.mark.parametrize(
    "fake_torch",
    [
        "raise ImportError('no torch')",
        "class cuda:\n    @staticmethod\n    def is_available():\n        return False",
    ],
    ids=["not installed", "no GPU"],
)
def test_C76_gpu_smoke_fails_without_a_gpu(tmp_path: Path, fake_torch: str) -> None:
    (tmp_path / "torch.py").write_text(fake_torch)
    done = smoke(tmp_path)
    assert done.returncode == 1 and "FAILED" in done.stderr


@pytest.mark.skipif("CVML_GPU_FRACTION" not in os.environ, reason="needs a `box run --gpu` job")
def test_C76_gpu_smoke_passes_on_the_box() -> None:
    done = smoke(None)
    assert done.returncode == 0, done.stderr
    assert "torch 2.14.1" in done.stdout and "memory fraction 0.8" in done.stdout
