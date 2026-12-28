# Running on the compute box

All data and computing stay on one Linux machine with a GPU, under `~/projects/credit-value-ml/`.
`scripts/box` sends code there, runs it, shows what it did and brings small results back.

The box is reached with `ssh`, host `box`. Set `CVML_BOX_HOST` to use another name. It needs
`python3`, [uv](https://docs.astral.sh/uv/) at `~/.local/bin/uv`, a Python 3.12, and a systemd user
manager with lingering enabled, so that jobs survive a dropped connection.

The machine used for the study runs Linux inside Windows (WSL), where `nvidia-smi` is in
`/usr/lib/wsl/lib/`. `scripts/box` looks for it there; on a plain Linux machine, change
`NVIDIA_SMI` at the top of the script.

## A normal cycle

`<name>` is a short name for the job (lower-case letters, digits, `-`, `_`). Different names get
different folders, so two people can work at once.

```sh
scripts/box sync <name>                      # send the committed code
scripts/box env                              # build the environment, once per uv.lock
scripts/box run <name> -- pytest -q          # start a job
scripts/box run <name> --gpu -- python scripts/gpu_smoke.py
scripts/box logs <name> -f                   # follow the latest job until it ends
scripts/box status                           # jobs, locks, free disk, GPU memory
scripts/box fetch <name>                     # copy results/ back
```

- `sync` refuses uncommitted or untracked files. It sends exactly one commit.
- `run` uses the commit checked out here, which must have been synced. It returns as soon as the
  job has started. The command after `--` is run as written, not through a shell; use
  `-- bash -c '...'` for pipes or several commands.
- `logs <name>` shows the last 100 lines of the latest job (`-n` for more); name a unit to see
  another one. With `-f` the exit code is 0 only if the job succeeded.
- `fetch` copies files under 1 MB from `results/` in the code folder and `$CVML_OUT/results/` into
  this checkout's `results/`. Files left as they came with the commit are skipped. Use
  `--commit <id>` for an earlier commit.

## Inside a job

The job starts in the code folder of its commit. `python`, `pytest` and the other tools of the
environment are on `PATH`, and `cvml` is imported from that commit's `src/`. Do not run `uv sync`
there: the environment is shared by every job with the same `uv.lock`.

| Variable | Meaning |
|---|---|
| `CVML_ROOT` | the project folder; raw data is in `data/raw/` below it |
| `CVML_OUT` | folder for this commit's logs, checkpoints and large outputs |
| `CVML_COMMIT` | full id of the commit being run |
| `CVML_THREADS` | 14, or 4 if another job was running at the start. Code must apply it |
| `OPENBLAS_NUM_THREADS` | 1 |
| `OMP_NUM_THREADS` | 1 |
| `POLARS_MAX_THREADS` | the same as `CVML_THREADS` |
| `CVML_GPU_FRACTION` | 0.8, only with `--gpu`. GPU code must apply it |

A value set with `env` in the command wins, and a worker that starts a process pool sets
`POLARS_MAX_THREADS` to 1 first, as `tune.py` does.

Without `--gpu` the GPU is hidden from the job (`CUDA_VISIBLE_DEVICES` is empty).

## Limits

All jobs share the slice `cvml.slice`: 44 GB of memory and 14 cores for everyone together. Each job
runs at low priority without swap, and a job that crashes writes no core dump.

| Flags | Memory per job | How many at once |
|---|---|---|
| none | 16 GB | any number, within the slice |
| `--heavy` | 40 GB | one |
| `--gpu` | 16 GB | one, using at most 0.8 of the GPU memory |

A job that needs a busy lock waits for it, and its log says so. A job that passes its memory limit
is killed, and its log says so. `run` refuses to start with less than 28 GB of disk free.
`CVML_MIN_FREE_GB` can raise that floor, to try the refusal, but not lower it.

`box` changes nothing outside the project folder apart from its own `cvml-*` units and
`cvml.slice`. Jobs should do the same.

## Long jobs: completion marks and the supervisor

The GPU stack can abort while Python shuts down, after the work is done. So for a long job the exit
code alone proves nothing: a job is finished when every unit of work has a valid completion mark.

A unit is the smallest part computed on its own: a folder of parquet tables, written and marked by
`cvml.checkpoint.write_unit` and read with `load_unit`. Its mark `DONE.json` holds the key (commit,
settings hash, input hash, folds digest) and the size and SHA-256 of every file.

The job itself is a parent process that calls `cvml.supervise.supervise(units, command, root)` and
exits with what it returns, so that `box logs -f` stays correct. It must not import PyTorch.
`command` starts the worker, which computes the units named in the task file given as its last
argument:

```python
task = read_task(sys.argv[-1])
for unit in task.units:
    write_unit(task.out / unit.name, unit.key, compute(unit.name, task.root))
```

- Run the worker directly (`[sys.executable, ...]`), not through a shell or `uv run`: the signal
  that ends it is how a crash is told from an error.
- A worker that dies by a signal is replaced for the missing units, and the last unit it finished
  is recomputed and compared, value by value. An exit code with units missing fails at once.
- Two numbers agree when their difference is at most 1e-6 times their size, or at most
  `absolute_tolerance`, whichever is larger. The default, 0, is the strict one. Only the runs that
  tune and make signals pass `absolute_tolerance=1e-6`: their columns are log spreads, signals,
  probabilities and losses, and a column near zero can differ by more than its own size from
  rounding alone. Never pass it for tables with returns or portfolio weights.
- It stops after 3 workers in a row that finished nothing, or 10 crashes in one run.
- `<root>/run.json` records every worker and counts the crashes, over all runs.

A worker that needs several processes uses `cvml.supervise.pool_map(function, items, processes)`,
which returns the results in the order of the items. If a pool child dies, the helper kills the
others and ends the worker with SIGABRT, so it is retried like any crash. An error raised by
`function` comes out unchanged: the worker exits with code 1 and there is no retry. (An error that
cannot be sent back from a child arrives as a `RuntimeError` naming it, with the same effect.) Do
not use `multiprocessing.Pool`, which can wait forever for a dead child. The processes are started
with `spawn`, so `function` must be defined at the top level of an importable module or of the
worker script, and that script needs an `if __name__ == "__main__":` guard.

What the supervisor or a reader says, and what to do:

| Message | Meaning | Then |
|---|---|---|
| `complete, aborted at exit` | all units are valid | nothing |
| `made with another ...; refusing` | the folder holds units of another commit, settings or input | use another folder |
| `does not match`, `has ... bytes` | a finished file was damaged | find the cause, remove that unit's folder, run again |
| `marked as distrusted`, `DISTRUSTED.json` | a recomputation gave another result | find the cause, remove that unit's folder, run again |

Folders starting with `.tmp-` are what a killed writer left and are never read; `.check-*` holds a
recomputation that did not agree. Both may be deleted once no job is running.

## Folders

```
~/projects/credit-value-ml/
  data/                        raw and derived data
  envs/<lock-hash>/            one Python environment per uv.lock
  uvcache/  cache/  tmp/       package, CUDA and temporary files
  work/<name>/<commit12>/      code of exactly one commit
  out/<name>/<commit12>/       one log per job, plus what jobs write to $CVML_OUT
  locks/                       gpu.lock, heavy.lock, env.lock
```

Old `work/`, `out/` and `envs/` folders are not removed automatically.
