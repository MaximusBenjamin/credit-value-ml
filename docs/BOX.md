# Running on the compute box

All data and computing stay on one Linux machine with a GPU, under `~/projects/credit-value-ml/`.
`scripts/box` sends code there, runs it, shows what it did and brings small results back.

The box is reached with `ssh`, host `box`. Set `CVML_BOX_HOST` to use another name. It needs
`python3`, [uv](https://docs.astral.sh/uv/) at `~/.local/bin/uv`, a Python 3.12, and a systemd user
manager with lingering enabled, so that jobs survive a dropped connection.

## A normal cycle

`<task>` is a short name for your line of work (lower-case letters, digits, `-`, `_`). Different
names get different folders, so two people can work at once.

```sh
scripts/box sync <task>                      # send the committed code
scripts/box env                              # build the environment, once per uv.lock
scripts/box run <task> -- pytest -q          # start a job
scripts/box run <task> --gpu -- python scripts/gpu_smoke.py
scripts/box logs <task> -f                   # follow the latest job until it ends
scripts/box status                           # jobs, locks, free disk, GPU memory
scripts/box fetch <task>                     # copy results/ back
```

- `sync` refuses uncommitted or untracked files. It sends exactly one commit.
- `run` uses the commit checked out here, which must have been synced. It returns as soon as the
  job has started. The command after `--` is run as written, not through a shell; use
  `-- bash -c '...'` for pipes or several commands.
- `logs <task>` shows the last 100 lines of the latest job (`-n` for more); name a unit to see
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
| `CVML_GPU_FRACTION` | 0.8, only with `--gpu`. GPU code must apply it |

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

The box also serves other projects. `box` changes nothing outside the project folder apart from its
own `cvml-*` units and `cvml.slice`. Jobs should do the same.

## Folders

```
~/projects/credit-value-ml/
  data/                        raw and derived data
  envs/<lock-hash>/            one Python environment per uv.lock
  uvcache/  cache/  tmp/       package, CUDA and temporary files
  work/<task>/<commit12>/      code of exactly one commit
  out/<task>/<commit12>/       one log per job, plus what jobs write to $CVML_OUT
  locks/                       gpu.lock, heavy.lock, env.lock
```

Old `work/`, `out/` and `envs/` folders are not removed automatically.
