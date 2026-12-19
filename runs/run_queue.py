"""
Run one stage of runs/plan.yaml, one job after another, each in its own process.

    python runs/run_queue.py smoke         # check that every script runs (minutes)
    python runs/run_queue.py design        # choose the FUFNO design
    python runs/run_queue.py baselines     # PhaseNet, EQTransformer, GPD x 3 seeds
    python runs/run_queue.py reported      # after writing the chosen design into configs/fufno.yaml
    python runs/run_queue.py design --list # show the jobs and their status without running
    python runs/run_queue.py rerun         # 12_aux_head_42 with min_delta 0 (2026-11-17)
    python runs/run_queue.py reported_aug baselines_aug --part 1/2   # retrain with --shift --crop (2026-11-21)

Two machines (2026-11-11): give several stages and --part K/N. The jobs of the
listed stages, in plan order, are dealt round-robin: job i goes to part (i mod N) + 1.
Every machine must use the same plan.yaml, configs/fufno.yaml and stage list,
or the parts change.

    python runs/run_queue.py reported baselines --part 1/2     # machine 1
    python runs/run_queue.py reported baselines --part 2/2     # machine 2
    python runs/run_queue.py reported baselines --part 2/2 --list

Stop after the current job: touch runs/STOP (the queue checks it before each
job, exits, and deletes it). Rerunning the same command continues: a job is
skipped when its weights file exists (except in `smoke`). A job stopped in the
middle (Ctrl-c, power off) saved no weights and is redone from the start.
To redo a job, delete its weights file. A failed job is reported and the queue
goes on with the next one.

Output: logs/run_<name>_<seed>.out (everything the job prints, after a header with
host, GPU and versions) and logs/queue_<stage>.txt, or with --part
logs/queue_<stages>-<host>.txt (one line per job: host, status, minutes, command),
so files copied from the other machine don't overwrite each other.
"""
from datetime import datetime
from pathlib import Path
import subprocess
import platform
import argparse
import socket
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common     # noqa: E402  (sets the working directory)

import yaml                     # noqa: E402

HERE = Path(__file__).resolve().parent
STOP = HERE / "STOP"
HOST = socket.gethostname()


# =============================================================================
# HELPERS
# =============================================================================
def parse_part(text):
    """
    Reads the --part argument.

    Parameters
    ----------
    text : str
        "K/N", e.g. "2/3".

    Returns
    -------
    tuple of int
        (K, N), with 1 <= K <= N.
    """
    try:
        k, n = (int(v) for v in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--part must look like 1/2, not {text!r}")
    if not 1 <= k <= n:
        raise argparse.ArgumentTypeError(f"--part {text}: need 1 <= K <= N")

    return k, n


def header():
    """
    Host, GPU and versions, written at the top of each job's .out file.

    Returns
    -------
    str
        One comment line, ending in a newline.
    """
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    text = (
        f"# host {HOST}, {gpu}, python {platform.python_version()}, torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, "
        f"started {datetime.now():%Y-%m-%d %H:%M:%S}\n"
    )

    return text


# =============================================================================
# JOBS
# =============================================================================
def jobs_of(stage, plan, cfg):
    """
    Jobs of one stage of the plan, one per job entry and seed.

    Parameters
    ----------
    stage : str
        Key of `stages` in runs/plan.yaml.
    plan : dict
        Contents of runs/plan.yaml.
    cfg : dict
        Configuration dictionary.

    Returns
    -------
    list of tuple
        (name, seed, weights path, command) of each job.
    """
    st = plan["stages"][stage]
    smoke = stage == "smoke"
    out = []
    for job in st["jobs"]:
        seeds = job.get("seeds", st.get("seeds", cfg["training"]["seeds"]))
        tag = job.get("tag", st.get("tag", ""))
        norm = job.get("norm", "zscore")
        # aug: list of training augmentations turned on by flags (2026-11-21): shift, crop
        aug = job.get("aug", st.get("aug", []))
        unknown = set(aug) - {"shift", "crop"}
        if unknown:
            raise ValueError(f"stage {stage}: unknown aug {sorted(unknown)}")
        # Same order as the scripts build their names: peak, shift, crop, tag, smoke
        file_tag = "-".join(
            t for t in (
                "peak" if norm == "peak" else "",
                "shift" if "shift" in aug else "",
                "crop" if "crop" in aug else "",
                tag,
                "smoke" if smoke else "",
            ) if t
        )

        for seed in seeds:
            if "fufno" in job:
                abl = job["fufno"]
                variant = job.get("variant", cfg["model"]["variant"])
                base_ch = cfg["variants"][variant]["base_ch"]
                name = f"{base_ch}_{abl}" + (f"-{file_tag}" if file_tag else "")
                cmd = [
                    sys.executable, "-u", str(HERE / "train_fufno.py"),
                    "--variant", str(variant),
                    "--ablation", abl,
                    "--seed", str(seed),
                ]
            else:
                model = job["baseline"]
                name = model + (f"-{file_tag}" if file_tag else "")
                cmd = [
                    sys.executable, "-u", str(HERE / "train_baseline.py"),
                    "--model", model,
                    "--seed", str(seed),
                ]
            if tag:
                cmd += ["--tag", tag]
            if "min_delta" in job:
                cmd += ["--min-delta", str(job["min_delta"])]
            if norm != "zscore":
                cmd += ["--norm", norm]
            cmd += [f"--{a}" for a in ("shift", "crop") if a in aug]
            if smoke:
                cmd += ["--smoke"]
            out.append((name, seed, Path(f"{common.WEIGHTS}model_PS_{name}_{seed}.pth"), cmd))

    return out


# =============================================================================
# QUEUE
# =============================================================================
def main():
    """
    Lists or runs the jobs of the given stages (see the module docstring).
    """
    plan = yaml.safe_load((HERE / "plan.yaml").read_text())
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("stages", nargs="+", choices=list(plan["stages"]))
    p.add_argument(
        "--part",
        type=parse_part,
        default=None,
        metavar="K/N",
        help="run only part K of N (round-robin over the jobs of the listed stages)",
    )
    p.add_argument("--list", action="store_true", help="only list the jobs")
    args = p.parse_args()
    if "smoke" in args.stages and len(args.stages) > 1:
        sys.exit("Run smoke on its own.")

    # Jobs of this machine
    cfg = common.load_config()
    all_jobs = [j for st in args.stages for j in jobs_of(st, plan, cfg)]
    if args.part is None:
        jobs = all_jobs
    else:
        k, n = args.part
        jobs = [j for i, j in enumerate(all_jobs) if i % n == k - 1]
    smoke = args.stages == ["smoke"]
    label = "+".join(args.stages)
    summary = Path(
        f"{common.LOGS}queue_{label}.txt" if args.part is None
        else f"{common.LOGS}queue_{label}-{HOST}.txt"
    )
    part = "" if args.part is None else f", part {args.part[0]}/{args.part[1]}"

    # --list: status only
    if args.list:
        print(f"{label}{part}: {len(jobs)} of {len(all_jobs)} jobs")
        for name, seed, weights, cmd in jobs:
            state = "done" if weights.exists() and not smoke else "to run"
            print(f"{state:7s} {name} seed {seed}")
        return

    # Run the jobs
    if STOP.exists():
        STOP.unlink()
        print(f"Removed an old {STOP}", flush=True)
    with open(summary, "a") as f:
        f.write(f"\n# {label}{part} started on {HOST} {datetime.now():%Y-%m-%d %H:%M:%S}, {len(jobs)} jobs\n")

    n_done = n_fail = n_skip = 0
    for i, (name, seed, weights, cmd) in enumerate(jobs, 1):
        head = f"[{i}/{len(jobs)}] {name} seed {seed}"
        if STOP.exists():
            STOP.unlink()
            line = f"# stopped by {STOP} on {HOST} {datetime.now():%Y-%m-%d %H:%M:%S} before {name} seed {seed}"
            print(line, flush=True)
            with open(summary, "a") as f:
                f.write(line + "\n")
            return
        if weights.exists() and not smoke:
            print(f"{head}: skipped, {weights} exists", flush=True)
            n_skip += 1
            continue

        log = Path(f"{common.LOGS}run_{name}_{seed}.out")
        print(f"{head}: running, output in {log}", flush=True)
        t0 = time.time()
        with open(log, "w") as out:
            out.write(header())
            out.flush()
            # The job inherits MALLOC_* from run_common
            code = subprocess.call(
                cmd,
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=common.ROOT,
            )
        minutes = (time.time() - t0) / 60
        status = "ok" if code == 0 and weights.exists() else f"FAILED (exit {code})"
        n_done += status == "ok"
        n_fail += status != "ok"
        print(f"{head}: {status}, {minutes:.1f} min", flush=True)
        with open(summary, "a") as f:
            f.write(
                f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{HOST}\t{name}\tseed {seed}\t{status}\t"
                f"{minutes:.1f} min\t{' '.join(cmd[2:])}\n"
            )

    line = (
        f"# {label}{part} finished on {HOST} {datetime.now():%Y-%m-%d %H:%M:%S}: "
        f"{n_done} ok, {n_fail} failed, {n_skip} skipped"
    )
    print(line, flush=True)
    with open(summary, "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
