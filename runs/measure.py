"""
Measurements: speed and memory, gate alpha, learned spectral weights.
Data only (CSV / npz in --out, default results/measure/); the figures are made separately.

    python runs/measure.py speed --no-tf32                  # GPU and CPU timing, params, FLOPs (one PC)
    python runs/measure.py gate --no-tf32                   # gate alpha per hybrid block, val + test sets
    python runs/measure.py spectra                          # |W(f)| in Hz from the knot weights (no data)

    # quick check (minutes)
    python runs/measure.py speed --repeats 10 --warmup 2 --runs 12_full-shift-crop_42 phasenet-shift-crop_42
    python runs/measure.py gate --sets val --max-windows 256 --runs 12_full-shift-crop_42 --out results/measure_quick

Runs: default = the jobs of evaluation.parts.stages (runs/plan.yaml) with weights, loaded as in
runs/eval_test.py (load_run). --runs <name>_<seed> picks runs by name.

speed (one seed per model name, default the lowest seed with weights)
  - Timed call = eval_test.curves(kind, model, x): one batch of z-scored 6000-sample windows
    (x already on the device) -> P and S probability curves on the host, exactly as in the test
    evaluation. FUFNO: forward + sigmoid. PhaseNet / EQTransformer / GPD: the SeisBench annotate
    windowing (PhaseNet 3001-sample crops, overlap 1500; EQTransformer one 6000 crop; GPD one
    400-sample window every 10 samples), so every model covers the same 60 s of data.
  - Protocol: --warmup calls, then --repeats timed calls, each between two
    torch.cuda.synchronize(); median, p10, p90. Batch 1 = latency, batch 256 = throughput.
  - Input: N(0, 1) noise (same shape as the z-scored windows; time does not depend on the values).
  - GPU peak memory: torch.cuda.max_memory_allocated during one call (weights + input + activations).
    CPU peak memory is not measured.
  - FLOPs (batch 1): torch.utils.flop_counter.FlopCounterMode (convolutions, matmuls, einsum).
    It does not count FFTs, and it counts the complex einsum of SpectralConv1d as a real one
    (2 flops per multiply-add instead of 8). Two extra columns for FUFNO: fft_flops_est =
    2.5 N log2 N per real FFT of N samples, rFFT on in_ch and irFFT on out_ch channels of every
    SpectralConv1d; spec_mul_flops = 8 * in_ch * out_ch * m (m = bins kept) per SpectralConv1d.
  - CPU: torch.get_num_threads() threads (recorded; --threads sets it). An i9-13900KF mixes 8
    P-cores (logical CPUs 0-15) and 16 E-cores (16-31): with torch's default 24 threads the batch-1
    times of the spectral models jumped between ~10 and ~25 ms from run to run (2026-11-30). Time
    the CPU pinned to the P-cores: taskset -c 0,2,4,6,8,10,12,14 ... --devices cpu --threads 8.
    Machines with different CPUs give different times: run the CPU
    part on one machine only (the hostname is in the file).

gate (FUFNO runs with a spectral branch; every seed)
  - Clean windows (no synthetic noise, multiples or poisoning): validation (first --max-windows)
    and each test set (eval_test.test_dataset: the same fixed subset of at most --max-windows).
  - Per hybrid block (enc2, enc3, bottleneck), from forward hooks on local, spectral and gate:
    alpha(t) = gate output (1 for gate_off), one value per time step shared by all channels.
    Window mean of alpha; alpha within +-0.5 s of the P (S) label maximum (windows with a P (S)
    label > 0.5); alpha away from picks (block samples where both labels < 0.01, max-pooled to the
    block's length); rms(alpha * spectral) / rms(local) per window (how much the spectral term adds).
  - gate_alpha.csv: one row per run, set and block: mean, std, p10, p50, p90 over windows.
  - gate_examples.npz: the first --examples windows of each set with a P and an S label > 0.5, for
    the runs with seed --example-seed: waveform, labels, P/S probabilities, alpha(t) per block.

spectra (no data)
  - For every SpectralConv1d of the new class (f_cut, knots): W(f) = linear interpolation of the
    knot weights (SpectralConv1d._interp_weights, as in forward) on a --df grid over [0, f_cut]
    plus the knots. Rows: run, block, fs of the block, f_cut, knots, freq_hz, is_knot,
    w_fro = ||W(f)||_F over (in, out) channels, w_rms = rms |W(f)|.
  - The paper's original model (models/FU_original.py, old SpectralConv1d: first `modes` rFFT bins)
    has no knots and is skipped.
"""
from datetime import datetime
from pathlib import Path
import platform
import argparse
import socket
import json
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_common as common  # noqa: E402  (sets the working directory and sys.path)

import torch.nn.functional as F        # noqa: E402
import eval_test as et                 # noqa: E402
import pandas as pd                    # noqa: E402
import numpy as np                     # noqa: E402
import torch                           # noqa: E402
import yaml                            # noqa: E402

PICK_HALF_S = 0.5                      # gate: alpha within +-0.5 s of the P / S label maximum
OFF_PICK_LABEL = 0.01                  # gate: "away from picks" = both labels below this


# =============================================================================
# RUNS AND ENVIRONMENT
# =============================================================================
def all_runs(cfg):
    """
    (name, seed) of every stage job with weights (eval_test.find_runs).

    Parameters
    ----------
    cfg : dict
        Configuration.

    Returns
    -------
    list of tuple
        (name, seed) per run.
    """
    runs = et.find_runs(cfg)

    return runs


def parse_runs(only):
    """
    (name, seed) of the runs given as <name>_<seed>; exits if a run has no weights.

    Parameters
    ----------
    only : list of str
        Run names with seed.

    Returns
    -------
    list of tuple
        (name, seed) per run.
    """
    runs = []
    for r in only:
        name, seed = r.rsplit("_", 1)
        if not Path(f"{common.WEIGHTS}model_PS_{name}_{seed}.pth").exists():
            sys.exit(f"No weights for {r}")
        runs.append((name, int(seed)))

    return runs


def one_seed_per_name(runs):
    """
    Lowest seed of each model name, in the order of first appearance.

    Parameters
    ----------
    runs : list of tuple
        (name, seed) per run.

    Returns
    -------
    list of tuple
        One (name, seed) per name.
    """
    best = {}
    for name, seed in runs:
        if name not in best or seed < best[name]:
            best[name] = seed
    picked = [(n, best[n]) for n in dict.fromkeys(n for n, _ in runs)]

    return picked


def n_params(model):
    """
    Number of trainable parameters.

    Parameters
    ----------
    model : torch.nn.Module
        Model.

    Returns
    -------
    int
        Trainable parameters.
    """
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return n


def cpu_name():
    """
    CPU model name, from /proc/cpuinfo (else platform.processor()).

    Returns
    -------
    str
        CPU name, or "unknown".
    """
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    name = platform.processor() or "unknown"

    return name


def env_info(args):
    """
    Host, date, library versions, hardware and arguments of the measurement.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments.

    Returns
    -------
    dict
        Environment information (saved as .json next to the results).
    """
    info = dict(
        host=socket.gethostname(),
        date=datetime.now().isoformat(timespec="seconds"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu=cpu_name(),
        cpu_threads=torch.get_num_threads(),
        tf32_conv=torch.backends.cudnn.allow_tf32,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        args=vars(args),
    )

    return info


# =============================================================================
# SPEED
# =============================================================================
def spectral_layers(model):
    """
    Every SpectralConv1d of the model.

    Parameters
    ----------
    model : torch.nn.Module
        Model.

    Returns
    -------
    list of torch.nn.Module
        Spectral layers.
    """
    layers = [m for m in model.modules() if type(m).__name__ == "SpectralConv1d"]

    return layers


def spectral_extra_flops(model, x):
    """
    FFT and spectral-multiply FLOPs of one call, from hooks on every SpectralConv1d.

    Parameters
    ----------
    model : torch.nn.Module
        FUFNO model.
    x : torch.Tensor
        Input batch.

    Returns
    -------
    fft_flops_est : float
        2.5 N log2 N per real FFT.
    spec_mul_flops : float
        8 * in_ch * out_ch * m per layer.
    """
    fft, mul, handles = [0.0], [0.0], []

    def hook(m, inp, out):
        b, c_in, n = inp[0].shape
        fft[0] += 2.5 * n * np.log2(n) * b * (c_in + m.out_channels)
        if hasattr(m, "compute_modes"):
            k = m.compute_modes(n)
        else:                                              # old layer: first `modes1` bins
            k = min(getattr(m, "modes1", n // 2 + 1), n // 2 + 1)
        mul[0] += 8.0 * b * c_in * m.out_channels * k

    for m in spectral_layers(model):
        handles.append(m.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(x)
    finally:
        for h in handles:
            h.remove()

    return fft[0], mul[0]


def sync(device):
    """
    Waits for the GPU (no-op on the CPU).

    Parameters
    ----------
    device : torch.device
        Device of the timed call.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_calls(fn, device, warmup, repeats):
    """
    Times a call: warmup calls, then repeats timed calls between two synchronizations.

    Parameters
    ----------
    fn : callable
        Call to time.
    device : torch.device
        Device of the call.
    warmup : int
        Untimed calls first.
    repeats : int
        Timed calls.

    Returns
    -------
    numpy.ndarray
        Time of each timed call, in s.
    """
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t0)

    return np.array(ts)


def speed(args, cfg, bcfg):
    """
    Times every run on each device and batch size; writes speed_<host>.csv / .json.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (runs, devices, batches, warmup, repeats, cpu_repeats, out).
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    from torch.utils.flop_counter import FlopCounterMode
    runs = parse_runs(args.runs) if args.runs else one_seed_per_name(all_runs(cfg))
    n = cfg["data"]["length"]
    devices = [torch.device(d) for d in args.devices]
    if any(d.type == "cuda" for d in devices) and not torch.cuda.is_available():
        sys.exit("No CUDA device; use --devices cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    rows = []
    g = torch.Generator().manual_seed(cfg["seed"])
    xs = {b: torch.randn(b, 3, n, generator=g) for b in args.batches}

    for name, seed in runs:
        kind, model = et.load_run(cfg, bcfg, name, seed)
        params = n_params(model)

        # FLOPs: batch 1, on the first device
        d0 = devices[0]
        model.to(d0)
        x1 = xs[1].to(d0) if 1 in xs else torch.randn(1, 3, n, generator=g).to(d0)
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            et.curves(kind, model, x1)
        flops = fc.get_total_flops()
        fft_est, mul = spectral_extra_flops(model, x1) if kind == "fufno" else (0.0, 0.0)
        print(f"\n{name}_{seed}: {params:,} params, {flops / 1e9:.3f} GFLOPs (counter) per window", flush=True)

        # Times and peak memory per device and batch size
        for dev in devices:
            model.to(dev)
            repeats = args.cpu_repeats if (dev.type == "cpu" and args.cpu_repeats) else args.repeats
            for b in args.batches:
                x = xs[b].to(dev)

                def call():
                    with torch.inference_mode():
                        et.curves(kind, model, x)

                peak = float("nan")
                if dev.type == "cuda":
                    call()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    call()
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() / 2**20
                ts = time_calls(call, dev, args.warmup, repeats)
                med = float(np.median(ts))
                rows.append(dict(
                    model=name,
                    seed=seed,
                    kind=kind,
                    params=params,
                    device=dev.type,
                    hardware=(torch.cuda.get_device_name(dev) if dev.type == "cuda" else cpu_name()),
                    cpu_threads=torch.get_num_threads(),
                    host=host,
                    batch=b,
                    warmup=args.warmup,
                    repeats=repeats,
                    median_ms=1e3 * med,
                    p10_ms=1e3 * float(np.percentile(ts, 10)),
                    p90_ms=1e3 * float(np.percentile(ts, 90)),
                    ms_per_window=1e3 * med / b,
                    windows_per_s=b / med,
                    peak_mem_mib=peak,
                    flops_counter=flops,
                    fft_flops_est=fft_est,
                    spec_mul_flops=mul,
                    tf32_conv=torch.backends.cudnn.allow_tf32,
                ))
                print(f"  {dev.type} batch {b}: median {1e3 * med:.2f} ms "
                      f"({b / med:.1f} windows/s), peak {peak:.0f} MiB", flush=True)
                del x
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del model

    f = out / f"speed_{host}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    (out / f"speed_{host}.json").write_text(json.dumps(env_info(args), indent=1))
    print(f"\nwrote {f}")


# =============================================================================
# GATE
# =============================================================================
# Gate probe
class GateProbe:
    """
    Forward hooks on every HybridSpectralBlock with a spectral branch: alpha and branch sizes.

    Parameters
    ----------
    model : torch.nn.Module
        FUFNO model.
    """

    def __init__(self, model):
        self.blocks = [
            (n, m) for n, m in model.named_modules()
            if type(m).__name__ == "HybridSpectralBlock" and getattr(m, "spectral", None) is not None
        ]
        self.cur, self.out, self.handles = {}, {}, []
        for n, m in self.blocks:
            self.handles.append(m.local.register_forward_hook(self._store(n, "local")))
            self.handles.append(m.spectral.register_forward_hook(self._store(n, "spectral")))
            if getattr(m, "gate", None) is not None:
                self.handles.append(m.gate.register_forward_hook(self._store(n, "alpha")))
            self.handles.append(m.register_forward_hook(self._finish(n)))

    def _store(self, n, key):
        """Hook that keeps the output of a branch until the block finishes."""
        def hook(mod, inp, out):
            self.cur[(n, key)] = out

        return hook

    def _finish(self, n):
        """Hook that stores alpha, the spectral / local rms ratio and the block's fs."""
        def hook(mod, inp, out):
            loc = self.cur.pop((n, "local")).float()
            spec = self.cur.pop((n, "spectral")).float()
            alpha = self.cur.pop((n, "alpha"), None)
            alpha = torch.ones_like(loc[:, :1]) if alpha is None else alpha.float()
            con = alpha * spec
            self.out[n] = dict(
                alpha=alpha[:, 0],
                ratio=con.pow(2).mean((1, 2)).sqrt() / loc.pow(2).mean((1, 2)).sqrt().clamp_min(1e-12),
                fs=getattr(mod.spectral, "fs", None),      # None: old layer (one dict key)
            )

        return hook

    def remove(self):
        """Removes every hook."""
        for h in self.handles:
            h.remove()


def near_pick_mean(a, lab, n, fs):
    """
    Mean alpha within +-PICK_HALF_S of each window's label maximum.

    Parameters
    ----------
    a : torch.Tensor
        Alpha, shape (B, T_block).
    lab : torch.Tensor
        Label of one phase, shape (B, N).
    n : int
        Window length, in samples.
    fs : float
        Sampling rate, in Hz.

    Returns
    -------
    values : torch.Tensor
        Mean alpha per window.
    has_pick : torch.Tensor
        True where the label maximum is > 0.5.
    """
    t_b = a.shape[1]
    has = lab.amax(1) > 0.5
    j = lab.argmax(1) * t_b // n
    half = max(1, int(round(PICK_HALF_S * fs * t_b / n)))
    offs = torch.arange(-half, half + 1, device=a.device)
    idx = (j[:, None] + offs[None]).clamp(0, t_b - 1)
    values = a.gather(1, idx).mean(1)

    return values, has


# Gate statistics
class GateStats:
    """
    Per-window values of every (run, set, block, fs) and their statistics.
    """

    def __init__(self):
        self.v = {}

    def add(self, key, name, values):
        """Adds the values of one batch."""
        self.v.setdefault(key, {}).setdefault(name, []).append(values.detach().cpu().numpy())

    def rows(self):
        """One row per (run, set, block, fs): n, mean, std, p10, p50, p90 of every value."""
        rows = []
        stats = (
            ("mean", np.mean),
            ("std", np.std),
            ("p10", lambda v: np.percentile(v, 10)),
            ("p50", np.median),
            ("p90", lambda v: np.percentile(v, 90)),
        )
        for (run, set_name, block, fs), d in self.v.items():
            r = dict(
                run=run,
                model=run.rsplit("_", 1)[0],
                seed=int(run.rsplit("_", 1)[1]),
                set=set_name,
                block=block,
                fs=fs,
            )
            for name, parts in d.items():
                x = np.concatenate(parts)
                x = x[np.isfinite(x)]
                r[f"{name}_n"] = len(x)
                for s, fn in stats:
                    r[f"{name}_{s}"] = float(fn(x)) if len(x) else float("nan")
            rows.append(r)

        return rows


def gate(args, cfg, bcfg):
    """
    Gate alpha of every FUFNO run with a spectral branch, on validation and the
    test sets; writes gate_alpha.csv, gate_examples.npz and gate.json.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (runs, sets, max_windows, examples, example_seed, out).
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    # FUFNO runs with a spectral branch, with their probes
    runs = parse_runs(args.runs) if args.runs else all_runs(cfg)
    models, probes = {}, {}
    for name, seed in runs:
        if et.base_name(name) in et.bl.NAMES:
            continue
        kind, model = et.load_run(cfg, bcfg, name, seed)
        p = GateProbe(model)
        if not p.blocks:
            p.remove()
            print(f"skip {name}_{seed}: no hybrid block with a spectral branch", flush=True)
            continue
        models[f"{name}_{seed}"], probes[f"{name}_{seed}"] = model, p
    if not models:
        sys.exit("No FUFNO run with a spectral branch")
    print(f"{len(models)} runs: {', '.join(models)}", flush=True)
    n, fs = cfg["data"]["length"], cfg["data"]["fs"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = GateStats()
    examples = {}
    sets = args.sets or ["val"] + cfg["evaluation"]["sets"]

    for set_name in sets:
        t0 = time.time()
        if set_name == "val":
            ds, _ = et.val_dataset(cfg, "clean")
            ds.samples, ds.stats = ds.samples[:args.max_windows], ds.stats[:args.max_windows]
            if ds.cache_len is not None:
                ds.cache_len = ds.cache_len[:args.max_windows]
        else:
            ds, _ = et.test_dataset(cfg, set_name, "clean", args.max_windows)
        print(f"\n{set_name}: {len(ds)} windows", flush=True)
        ex = {"x": [], "y": []}
        ex_runs = {}
        with torch.inference_mode():
            for x, y in et.loader_of(cfg, ds, cfg["evaluation"]["batch_size"]):
                lab = y[:, :2].float().to(et.DEVICE)
                x = x.to(et.DEVICE, non_blocking=True)

                # Example windows: with a P and an S label > 0.5
                both = ((lab[:, 0].amax(1) > 0.5) & (lab[:, 1].amax(1) > 0.5)).nonzero()[:, 0]
                take = both[:max(0, args.examples - len(ex["x"]))]
                for i in take.tolist():
                    ex["x"].append(x[i].cpu().numpy())
                    ex["y"].append(lab[i].cpu().numpy())

                for run, model in models.items():
                    probe = probes[run]
                    logits = model(x)
                    for block, o in probe.out.items():
                        a = o["alpha"]
                        key = (run, set_name, block, o["fs"])
                        stats.add(key, "alpha", a.mean(1))
                        stats.add(key, "ratio", o["ratio"])
                        # Near the P / S picks
                        for k, ph in enumerate(et.PHASES):
                            v, has = near_pick_mean(a, lab[:, k], n, fs)
                            stats.add(key, f"alpha_{ph}", torch.where(has, v, torch.full_like(v, float("nan"))))
                        # Away from picks
                        off = F.adaptive_max_pool1d(lab.amax(1, keepdim=True), a.shape[1])[:, 0] < OFF_PICK_LABEL
                        cnt = off.sum(1)
                        v = (a * off).sum(1) / cnt.clamp_min(1)
                        stats.add(key, "alpha_off", torch.where(cnt > 0, v, torch.full_like(v, float("nan"))))
                        if len(take) and run.endswith(f"_{args.example_seed}"):
                            ex_runs.setdefault(f"{run}__alpha_{block}", []).append(a[take].cpu().numpy())
                    if len(take) and run.endswith(f"_{args.example_seed}"):
                        ex_runs.setdefault(f"{run}__prob", []).append(
                            torch.sigmoid(logits[take, :2]).float().cpu().numpy()
                        )
                    probe.out.clear()
        if ex["x"]:
            examples[f"{set_name}__x"] = np.stack(ex["x"])
            examples[f"{set_name}__y"] = np.stack(ex["y"])
            for k, v in ex_runs.items():
                examples[f"{set_name}__{k}"] = np.concatenate(v)
        print(f"  {set_name} done ({(time.time() - t0) / 60:.1f} min, {len(ex['x'])} examples)", flush=True)

    f = out / "gate_alpha.csv"
    pd.DataFrame(stats.rows()).to_csv(f, index=False)
    np.savez_compressed(out / "gate_examples.npz", **examples)
    (out / "gate.json").write_text(json.dumps(env_info(args), indent=1))
    print(f"\nwrote {f} and {out / 'gate_examples.npz'}")


# =============================================================================
# SPECTRA
# =============================================================================
def spectra(args, cfg, bcfg):
    """
    |W(f)| of every SpectralConv1d with knots, on a frequency grid in Hz;
    writes spectral_weights.csv.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments (runs, df, out).
    cfg : dict
        Configuration.
    bcfg : dict
        Baselines configuration (runs/baselines.yaml).
    """
    runs = parse_runs(args.runs) if args.runs else all_runs(cfg)
    rows = []
    for name, seed in runs:
        if et.base_name(name) in et.bl.NAMES:
            continue
        _, model = et.load_run(cfg, bcfg, name, seed)
        layers = [(n, m) for n, m in model.named_modules() if type(m).__name__ == "SpectralConv1d"]
        if not layers:
            continue
        if not all(hasattr(m, "_interp_weights") for _, m in layers):
            print(f"skip {name}_{seed}: old SpectralConv1d (no knots)", flush=True)
            continue
        for lname, m in layers:
            block = lname.rsplit(".spectral", 1)[0]

            # Grid over [0, f_cut] plus the knots
            knots = torch.linspace(0, m.f_cut, m.modes, dtype=torch.float64)
            grid = torch.arange(0, m.f_cut + 1e-9, args.df, dtype=torch.float64)
            freqs, inv = torch.unique(torch.cat([grid, knots]), sorted=True, return_inverse=True)
            is_knot = torch.zeros(len(freqs), dtype=torch.bool)
            is_knot[inv[len(grid):]] = True

            # |W(f)|, shape (in, out, F)
            with torch.no_grad():
                w = m._interp_weights(freqs.float().to(m.weights.device)).abs().float().cpu()
            fro = w.pow(2).sum((0, 1)).sqrt()
            rms = w.pow(2).mean((0, 1)).sqrt()
            for i in range(len(freqs)):
                rows.append(dict(
                    run=f"{name}_{seed}",
                    model=name,
                    seed=seed,
                    block=block,
                    fs=m.fs,
                    f_cut=m.f_cut,
                    knots=m.modes,
                    in_ch=m.in_channels,
                    out_ch=m.out_channels,
                    freq_hz=float(freqs[i]),
                    is_knot=bool(is_knot[i]),
                    w_fro=float(fro[i]),
                    w_rms=float(rms[i]),
                ))
        print(f"{name}_{seed}: {len(layers)} spectral layers", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "spectral_weights.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"\nwrote {f}")


# =============================================================================
# MAIN
# =============================================================================
def parse_args():
    """
    Command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("command", choices=["speed", "gate", "spectra"])
    p.add_argument("--runs", nargs="+", default=None, help="<name>_<seed> (default: every stage job with weights)")
    p.add_argument("--out", default="results/measure")
    p.add_argument(
        "--no-tf32",
        action="store_true",
        help="full float32 on the GPU (cuDNN convolutions use TF32 by default)",
    )
    # Speed
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 256])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--cpu-repeats", type=int, default=None, help="speed: repeats on the CPU (default --repeats)")
    p.add_argument(
        "--threads",
        type=int,
        default=None,
        help="speed: torch CPU threads (default: torch's choice; recorded)",
    )
    p.add_argument(
        "--flush-denormal",
        action="store_true",
        help="speed: torch.set_flush_denormal(True), subnormals treated as 0 on the CPU (recorded in args)",
    )
    # Gate
    p.add_argument(
        "--sets",
        nargs="+",
        default=None,
        help="gate: 'val' and/or test sets (default: val + evaluation.sets)",
    )
    p.add_argument("--max-windows", type=int, default=2000, help="gate: windows per set")
    p.add_argument("--examples", type=int, default=8, help="gate: example windows per set")
    p.add_argument("--example-seed", type=int, default=42, help="gate: runs saved in gate_examples.npz")
    # Spectra
    p.add_argument("--df", type=float, default=0.05, help="spectra: frequency step [Hz]")
    args = p.parse_args()

    return args


def main():
    """
    Runs the speed, gate or spectra command.
    """
    args = parse_args()
    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.flush_denormal:
        torch.set_flush_denormal(True)

    cfg = common.load_config()
    bcfg = yaml.safe_load(et.BASELINES_CFG.read_text())
    {"speed": speed, "gate": gate, "spectra": spectra}[args.command](args, cfg, bcfg)


if __name__ == "__main__":
    main()
