# runs/: training, evaluation and figure scripts

All paths are relative to the project root. The scripts change to it themselves, so they can be started from anywhere.
Data sizes, augmentation, split, seeds and the evaluation protocol come from `configs/fufno.yaml`.
Each script's docstring (`python runs/<script>.py -h`) describes its options and outputs in detail.

## Scripts

| File | What it does |
|---|---|
| `run_queue.py` | Runs one or more stages of `plan.yaml`, job by job, each in its own process |
| `plan.yaml` | The stages and their jobs |
| `train_fufno.py` | One FUFNO run (model built with `utils.config.build_model`) |
| `train_baseline.py` | One PhaseNet / EQTransformer / GPD / ARRU / EPick run, from scratch |
| `sb_baselines.py` | Baseline windows and labels, models, losses, learning-rate schedules |
| `baselines.yaml` | Baseline settings from the original papers and code, with sources |
| `run_common.py` | Datasets and loaders shared by every script (same data for every model) |
| `cache_windows.py` | Writes the raw train and validation windows to `cache/` (optional, faster loading) |
| `eval_design.py` | Compares design runs on the validation split |
| `eval_test.py` | Test evaluation: `infer` (GPU), `score`, `merge`, `check-annotate` |
| `eval_extra.py` | The first submission's tests (augmentation scenarios, input length, overlapping windows) and example windows |
| `eval_bins.py` | Test scores by magnitude, epicentral distance and depth |
| `test_stats.py` | Magnitude / distance / depth statistics of the test windows |
| `measure.py` | Speed and memory, gate values, learned spectral weights |
| `noise_head_table.py` | Table of the noise-head ablation |
| `pick_positions.py` | Arrival positions in the training windows, with and without random placement |
| `plot_results.py`, `plot_test_stats.py` | Figures from the result files |

## Files written

- `logs/run_<name>_<seed>.out`: everything the job printed (starts with the host, GPU and Python/torch/CUDA/cuDNN versions)
- `logs/queue_<stages>.txt` (with `--part`: `queue_<stages>-<host>.txt`): one line per job (status, minutes, command)
- `logs/train_loss_<name>_<seed>.txt`, `logs/test_loss_<name>_<seed>.txt`: loss per epoch (`test` = validation)
- `logs/best_model_<name>_<seed>.pt`: best validation weights
- `weights/model_PS_<name>_<seed>.pth`: final weights (the best ones)
- `results/`: evaluation and measurement outputs (CSV / npz), and figures

`<name>` is `<base_ch>_<ablation>` for FUFNO (e.g. `12_full`, `16_full`, `12_original`) and the baseline name
(`phasenet`, `eqtransformer`, `gpd`, `arru`, `epick`), plus `-<tag>` if any (e.g. `-shift-crop` for the reported runs).

## Stages of `plan.yaml`

| Stage | Jobs |
|---|---|
| `smoke` | 2 epochs on 256 windows for a few models; takes minutes, checks the whole chain |
| `design` | FUFNO 12 design candidates, seed 42, tagged `design`; chosen on validation (`eval_design.py`) |
| `reported_aug` | Every reported FUFNO case × 3 seeds, with random shift and crop (`-shift-crop`) |
| `baselines_aug` | PhaseNet, EQTransformer, GPD × 3 seeds, same data and augmentation |
| `arru_aug`, `epick_aug` | ARRU and EPick × 3 seeds, same data and augmentation |
| `original_aug` | The first submission's model (`12_original`), seeds 43 and 44 |
| `reported`, `baselines`, `rerun` | Earlier runs without random shift and crop |

A job is skipped when its weights file already exists, so a stopped queue resumes where it stopped.
To redo a finished job, delete its `weights/model_PS_<name>_<seed>.pth`.

## Reproducing the results

Datasets: SeisBench's STEAD, CEED, CREW, ETHZ and INSTANCE, at the paths in `configs/fufno.yaml`
(`~/.seisbench/datasets/...` by default). The train / validation / test event lists are in `splits/`.

```bash
python -m pytest tests -v
python runs/cache_windows.py                  # optional: raw windows in cache/ (about 36 GB)
python runs/run_queue.py smoke                # every line of logs/queue_smoke.txt should say "ok"

# training
python runs/run_queue.py reported_aug baselines_aug
python runs/run_queue.py arru_aug epick_aug original_aug

# test evaluation (thresholds chosen on validation)
python runs/eval_test.py check-annotate       # baseline windowing vs SeisBench annotate()
python runs/eval_test.py infer --no-tf32
python runs/eval_test.py score
python runs/eval_extra.py infer all --no-tf32
python runs/eval_extra.py score
python runs/eval_extra.py examples --no-tf32
python runs/test_stats.py
python runs/eval_bins.py

# ARRU / EPick and the 3-seed original model, in their own result folders
R="arru-shift-crop_42 arru-shift-crop_43 arru-shift-crop_44 epick-shift-crop_42 epick-shift-crop_43 epick-shift-crop_44"
python runs/eval_test.py infer --runs $R --out results/test_eval_unet --no-tf32
python runs/eval_test.py score --out results/test_eval_unet
python runs/eval_extra.py infer all --runs $R --out results/test_eval_unet --no-tf32
python runs/eval_extra.py score --out results/test_eval_unet
python runs/eval_bins.py --out results/test_eval_unet
R="12_original-shift-crop_42 12_original-shift-crop_43 12_original-shift-crop_44"
python runs/eval_test.py infer --runs $R --out results/test_eval_original --no-tf32
python runs/eval_test.py score --out results/test_eval_original
python runs/eval_extra.py infer all --runs $R --out results/test_eval_original --no-tf32
python runs/eval_extra.py score --out results/test_eval_original
python runs/eval_bins.py --out results/test_eval_original

# measurements (run speed with nothing else on the GPU or CPU)
python runs/measure.py speed --no-tf32
python runs/measure.py gate --no-tf32
python runs/measure.py spectra

# figures
python runs/plot_results.py all
python runs/plot_test_stats.py
```

`--no-tf32` runs the GPU in full float32 (cuDNN convolutions use TF32 by default).
`speed` on the CPU at batch 256 with 200 repeats can take long for EQTransformer and GPD; `--cpu-repeats 50` shortens it (recorded in the CSV).

## Two machines

`run_queue.py`, `eval_test.py infer` and `eval_extra.py infer` take `--part K/N`: the jobs of the listed stages are
dealt round-robin to the parts (job i goes to part (i mod N) + 1), so each machine gets a similar mix, and each one
evaluates the runs it trained. Every machine must use the same `plan.yaml`, `configs/fufno.yaml` and stage list;
don't edit them once the runs have started, or the parts change.

```bash
python runs/run_queue.py reported_aug baselines_aug --part 1/2 --list   # the jobs of part 1, without running
python runs/run_queue.py reported_aug baselines_aug --part 1/2          # machine 1
python runs/run_queue.py reported_aug baselines_aug --part 2/2          # machine 2

python runs/eval_test.py infer --part K/2 --no-tf32      # on each machine -> results/test_eval_partK
python runs/eval_extra.py infer all --part K/2 --no-tf32
python runs/eval_test.py merge                           # on one machine, with both part folders
python runs/eval_test.py score
```

Both machines need the same code, environment and `splits/`. The window cache stores the HDF5 paths: with other
dataset paths, rebuild it (`python runs/cache_windows.py`).

To stop a queue after the current job: `touch runs/STOP`. The queue writes a `stopped` line and exits (the file is
deleted). Rerun the same command to continue. A job killed in the middle (Ctrl-c, power off) saved no weights and
starts again from epoch 1.

## Baselines: what differs from the papers

- Data and augmentation are FUFNO's (same windows for all models), not each paper's own augmentation.
- PhaseNet: 3001-sample crop that contains a random arrival, when the window has one.
- EQTransformer: detection label = P to S + 0.4 (S − P). A P with no S after it is marked to the window end; an S with no P is marked from the window start.
- GPD: P / S / noise drawn with equal probability per window; noise windows come from any part of the trace with no arrival, not only before P. No 2 Hz high-pass (as `annotate`). The learning rate isn't in the paper; 1e-3 is used.
- ARRU, EPick: PyTorch ports of the authors' code (`models/arru.py`, `models/epick.py`); settings and deviations in `baselines.yaml`.
- All: the weights with the lowest validation loss are kept, as for FUFNO.

## Memory allocation

`run_common.py` sets `MALLOC_MMAP_THRESHOLD_=33554432` and `MALLOC_TRIM_THRESHOLD_=1073741824` (unless already set in the shell), so glibc reuses memory for the large numpy arrays of each window instead of mapping and unmapping it. With 24 workers, page faults took about 2/3 of the worker CPU time. Results don't change.

## Window cache

`python runs/cache_windows.py` writes the raw train and validation windows (before augmentation) to `cache/` (float32, about 36 GB) with an index. With `data.cache_dir: cache` in `configs/fufno.yaml`, the datasets read them instead of the HDF5 files, where the HDF5 name lookup took ~95 % of the worker time. Augmentation still runs every epoch, and the values are the HDF5 ones, so results don't change. The dataset stops with an error if the cache doesn't match its samples: after changing `max_samples`, `balance`, the datasets or the splits, delete `cache/` and rebuild. Runs with `--smoke` or `--max-samples` read the HDF5 files. `data.cache_dir: null` turns the cache off.
