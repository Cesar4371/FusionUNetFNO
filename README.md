# FusionUNetFNO (FUFNO)

Code, configurations, trained weights and data splits for the paper:

> C. Castrejón-Peralta and J. Y. Montiel-Pérez, "FusionUNetFNO: A Seismic Phase-Picking Network Based on Time-Domain and Spectral Representations," submitted to *IEEE Access*.

FUFNO is an attention U-Net for P- and S-wave picking on three-component (E, N, Z) waveforms sampled at 100 Hz. Its deeper encoder levels combine a local convolution with a Fourier-domain (spectral) convolution through a learned temporal gate. The spectral weights are defined on a fixed frequency band in Hz, so the same model accepts inputs of any length.

| Model | Base channels | Parameters |
|---|---|---|
| FUFNO 16 | 16 | 308,272 |
| FUFNO 12 | 12 | 173,702 |
| FUFNO 6 | 6 | 43,727 |

## Repository layout

```
configs/fufno.yaml        model, training, augmentation and evaluation settings
runs/plan.yaml            FUFNO runs and ablations (seeds 42, 43, 44)
runs/baselines.yaml       settings of the retrained reference models
runs/train_baseline.py    training of PhaseNet, EQTransformer, GPD, ARRU, EPick
runs/sb_baselines.py      SeisBench model wrappers
runs/eval_test.py         inference and scoring on the test sets
runs/eval_bins.py         scores by magnitude, distance and depth
models/                   FUFNO, ablation variants, ARRU and EPick (PyTorch ports)
splits/                   event/trace identifier lists of all partitions
tests/                    unit tests (pytest)
weights/                  trained weights of every model and seed
```

## Installation

Linux, Python ≥ 3.11, PyTorch ≥ 2.12 with CUDA, SeisBench ≥ 0.11.

```bash
git clone https://github.com/Cesar4371/FusionUNetFNO.git
cd FusionUNetFNO
pip install -r requirements.txt
python -m pytest tests -v
```

## Data

Training and validation: STEAD, CEED, CREW and ETHZ. Test: held-out events of these four datasets and the full INSTANCE dataset. All datasets are downloaded through SeisBench. Splits are made at the event level before windowing and augmentation; the identifier lists in `splits/` reproduce the exact partitions.

## Usage

Quick inference with a trained model:

```python
import torch
from models import FusionUNetFNO

model = FusionUNetFNO(base_channels=12)
model.load_state_dict(torch.load("weights/fufno_12_seed42.pt", map_location="cpu"))
model.eval()

x = torch.randn(1, 3, 6000)            # (batch, E/N/Z, samples), standardized per channel
with torch.no_grad():
    prob = torch.sigmoid(model(x))     # (batch, 2, samples): P and S probabilities
```

Training and evaluation (see `runs/README.md` for every option):

```bash
python runs/train.py --config configs/fufno.yaml --run 12_full --seed 42
python runs/eval_test.py infer --runs <run names> --out results/test_eval --no-tf32
python runs/eval_test.py score --out results/test_eval
python runs/eval_bins.py
```

All results in the paper are produced with seeds 42, 43 and 44.

## Citation

```bibtex
@article{castrejon2026fufno,
  author  = {Castrej{\'o}n-Peralta, C{\'e}sar and Montiel-P{\'e}rez, Jes{\'u}s Yalj{\'a}},
  title   = {{FusionUNetFNO}: A Seismic Phase-Picking Network Based on Time-Domain and Spectral Representations},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Submitted}
}
```

## Acknowledgments

Supported by the Instituto Politécnico Nacional (IPN), SIP projects 20261063 and 20260177. ARRU and EPick are PyTorch ports of the authors' code ([ARRU](https://github.com/tso1257771/Attention-Recurrent-Residual-U-Net-for-earthquake-detection), [EPick](https://github.com/srivastavaresearchgroup/EPick)); please cite their papers when using them.

## License

Add a license (e.g. MIT) before publication.
