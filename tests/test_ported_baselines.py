"""
Tests of the ARRU and EPick ports (models/arru.py, models/epick.py) and their training hooks
in runs/sb_baselines.py (2026-12-01).

    python -m pytest tests/test_ported_baselines.py -v
"""
from models.epick import EPick, BilinearUpsample, maxpool_same
from models.arru import ARRU, same_pad
from pathlib import Path
import pytest
import torch
import yaml
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs"))
BCFG = yaml.safe_load((ROOT / "runs" / "baselines.yaml").read_text())


@pytest.fixture(scope="module")
def sb():
    """
    runs/sb_baselines.py, imported once for the module.
    """
    import sb_baselines

    return sb_baselines


# =============================================================================
# ARRU
# =============================================================================
def test_tf_same_padding():
    assert same_pad(2001, 7, 4) == (3, 3)          # 2001 -> 501
    assert same_pad(126, 7, 4) == (2, 3)           # 126 -> 32, extra pad on the right as in TF
    assert same_pad(10, 6, 1) == (2, 3)


def test_arru_shapes_and_softmax():
    m = ARRU().eval()
    x = torch.randn(2, 3, 2001)
    with torch.no_grad():
        p = m(m.annotate_batch_pre(x))
        z = m(x, logits=True)
    assert p.shape == (2, 3, 2001) and z.shape == (2, 3, 2001)
    assert torch.allclose(p.sum(1), torch.ones(2, 2001), atol=1e-5)


def test_arru_level_lengths():
    m = ARRU().eval()
    with torch.no_grad():
        c0 = m.stem(torch.randn(1, 3, 2001))
        d1 = m.down1_exp(m.down1(c0))
        d2 = m.down2_exp(m.down2(d1))
        d3 = m.down3_exp(m.down3(d2))
    assert [t.shape[-1] for t in (c0, d1, d2, d3)] == [2001, 501, 126, 32]
    assert [t.shape[1] for t in (c0, d1, d2, d3)] == [6, 12, 18, 24]


def test_arru_gate_as_coded():
    """W_x: skip channels -> skip length filters, kernel = skip channels (Keras Conv1D(F_l, F_int))."""
    m = ARRU()
    g = m.up4.att
    assert tuple(g.w_x.weight.shape) == (126, 18, 18)
    assert tuple(g.psi.weight.shape) == (18, 126, 1)
    assert tuple(m.up6.att.w_x.weight.shape) == (2001, 6, 6)


def test_arru_rejects_other_lengths():
    with pytest.raises(ValueError):
        ARRU()(torch.randn(1, 3, 3001))


def test_arru_normalization():
    m = ARRU()
    x = torch.randn(2, 3, 2001) * 5 + 3
    y = m.annotate_batch_pre(x)
    assert torch.allclose(y.mean(-1), torch.zeros(2, 3), atol=1e-5)
    assert torch.allclose(y.std(-1, unbiased=False), torch.ones(2, 3), atol=1e-4)
    assert torch.isfinite(m.annotate_batch_pre(torch.zeros(1, 3, 2001))).all()


# =============================================================================
# EPICK
# =============================================================================
def test_maxpool_same_lengths():
    x = torch.randn(1, 2, 6000)
    assert [maxpool_same(x, k).shape[-1] for k in (2, 8, 32, 128)] == [3000, 750, 188, 47]
    assert maxpool_same(torch.randn(1, 1, 47), 4).shape[-1] == 12


def test_bilinear_upsample_init():
    up = BilinearUpsample(3, 4)
    w = up.deconv.weight
    expected = torch.tensor([0.125, 0.375, 0.625, 0.875, 0.875, 0.625, 0.375, 0.125])
    assert torch.allclose(w[1, 1], expected)
    assert w[0, 1].abs().sum() == 0                     # channel i -> i only
    assert up(torch.randn(1, 3, 12)).shape[-1] == 48
    assert BilinearUpsample(2, 2)(torch.randn(1, 2, 3000)).shape[-1] == 6000


def test_epick_shapes_and_softmax():
    m = EPick().eval()
    x = torch.randn(1, 3, 6000)
    with torch.no_grad():
        p = m(m.annotate_batch_pre(x))
    assert p.shape == (1, 3, 6000)
    assert torch.allclose(p.sum(1), torch.ones(1, 6000), atol=1e-5)
    assert m.labels == "NPS"


def test_epick_l2_parameters_exclude_attention_and_bn():
    m = EPick()
    l2 = {id(w) for w in m.l2_parameters()}
    att = {id(p) for n, p in m.named_parameters() if n.startswith("att")}
    bn = {id(p) for n, p in m.named_parameters() if ".bn." in n}
    assert l2 and not (l2 & att) and not (l2 & bn)
    assert all(p.dim() == 3 for p in m.l2_parameters())


def test_epick_normalization():
    m = EPick()
    x = torch.randn(2, 3, 6000) * 7
    assert torch.allclose(m.annotate_batch_pre(x).abs().amax(-1), torch.ones(2, 3))


# =============================================================================
# TRAINING HOOKS
# =============================================================================
def test_build_and_names(sb):
    assert set(sb.PORTED) == {"arru", "epick"} and set(sb.SB_NAMES) <= set(sb.NAMES)
    assert isinstance(sb.build_model("arru", BCFG), ARRU)
    assert isinstance(sb.build_model("epick", BCFG), EPick)


def test_arru_loss_sums_over_time(sb):
    m = ARRU().eval()
    x = torch.randn(2, 3, 2001)
    t = torch.zeros(2, 3, 2001)
    t[:, 2] = 1.0
    value = sb.make_loss("arru", BCFG)(m, x, t)
    ce = torch.nn.functional.cross_entropy(m(x, logits=True), t, reduction="none")
    assert torch.isclose(value, ce.sum() / 2)


def test_epick_loss_has_l2(sb):
    m = EPick().eval()
    x = torch.randn(1, 3, 6000)
    t = torch.zeros(1, 3, 6000)
    t[:, 0] = 1.0
    value = sb.make_loss("epick", BCFG)(m, x, t)
    ce = torch.nn.functional.cross_entropy(m(x, logits=True), t)
    l2 = sum((w ** 2).sum() for w in m.l2_parameters()) / 2
    assert torch.isclose(value, ce + BCFG["epick"]["weight_decay"] * l2)


def test_arru_lr_schedule(sb):
    m = ARRU()
    opt = sb.make_optimizer("arru", BCFG, m.parameters())
    assert isinstance(opt, torch.optim.RAdam)
    steps, epochs = 10, 10                              # total 100 steps, warm-up 10
    sch = sb.make_step_scheduler("arru", BCFG, opt, steps, epochs)
    lr0, min_lr = BCFG["arru"]["optimizer"]["lr"], BCFG["arru"]["min_lr"]
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert abs(lrs[0] - lr0 / 10) < 1e-12               # first update: lr * 1 / warmup_steps
    assert abs(lrs[9] - lr0) < 1e-12                    # end of warm-up
    assert abs(lrs[99] - min_lr) < 1e-12                # end of decay
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))


def test_epick_lr_schedule(sb):
    m = EPick()
    opt = sb.make_optimizer("epick", BCFG, m.parameters())
    sch = sb.make_step_scheduler("epick", BCFG, opt, 100, 1)
    lr0 = BCFG["epick"]["optimizer"]["lr"]
    every = BCFG["epick"]["lr_decay"]["every_steps"]
    for _ in range(every):
        opt.step()
        sch.step()
    assert abs(opt.param_groups[0]["lr"] - lr0 * BCFG["epick"]["lr_decay"]["rate"]) < 1e-15


def test_eval_windowing_arru_on_6000():
    """runs/eval_test.window_curves crops 2001-sample windows at half overlap and averages."""
    import eval_test as et
    m = ARRU().eval()
    # Step = 2001 - overlap 1000, as PhaseNet 0/1501/2999
    assert et.window_offsets(6000, 2001, m._annotate_args["overlap"][1]) == [0, 1001, 2002, 3003, 3999]
    with torch.no_grad():
        c, (first, step) = et.window_curves(m, torch.randn(1, 3, 6000))
    assert c.shape == (1, 2, 6000) and (first, step) == (0, 1)
