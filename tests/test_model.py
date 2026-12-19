"""
Tests of the spectral layer and the ablation flags. Run from the repo root:

    python -m pytest tests -v
"""
import models.FU_original as fu_original
import training.train_test as tt
import torch.nn.functional as F
import utils.config as uc
from pathlib import Path
import models.FU as fu
import pytest
import torch

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "fufno.yaml"

# Name, fs, cutoff, knots, length divisor, in-band tone, tone above the cutoff (FUFNO, modes=16, fs0=100)
LEVELS = [
    ("enc2", 50.0, 20.0, 16, 2, 10.0, 22.0),
    ("enc3", 25.0, 10.0, 12, 4, 5.0, 12.0),
    ("bottleneck", 12.5, 5.0, 8, 8, 3.0, 6.0),
]
LEVEL_IDS = [level[0] for level in LEVELS]
LENGTHS = [1000, 2000, 3000, 4000, 5000, 6000]

# Counted by hand from the code; the three full models (3 outputs) match the paper.
# The config cases have no third output since 2026-11-11 (model.use_aux_head: false):
# 7 parameters fewer (outN, 1x1 conv from 6 channels); `aux_head` and `original` keep it.
PAPER_PARAMS = [(16, 4, 308281), (12, 3, 173709), (6, 1, 43731)]
ABLATION_PARAMS = {
    "full": 173702,
    "spec_off": 99974,
    "gate_off": 158027,
    "spec_off_matched": 175163,
    "fufno_0": 84299,
    "modes_auto": 337862,
    "anti_alias": 173702,
    "no_aux_head": 173702,
    "aux_head": 173709,
    "no_aux_modes_auto": 337862,
    "cutoff_low": 173702,
    "cutoff_nyquist": 173702,
    "original": 173709,
}


# =============================================================================
# HELPERS
# =============================================================================
def n_params(module):
    """
    Number of trainable parameters.

    Parameters
    ----------
    module : torch.nn.Module
        Module.

    Returns
    -------
    int
        Trainable parameters.
    """
    n = sum(p.numel() for p in module.parameters() if p.requires_grad)

    return n


def tone(freq, fs, T):
    """
    Sine of one frequency.

    Parameters
    ----------
    freq : float
        Frequency, in Hz.
    fs : float
        Sampling rate, in Hz.
    T : int
        Length, in samples.

    Returns
    -------
    torch.Tensor
        Shape (1, 1, T).
    """
    t = torch.arange(T, dtype=torch.float64) / fs
    x = torch.sin(2 * torch.pi * freq * t).float().view(1, 1, T)

    return x


def rms(x):
    """
    Root mean square.

    Parameters
    ----------
    x : torch.Tensor
        Values.

    Returns
    -------
    float
        RMS of every value.
    """
    value = x.pow(2).mean().sqrt().item()

    return value


def flat_layer(**kwargs):
    """
    One-channel spectral layer with every weight 1 + 1j, so any tone inside the
    band has a gain of sqrt(2).

    Parameters
    ----------
    **kwargs
        Arguments of fu.SpectralConv1d.

    Returns
    -------
    fu.SpectralConv1d
        Layer.
    """
    layer = fu.SpectralConv1d(1, 1, **kwargs)
    layer.weights.data.fill_(1.0)

    return layer


def ablated_model(name):
    """
    FUFNO 12 with one ablation of configs/fufno.yaml.

    Parameters
    ----------
    name : str
        Ablation.

    Returns
    -------
    torch.nn.Module
        Model.
    """
    model = uc.build_model(uc.load_config(CONFIG), variant=12, ablation=name)

    return model


# =============================================================================
# SPECTRAL LAYER
# =============================================================================
@pytest.mark.parametrize("T", LENGTHS)
@pytest.mark.parametrize("level", LEVELS, ids=LEVEL_IDS)
def test_output_shape_at_each_level(level, T):
    _, fs, _, knots, divisor, _, _ = level
    layer = fu.SpectralConv1d(4, 8, modes=knots, fs=fs)
    length = T // divisor
    assert layer(torch.randn(2, 4, length)).shape == (2, 8, length)


@pytest.mark.parametrize("T", [1, 2, 3, 8, 15])
@pytest.mark.parametrize("level", LEVELS, ids=LEVEL_IDS)
def test_short_inputs_at_each_level(level, T):
    _, fs, _, knots, _, _, _ = level
    layer = fu.SpectralConv1d(4, 8, modes=knots, fs=fs)
    assert layer.compute_modes(T) <= T // 2 + 1
    assert layer(torch.randn(2, 4, T)).shape == (2, 8, T)


@pytest.mark.parametrize("T", LENGTHS)
def test_model_output_shape(T):
    model = fu.FusionUNetFNO(base_ch=12, base_norm=3, modes=16)
    assert model(torch.randn(2, 3, T)).shape == (2, 3, T)


@pytest.mark.parametrize("T", [8, 16, 32, 64, 100, 127])
def test_model_short_inputs(T):
    model = fu.FusionUNetFNO(base_ch=12, base_norm=3, modes=16)
    assert model(torch.randn(2, 3, T)).shape == (2, 3, T)


def test_parameter_count_does_not_depend_on_length():
    model = fu.FusionUNetFNO(base_ch=12, base_norm=3, modes=16)
    before = n_params(model)
    for T in LENGTHS:
        model(torch.randn(1, 3, T))
        assert n_params(model) == before


@pytest.mark.parametrize("T", [1000, 1001, 6000])
def test_full_band_uses_every_bin(T):
    layer = flat_layer(modes=8, fs=100.0, f_max=float("inf"), nyq_frac=1.0)
    assert layer.compute_modes(T) == T // 2 + 1
    assert rms(layer(tone(49.0, 100.0, T))) == pytest.approx(1.0, rel=1e-2)


def test_retained_bins_follow_the_physical_cutoff():
    layer = fu.SpectralConv1d(1, 1, modes=8, fs=100.0, f_max=20.0, nyq_frac=0.8)
    assert layer.compute_modes(6000) == 1201   # 20 Hz at 1/60 Hz per bin
    assert layer.compute_modes(1000) == 201    # 20 Hz at 0.1 Hz per bin


@pytest.mark.parametrize("level", LEVELS, ids=LEVEL_IDS)
def test_tone_above_cutoff_is_removed(level):
    _, fs, _, knots, divisor, inside, above = level
    layer = flat_layer(modes=knots, fs=fs)
    T = 6000 // divisor
    assert rms(layer(tone(inside, fs, T))) == pytest.approx(1.0, rel=1e-2)
    assert rms(layer(tone(above, fs, T))) < 1e-3


def test_same_gain_at_the_same_frequency_for_any_length():
    torch.manual_seed(0)
    layer = fu.SpectralConv1d(1, 1, modes=16, fs=100.0)
    gains = [rms(layer(tone(10.0, 100.0, T))) for T in LENGTHS]
    assert gains == pytest.approx([gains[0]] * len(gains), rel=1e-2)


def test_smaller_fs_at_forward():
    layer = fu.SpectralConv1d(1, 1, modes=8, fs=100.0)
    assert layer(torch.randn(1, 1, 500), fs=25.0).shape == (1, 1, 500)
    assert layer.compute_modes(500, fs=25.0) == 201    # 10 Hz (0.8 Nyquist) at 0.05 Hz per bin


@pytest.mark.parametrize("modes, knots", [(16, (16, 12, 8)), (None, (81, 41, 21))])
def test_model_gives_each_level_its_own_rate(modes, knots):
    model = fu.FusionUNetFNO(base_ch=12, base_norm=3, modes=modes)
    layers = [model.enc2.block.spectral, model.enc3.block.spectral, model.bottleneck.spectral]
    assert [layer.fs for layer in layers] == [50.0, 25.0, 12.5]
    assert [layer.f_cut for layer in layers] == [20.0, 10.0, 5.0]
    assert [layer.modes for layer in layers] == list(knots)


# =============================================================================
# ABLATIONS
# =============================================================================
@pytest.mark.parametrize("base_ch, base_norm, expected", PAPER_PARAMS)
def test_parameter_counts_match_the_paper(base_ch, base_norm, expected):
    assert n_params(fu.FusionUNetFNO(base_ch=base_ch, base_norm=base_norm, modes=16)) == expected


@pytest.mark.parametrize("name, expected", ABLATION_PARAMS.items())
def test_ablation_parameter_counts_and_shape(name, expected):
    model = ablated_model(name)
    assert n_params(model) == expected
    assert model(torch.randn(2, 3, 1000)).shape == (2, model.n_outputs, 1000)


def test_matched_is_within_two_percent():
    full = n_params(ablated_model("full"))
    assert abs(n_params(ablated_model("spec_off_matched")) - full) / full <= 0.02


def test_original_has_the_same_weights_as_full():
    # models/FU_original.py is the paper's model: same layers and weight shapes as
    # `full` with the third output (`aux_head`); only the spectral layer differs
    # (first `modes` rFFT bins, no cutoff)
    new, old = ablated_model("aux_head"), ablated_model("original")
    assert isinstance(old, fu_original.FusionUNetFNO)
    new_state, old_state = new.state_dict(), old.state_dict()
    assert new_state.keys() == old_state.keys()
    assert all(new_state[k].shape == old_state[k].shape for k in new_state)
    old.load_state_dict(new_state)
    x = torch.randn(2, 3, 1000)
    assert not torch.allclose(new(x), old(x))


def test_spec_off_output_is_local_plus_skip():
    block = fu.HybridSpectralBlock(12, 24, kernel=5, use_spectral=False)
    assert block.spectral is None and block.gate is not None
    x = torch.randn(2, 12, 200)
    assert torch.equal(block(x), F.gelu(block.local(x) + block.skip(x)))


def test_gate_off_has_alpha_of_one():
    block = fu.HybridSpectralBlock(12, 24, kernel=5, modes=16, fs=50.0, use_gate=False)
    assert block.gate is None and block.spectral is not None
    x = torch.randn(2, 12, 200)
    assert torch.equal(block(x), F.gelu(block.local(x) + block.spectral(x) + block.skip(x)))


def test_local_width_keeps_the_output_channels():
    block = fu.HybridSpectralBlock(
        12,
        24,
        kernel=5,
        use_spectral=False,
        use_gate=False,
        local_width=6,
    )
    assert block.local[0].out_channels == 144
    assert block(torch.randn(2, 12, 200)).shape == (2, 24, 200)


def test_fufno_0_has_no_hybrid_block():
    model = ablated_model("fufno_0")
    assert not any(isinstance(m, fu.HybridSpectralBlock) for m in model.modules())
    assert isinstance(model.enc2.block, fu.ConvBlock)
    assert isinstance(model.enc3.block, fu.ConvBlock)
    assert isinstance(model.bottleneck, fu.ConvBlock)


def test_gate_does_nothing_in_spec_off():
    model = ablated_model("spec_off")
    model(torch.randn(2, 3, 200)).pow(2).sum().backward()
    for name, param in model.named_parameters():
        if ".gate." in name:
            assert param.grad is None or torch.count_nonzero(param.grad) == 0, name


def test_every_parameter_is_used_in_matched():
    model = ablated_model("spec_off_matched")
    model(torch.randn(2, 3, 200)).pow(2).sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.count_nonzero(param.grad) > 0, name


def test_ablation_can_replace_modes():
    model = ablated_model("modes_auto")
    layers = [model.enc2.block.spectral, model.enc3.block.spectral, model.bottleneck.spectral]
    assert [layer.modes for layer in layers] == [81, 41, 21]


def test_cutoff_cases():
    low = ablated_model("cutoff_low")
    assert [low.enc2.block.spectral.f_cut, low.bottleneck.spectral.f_cut] == [0.25, 0.25]
    nyq = ablated_model("cutoff_nyquist")
    assert [nyq.enc2.block.spectral.f_cut, nyq.bottleneck.spectral.f_cut] == [25.0, 6.25]


# =============================================================================
# ANTI-ALIAS FILTER
# =============================================================================
@pytest.mark.parametrize("cycles_per_sample, gain", [(0.0, 1.0), (0.25, 0.25), (0.5, 0.0)])
def test_lowpass_gain(cycles_per_sample, gain):
    T = 1000
    x = torch.cos(2 * torch.pi * cycles_per_sample * torch.arange(T, dtype=torch.float64)).float().view(1, 1, T)
    y = fu.lowpass(x)
    assert y.shape == x.shape
    middle = y[..., 10:-10]
    assert rms(middle) == pytest.approx(gain * rms(x[..., 10:-10]), abs=1e-3)


def test_lowpass_filters_each_channel_alone():
    x = torch.zeros(1, 3, 100)
    x[0, 1] = 1.0
    y = fu.lowpass(x)
    assert torch.count_nonzero(y[0, 0]) == 0 and torch.count_nonzero(y[0, 2]) == 0
    assert torch.allclose(y[0, 1], x[0, 1])


def test_anti_alias_filters_only_the_downsampled_path():
    block = fu.DownsampleBlock(4, 8, kernel=5, anti_alias=True)
    x = torch.randn(2, 4, 200)
    feat, down = block(x)
    assert torch.equal(feat, block.block(x))
    assert torch.equal(down, block.down(fu.lowpass(feat)))
    assert not torch.equal(down, block.down(feat))


def test_anti_alias_works_on_short_inputs():
    model = ablated_model("anti_alias")
    assert model(torch.randn(2, 3, 8)).shape == (2, model.n_outputs, 8)


# =============================================================================
# THIRD OUTPUT
# =============================================================================
def test_no_aux_head_trains_on_p_and_s():
    model = ablated_model("no_aux_head").to(tt.DEVICE)
    assert model.outN is None and model.n_outputs == 2
    y = torch.rand(2, 3, 200)
    loader = [(torch.randn(2, 3, 200), y)]
    pos_weight = torch.tensor([4.0, 4.0, 3.0][:model.n_outputs], device=tt.DEVICE).view(1, -1, 1)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters())
    assert tt.train_epoch(model, loader, optimizer, loss_fn) > 0
    assert tt.test_epoch(model, loader, loss_fn) > 0


def test_final_design_has_two_outputs():
    # 2026-11-11: model.use_aux_head is false, so every config case but `aux_head` and `original` has P and S only
    assert ablated_model("full").n_outputs == 2
    assert ablated_model("spec_off").n_outputs == 2
    assert ablated_model("aux_head").n_outputs == 3
    assert ablated_model("original").n_outputs == 3
