"""
ARRU Phase Picker (Liao et al., 2021, Seismol. Res. Lett. 92, 2410-2428), PyTorch port.

Ported (2026-12-01) from the authors' Keras code,
github.com/tso1257771/Attention-Recurrent-Residual-U-Net-for-earthquake-detection,
code_tools/model/build_model.py, `unets(input_size=(2001, 3), RRconv_time=3).build_attR2unet()`
(the picker of the paper). The repository has no license; this is a re-implementation
for the baseline comparison, not a copy.

Kept as in the code:
  - input 2001 samples x 3 channels (E, N, Z), 100 Hz; output 3 channels (P, S, noise), softmax;
  - filters [6, 12, 18, 24], kernel 7, 'same' padding (TensorFlow rule: extra pad on the right),
    downsampling by strided convolution (stride 4), nearest upsampling x4 + conv, center crop;
  - conv_unit = Conv -> BatchNorm -> ReLU -> Dropout(0.1);
  - recurrent-residual unit with t = 3 (three separate conv_units, r <- conv_unit(r + u),
    first r = u, plus a kernel-7 conv of u without BN/activation);
  - attention gate as coded, to match the authors' code: Keras Conv1D(F_l, F_int)
    receives the skip's LENGTH as the number of filters and its CHANNEL count as the kernel
    size, for both the skip (W_x) and the gate (W_g); psi = Conv1D(F_int, 1). This fixes the
    model to the 2001-sample input;
  - initializers: he_uniform for the U-Net convolutions and the head, glorot_uniform for the
    attention convolutions (Keras default there), zero biases; Keras BatchNorm defaults
    (momentum 0.99 -> PyTorch momentum 0.01, epsilon 1e-3).

Interface as a SeisBench WaveformModel, so runs/eval_test.window_curves can use it:
in_samples, labels, _annotate_args, annotate_batch_pre, forward(x, logits=False).
"""
import torch.nn.functional as F
import torch.nn as nn
import torch

BN_MOMENTUM = 0.01      # Keras momentum 0.99
BN_EPS = 1e-3


# =============================================================================
# KERAS COMPATIBILITY
# =============================================================================
def same_pad(length, kernel, stride):
    """
    Padding of TensorFlow 'SAME' for a 1-D convolution.

    Parameters
    ----------
    length : int
        Input length.
    kernel : int
        Kernel size.
    stride : int
        Stride.

    Returns
    -------
    tuple of int
        (left, right) padding; the extra sample, if any, goes on the right.
    """
    out = -(-length // stride)      # ceil
    total = max((out - 1) * stride + kernel - length, 0)

    return total // 2, total - total // 2


# Conv Same
class ConvSame(nn.Conv1d):
    """
    Conv1d with TensorFlow 'SAME' padding (any kernel size and stride).
    """
    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, C_in, L).

        Returns
        -------
        torch.Tensor
            Output of shape (B, C_out, ceil(L / stride)).
        """
        left, right = same_pad(x.shape[-1], self.kernel_size[0], self.stride[0])
        x = super().forward(F.pad(x, (left, right)))

        return x


def he_uniform(conv):
    """
    Keras he_uniform initialization, sqrt(6 / fan_in), with zero bias.

    Parameters
    ----------
    conv : torch.nn.Conv1d
        Convolution to initialize.

    Returns
    -------
    torch.nn.Conv1d
        The same convolution.
    """
    nn.init.kaiming_uniform_(conv.weight, nonlinearity="relu")
    nn.init.zeros_(conv.bias)

    return conv


def glorot_uniform(conv):
    """
    Keras glorot_uniform initialization, with zero bias.

    Parameters
    ----------
    conv : torch.nn.Conv1d
        Convolution to initialize.

    Returns
    -------
    torch.nn.Conv1d
        The same convolution.
    """
    nn.init.xavier_uniform_(conv.weight)
    nn.init.zeros_(conv.bias)

    return conv


# =============================================================================
# BLOCKS
# =============================================================================
# Conv Unit
class ConvUnit(nn.Module):
    """
    Conv(k=7, stride) -> BatchNorm -> ReLU -> Dropout.

    Parameters
    ----------
    in_ch : int
        Input channels.
    out_ch : int
        Output channels.
    stride : int, optional
        Stride of the convolution. Default is 1.
    kernel : int, optional
        Kernel size. Default is 7.
    dropout : float, optional
        Dropout rate. Default is 0.1.
    """
    def __init__(
            self,
            in_ch,
            out_ch,
            stride=1,
            kernel=7,
            dropout=0.1,
        ):
        super().__init__()
        self.conv = he_uniform(ConvSame(in_ch, out_ch, kernel, stride=stride))
        self.bn = nn.BatchNorm1d(out_ch, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(F.relu(self.bn(self.conv(x))))

        return x


# Recurrent-Residual Conv Unit
class RRConvUnit(nn.Module):
    """
    Recurrent-residual unit (RRconv_unit of the code, RRconv_time = t).

    Parameters
    ----------
    in_ch : int
        Input channels.
    out_ch : int
        Output channels.
    stride : int, optional
        Stride of the first ConvUnit. Default is 1.
    t : int, optional
        Number of recurrent ConvUnits. Default is 3.
    kernel : int, optional
        Kernel size. Default is 7.
    dropout : float, optional
        Dropout rate. Default is 0.1.
    """
    def __init__(
            self,
            in_ch,
            out_ch,
            stride=1,
            t=3,
            kernel=7,
            dropout=0.1,
        ):
        super().__init__()
        self.u = ConvUnit(in_ch, out_ch, stride, kernel, dropout)
        self.conv_1x1 = he_uniform(ConvSame(out_ch, out_ch, kernel))      # kernel 7 despite the name
        self.rec = nn.ModuleList([ConvUnit(out_ch, out_ch, 1, kernel, dropout) for _ in range(t)])

    def forward(self, x):
        u = self.u(x)
        skip = self.conv_1x1(u)
        r = u
        for unit in self.rec:
            r = unit(r + u)

        return r + skip


# Attention Gate
class AttentionGateAsCoded(nn.Module):
    """
    att_block of the code. xl: skip (B, F_int, F_l); gate: decoder (B, C_g, F_g), F_g = F_l.
    W_x = Conv(F_int -> F_l, kernel F_int), W_g = Conv(C_g -> F_g, kernel F_int),
    psi = Conv(F_l -> F_int, kernel 1); BN after each; ReLU after the sum; sigmoid on psi.

    Parameters
    ----------
    skip_ch : int
        Channels of the skip (F_int).
    skip_len : int
        Length of the skip (F_l).
    gate_ch : int
        Channels of the gate (C_g).
    gate_len : int
        Length of the gate (F_g).
    """
    def __init__(
            self,
            skip_ch,
            skip_len,
            gate_ch,
            gate_len,
        ):
        super().__init__()
        self.w_x = glorot_uniform(ConvSame(skip_ch, skip_len, skip_ch))
        self.bn_x = nn.BatchNorm1d(skip_len, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.w_g = glorot_uniform(ConvSame(gate_ch, gate_len, skip_ch))
        self.bn_g = nn.BatchNorm1d(gate_len, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.psi = glorot_uniform(ConvSame(skip_len, skip_ch, 1))
        self.bn_psi = nn.BatchNorm1d(skip_ch, eps=BN_EPS, momentum=BN_MOMENTUM)

    def forward(self, xl, gate):
        """
        Parameters
        ----------
        xl : torch.Tensor
            Skip connection, shape (B, F_int, F_l).
        gate : torch.Tensor
            Decoder features, shape (B, C_g, F_g).

        Returns
        -------
        torch.Tensor
            Gated skip, same shape as `xl`.
        """
        a = F.relu(self.bn_x(self.w_x(xl)) + self.bn_g(self.w_g(gate)))
        xl = xl * torch.sigmoid(self.bn_psi(self.psi(a)))

        return xl


# Up Conv Unit
class UpConvUnit(nn.Module):
    """
    Nearest upsampling x4 -> ConvUnit -> center crop to the skip length -> gate -> concat.

    Parameters
    ----------
    in_ch : int
        Input channels.
    out_ch : int
        Output channels of the ConvUnit.
    skip_ch : int
        Channels of the skip.
    skip_len : int
        Length of the skip.
    up : int, optional
        Upsampling factor. Default is 4.
    kernel : int, optional
        Kernel size. Default is 7.
    dropout : float, optional
        Dropout rate. Default is 0.1.
    """
    def __init__(
            self,
            in_ch,
            out_ch,
            skip_ch,
            skip_len,
            up=4,
            kernel=7,
            dropout=0.1,
        ):
        super().__init__()
        self.up = up
        self.conv = ConvUnit(in_ch, out_ch, 1, kernel, dropout)
        self.skip_len = skip_len
        self.att = AttentionGateAsCoded(skip_ch, skip_len, out_ch, skip_len)

    def forward(self, x, skip):
        """
        Parameters
        ----------
        x : torch.Tensor
            Decoder input, shape (B, in_ch, L).
        skip : torch.Tensor
            Skip connection, shape (B, skip_ch, skip_len).

        Returns
        -------
        torch.Tensor
            Gated skip and upsampled features, shape (B, skip_ch + out_ch, skip_len).
        """
        u = self.conv(F.interpolate(x, scale_factor=self.up, mode="nearest"))
        diff = u.shape[-1] - skip.shape[-1]
        if diff > 0:
            u = u[..., diff // 2: u.shape[-1] - (diff - diff // 2)]
        x = torch.cat([self.att(skip, u), u], dim=1)

        return x


# =============================================================================
# ARRU
# =============================================================================
# ARRU
class ARRU(nn.Module):
    """
    build_attR2unet of the code, for 2001-sample inputs.

    Parameters
    ----------
    in_samples : int, optional
        Input length; the model only accepts this length. Default is 2001.
    in_channels : int, optional
        Input channels (E, N, Z). Default is 3.
    filters : tuple of int, optional
        Channels of the four levels. Default is (6, 12, 18, 24).
    t : int, optional
        Recurrent steps of each RRConvUnit. Default is 3.
    kernel : int, optional
        Kernel size. Default is 7.
    stride : int, optional
        Downsampling and upsampling factor. Default is 4.
    dropout : float, optional
        Dropout rate. Default is 0.1.
    sampling_rate : int, optional
        Sampling rate in Hz. Default is 100.
    """
    def __init__(
            self,
            in_samples=2001,
            in_channels=3,
            filters=(6, 12, 18, 24),
            t=3,
            kernel=7,
            stride=4,
            dropout=0.1,
            sampling_rate=100,
        ):
        super().__init__()
        f1, f2, f3, f4 = filters
        self.in_samples = in_samples
        self.sampling_rate = sampling_rate
        self.labels = "PSN"
        # SeisBench-style windowing for traces longer than in_samples (runs/eval_test.window_curves):
        # half-overlapping crops, averaged, no blinding (as SeisBench PhaseNet)
        self._annotate_args = {"overlap": ("", in_samples // 2), "stacking": ("", "avg")}
        l1 = in_samples
        l2 = -(-l1 // stride)
        l3 = -(-l2 // stride)
        kw = dict(t=t, kernel=kernel, dropout=dropout)

        # Encoder
        self.stem = RRConvUnit(in_channels, f1, 1, **kw)
        self.down1 = RRConvUnit(f1, f1, stride, **kw)
        self.down1_exp = RRConvUnit(f1, f2, 1, **kw)
        self.down2 = RRConvUnit(f2, f2, stride, **kw)
        self.down2_exp = RRConvUnit(f2, f3, 1, **kw)
        self.down3 = RRConvUnit(f3, f3, stride, **kw)
        self.down3_exp = RRConvUnit(f3, f4, 1, **kw)

        # Decoder
        self.up4 = UpConvUnit(f4, f3, f3, l3, stride, kernel, dropout)
        self.up4_fus = RRConvUnit(2 * f3, f3, 1, **kw)
        self.up5 = UpConvUnit(f3, f2, f2, l2, stride, kernel, dropout)
        self.up5_fus = RRConvUnit(2 * f2, f2, 1, **kw)
        self.up6 = UpConvUnit(f2, f1, f1, l1, stride, kernel, dropout)
        self.up6_fus = RRConvUnit(2 * f1, f1, 1, **kw)

        # Head
        self.head = he_uniform(nn.Conv1d(f1, 3, 1))

    def annotate_batch_pre(self, x, argdict=None):
        """
        Per window and channel: demean, divide by the standard deviation
        (stream_standardize of the code).

        Parameters
        ----------
        x : torch.Tensor
            Windows of shape (B, C, L).
        argdict : dict or None, optional
            Unused; part of the SeisBench interface.

        Returns
        -------
        torch.Tensor
            Normalized windows; a channel with zero deviation is only demeaned.
        """
        x = x - x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        x = x / torch.where(std > 0, std, torch.ones_like(std))

        return x

    def forward(self, x, logits=False):
        """
        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, 3, in_samples).
        logits : bool, optional
            If True, returns the logits; otherwise the softmax over P, S and
            noise. Default is False.

        Returns
        -------
        torch.Tensor
            Output of shape (B, 3, in_samples).
        """
        if x.shape[-1] != self.in_samples:
            raise ValueError(f"ARRU takes {self.in_samples} samples, got {x.shape[-1]}")

        # Encoder
        c0 = self.stem(x)
        d1 = self.down1_exp(self.down1(c0))
        d2 = self.down2_exp(self.down2(d1))
        d3 = self.down3_exp(self.down3(d2))

        # Decoder
        u4 = self.up4_fus(self.up4(d3, d2))
        u5 = self.up5_fus(self.up5(u4, d1))
        u6 = self.up6_fus(self.up6(u5, c0))

        out = self.head(u6)

        return out if logits else torch.softmax(out, dim=1)
