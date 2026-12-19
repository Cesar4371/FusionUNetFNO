"""
EPick (Li et al., 2022, Front. Earth Sci. 10, 953007), PyTorch port.

Ported (2026-12-01) from the code at github.com/srivastavaresearchgroup/EPick
(Train/epick_model.py, Train/layers.py; TensorFlow 2.5 + tensorflow_addons). The paper
gives the architecture only at block level; the code is followed where they differ
(five max-poolings; tfa MultiHeadAttention). No license is shown on the repository; this
is a re-implementation for the baseline comparison, not a copy.

Kept as in the code:
  - input 6000 samples x 3 channels, 100 Hz; output 3 logits per sample, classes
    (noise, P, S), softmax at inference;
  - conv_btn = Conv(k=3, 'SAME', bias, glorot_uniform) -> BatchNorm -> ReLU, two per encoder
    level (32, 32, 32, 64, 64, 128 filters), max-pooling 2, 4, 4, 4, 4 ('SAME', pool = stride);
  - decoder: transposed convolution with trainable bilinear-initialized weights (kernel
    2f - f % 2, stride f, no bias), crops (0, 1) and (0, 2), multi-scale skips: max-pooled
    encoder maps concatenated as the query of a tfa MultiHeadAttention (head_size 2,
    2 heads; 1 head for the last, self-attention) whose key = value = the same-level encoder
    output; concat [upsampled, attention] -> conv_btn (128, 64, 32, 32, 32 filters);
  - tfa MultiHeadAttention: query/key/value kernels without bias, query scaled by
    1/sqrt(head_size), output projection with bias, output size = value features,
    glorot_uniform with Keras fans for 3-D kernels;
  - BatchNorm: TF1 defaults (momentum 0.99 -> PyTorch 0.01, epsilon 1e-3).

Not runnable in the original and decided here:
  - dropout: the code calls an undefined `dropout_keep_prob`; the paper states 0.2. Rate 0.2,
    training only, at the six places of the code (after pool2, pool3, pool4, conv5_2, conv6_1,
    conv7_1).

`l2_parameters()` lists the tensors of the code's L2 term (variables named 'weights:0':
conv and transposed-conv kernels; not biases, BatchNorm or attention kernels).
Interface as a SeisBench WaveformModel (in_samples, labels, _annotate_args,
annotate_batch_pre, forward(x, logits=False)).
"""
import torch.nn.functional as F
import torch.nn as nn
import torch

BN_MOMENTUM = 0.01      # TF momentum 0.99
BN_EPS = 1e-3


# =============================================================================
# TENSORFLOW COMPATIBILITY
# =============================================================================
def same_pad(length, kernel, stride):
    """
    Padding of TensorFlow 'SAME'.

    Parameters
    ----------
    length : int
        Input length.
    kernel : int
        Kernel or pool size.
    stride : int
        Stride.

    Returns
    -------
    tuple of int
        (left, right) padding; the extra sample, if any, goes on the right.
    """
    out = -(-length // stride)
    total = max((out - 1) * stride + kernel - length, 0)

    return total // 2, total - total // 2


def maxpool_same(x, k):
    """
    MaxPool1D(pool_size=k, strides=k, padding='SAME').

    Parameters
    ----------
    x : torch.Tensor
        Input of shape (B, C, L).
    k : int
        Pool size and stride.

    Returns
    -------
    torch.Tensor
        Output of shape (B, C, ceil(L / k)).
    """
    left, right = same_pad(x.shape[-1], k, k)
    if left or right:
        x = F.pad(x, (left, right), value=float("-inf"))
    x = F.max_pool1d(x, k, k)

    return x


def glorot_3d_(w):
    """
    Keras glorot_uniform for a kernel (H, in, out): fan_in = in * H,
    fan_out = out * H. Works in place.

    Parameters
    ----------
    w : torch.Tensor
        Kernel of shape (H, in, out).
    """
    h, fin, fout = w.shape
    limit = torch.sqrt(torch.tensor(6.0 / (fin * h + fout * h)))
    with torch.no_grad():
        w.uniform_(-float(limit), float(limit))


# =============================================================================
# BLOCKS
# =============================================================================
# Conv BTN
class ConvBTN(nn.Module):
    """
    conv_btn of layers.py: Conv(k, 'SAME', bias) -> BatchNorm -> ReLU.

    Parameters
    ----------
    in_ch : int
        Input channels.
    out_ch : int
        Output channels.
    kernel : int, optional
        Kernel size. Default is 3.
    """
    def __init__(self, in_ch, out_ch, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self.bn = nn.BatchNorm1d(out_ch, eps=BN_EPS, momentum=BN_MOMENTUM)

    def forward(self, x):
        left, right = same_pad(x.shape[-1], self.conv.kernel_size[0], 1)
        x = F.relu(self.bn(self.conv(F.pad(x, (left, right)))))

        return x


# Bilinear Upsample
class BilinearUpsample(nn.Module):
    """
    deconv_upsample of layers.py: transposed conv, kernel 2f - f % 2, stride f,
    'SAME', no bias, with trainable weights initialized to a bilinear kernel
    (channel i -> i only).

    Parameters
    ----------
    channels : int
        Input and output channels.
    factor : int
        Upsampling factor f.
    """
    def __init__(self, channels, factor):
        super().__init__()
        k = 2 * factor - factor % 2
        pad = (k - factor) // 2         # TF 'SAME' crop (k - f is even for f = 2, 4)
        self.deconv = nn.ConvTranspose1d(
            channels,
            channels,
            k,
            stride=factor,
            padding=pad,
            bias=False,
        )
        rf = (k + 1) // 2
        center = rf - 1 if k % 2 == 1 else rf - 0.5
        og = torch.arange(k, dtype=torch.float32)
        kernel = 1 - torch.abs(og - center) / rf
        with torch.no_grad():
            self.deconv.weight.zero_()
            idx = torch.arange(channels)
            self.deconv.weight[idx, idx, :] = kernel        # channel i -> i only (bilinear_upsample_weights)

    def forward(self, x):
        x = self.deconv(x)

        return x


# Multi-Head Attention
class TfaMultiHeadAttention(nn.Module):
    """
    tfa.layers.MultiHeadAttention(head_size, num_heads) called as layer([query, value]).

    Parameters
    ----------
    q_features : int
        Channels of the query.
    v_features : int
        Channels of the key and value; also the output channels.
    head_size : int, optional
        Size of each head. Default is 2.
    num_heads : int, optional
        Number of heads. Default is 2.
    """
    def __init__(
            self,
            q_features,
            v_features,
            head_size=2,
            num_heads=2,
        ):
        super().__init__()
        self.head_size = head_size
        self.query_kernel = nn.Parameter(torch.empty(num_heads, q_features, head_size))
        self.key_kernel = nn.Parameter(torch.empty(num_heads, v_features, head_size))
        self.value_kernel = nn.Parameter(torch.empty(num_heads, v_features, head_size))
        self.projection_kernel = nn.Parameter(torch.empty(num_heads, head_size, v_features))
        self.projection_bias = nn.Parameter(torch.zeros(v_features))
        for w in (self.query_kernel, self.key_kernel, self.value_kernel, self.projection_kernel):
            glorot_3d_(w)

    def forward(self, query, value):
        """
        Parameters
        ----------
        query : torch.Tensor
            Query of shape (B, q_features, L).
        value : torch.Tensor
            Key and value of shape (B, v_features, L).

        Returns
        -------
        torch.Tensor
            Output of shape (B, v_features, L).
        """
        # Inputs channels-first (B, C, L); tfa works on (B, L, C)
        q_in, v_in = query.transpose(1, 2), value.transpose(1, 2)
        q = torch.einsum("bli,hio->bhlo", q_in, self.query_kernel)
        k = torch.einsum("bli,hio->bhlo", v_in, self.key_kernel)
        v = torch.einsum("bli,hio->bhlo", v_in, self.value_kernel)
        # scaled_dot_product_attention scales q.k by 1/sqrt(head_size), as tfa scales the query
        o = F.scaled_dot_product_attention(q, k, v)         # (B, H, L, head_size)
        out = torch.einsum("bhli,hio->blo", o, self.projection_kernel) + self.projection_bias

        return out.transpose(1, 2)


# =============================================================================
# EPICK
# =============================================================================
# EPick
class EPick(nn.Module):
    """
    EPick model of epick_model.py, for 6000-sample inputs.

    Parameters
    ----------
    in_samples : int, optional
        Input length; the model only accepts this length. Default is 6000.
    in_channels : int, optional
        Input channels. Default is 3.
    dropout : float, optional
        Dropout rate, training only. Default is 0.2.
    sampling_rate : int, optional
        Sampling rate in Hz. Default is 100.
    """
    def __init__(
            self,
            in_samples=6000,
            in_channels=3,
            dropout=0.2,
            sampling_rate=100,
        ):
        super().__init__()
        self.in_samples = in_samples
        self.sampling_rate = sampling_rate
        self.labels = "NPS"
        self._annotate_args = {"overlap": ("", in_samples // 2), "stacking": ("", "avg")}
        self.drop = nn.Dropout(dropout)

        # Encoder
        self.conv0 = nn.Sequential(ConvBTN(in_channels, 32), ConvBTN(32, 32))
        self.conv1 = nn.Sequential(ConvBTN(32, 32), ConvBTN(32, 32))
        self.conv2 = nn.Sequential(ConvBTN(32, 32), ConvBTN(32, 32))
        self.conv3 = nn.Sequential(ConvBTN(32, 64), ConvBTN(64, 64))
        self.conv4 = nn.Sequential(ConvBTN(64, 64), ConvBTN(64, 64))
        self.conv5 = nn.Sequential(ConvBTN(64, 128), ConvBTN(128, 128))

        # Upsampling
        self.up6 = BilinearUpsample(128, 4)
        self.up7 = BilinearUpsample(128, 4)
        self.up8 = BilinearUpsample(64, 4)
        self.up9 = BilinearUpsample(32, 4)
        self.up10 = BilinearUpsample(32, 2)

        # Attention on the multi-scale skips
        self.att1 = TfaMultiHeadAttention(32 + 32 + 32 + 64, 64)
        self.att2 = TfaMultiHeadAttention(32 + 32 + 32, 64)
        self.att3 = TfaMultiHeadAttention(32 + 32, 32)
        self.att4 = TfaMultiHeadAttention(32, 32)
        self.att5 = TfaMultiHeadAttention(32, 32, num_heads=1)

        # Decoder
        self.conv6 = ConvBTN(128 + 64, 128)
        self.conv7 = ConvBTN(128 + 64, 64)
        self.conv8 = ConvBTN(64 + 32, 32)
        self.conv9 = ConvBTN(32 + 32, 32)
        self.conv10 = ConvBTN(32 + 32, 32)

        # Head
        self.score = nn.Conv1d(32, 3, 1)
        nn.init.xavier_uniform_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def l2_parameters(self):
        """
        Tensors of the code's L2 term: conv kernels (incl. score) and
        transposed-conv kernels.

        Returns
        -------
        list of torch.nn.Parameter
            The kernels, in module order.
        """
        out = []
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                out.append(m.weight)

        return out

    def annotate_batch_pre(self, x, argdict=None):
        """
        ObsPy Stream.normalize(): each trace divided by its largest absolute value.

        Parameters
        ----------
        x : torch.Tensor
            Windows of shape (B, C, L).
        argdict : dict or None, optional
            Unused; part of the SeisBench interface.

        Returns
        -------
        torch.Tensor
            Normalized windows; an all-zero channel is left as is.
        """
        peak = x.abs().amax(dim=-1, keepdim=True)
        x = x / torch.where(peak > 0, peak, torch.ones_like(peak))

        return x

    def forward(self, x, logits=False):
        """
        Parameters
        ----------
        x : torch.Tensor
            Input of shape (B, 3, in_samples).
        logits : bool, optional
            If True, returns the logits; otherwise the softmax over noise, P
            and S. Default is False.

        Returns
        -------
        torch.Tensor
            Output of shape (B, 3, in_samples).
        """
        if x.shape[-1] != self.in_samples:
            raise ValueError(f"EPick takes {self.in_samples} samples, got {x.shape[-1]}")

        # Encoder
        c0 = self.conv0(x)                                              # 6000
        c1 = self.conv1(maxpool_same(c0, 2))                            # 3000
        c2 = self.conv2(maxpool_same(c1, 4))                            # 750
        c3 = self.conv3(self.drop(maxpool_same(c2, 4)))                 # 188
        c4 = self.conv4(self.drop(maxpool_same(c3, 4)))                 # 47
        c5 = self.drop(self.conv5(self.drop(maxpool_same(c4, 4))))      # 12

        # Decoder
        u = self.up6(c5)[..., :-1]                                      # 48 -> 47, Cropping1D((0, 1))
        q = torch.cat(
            [
                maxpool_same(c0, 128),
                maxpool_same(c1, 64),
                maxpool_same(c2, 16),
                maxpool_same(c3, 4),
            ],
            dim=1,
        )
        d6 = self.drop(self.conv6(torch.cat([u, self.att1(q, c4)], dim=1)))

        u = self.up7(d6)                                                # 188
        q = torch.cat([maxpool_same(c0, 32), maxpool_same(c1, 16), maxpool_same(c2, 4)], dim=1)
        d7 = self.drop(self.conv7(torch.cat([u, self.att2(q, c3)], dim=1)))

        u = self.up8(d7)[..., :-2]                                      # 752 -> 750, Cropping1D((0, 2))
        q = torch.cat([maxpool_same(c0, 8), maxpool_same(c1, 4)], dim=1)
        d8 = self.conv8(torch.cat([u, self.att3(q, c2)], dim=1))

        u = self.up9(d8)                                                # 3000
        d9 = self.conv9(torch.cat([u, self.att4(maxpool_same(c0, 2), c1)], dim=1))

        u = self.up10(d9)                                               # 6000
        d10 = self.conv10(torch.cat([u, self.att5(c0, c0)], dim=1))

        out = self.score(d10)

        return out if logits else torch.softmax(out, dim=1)
