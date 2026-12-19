import torch.nn.functional as F
import torch.nn as nn
import torch


# ===================================================================================================
# ===================================================================================================
#                                   FusionUNetFNO
# ===================================================================================================
# ===================================================================================================

# Spectral Convolution
class SpectralConv1d(nn.Module):
    """
    One-dimensional spectral convolution with a physical (Hz) cutoff.

    The number of retained rFFT bins is computed in every forward pass:

        df    = fs / T                          (bin spacing, Hz)
        f_cut = min(f_max, nyq_frac * fs / 2)   (cutoff, Hz)
        m     = min(floor(f_cut / df) + 1, T // 2 + 1)

    The learnable weights are defined at `modes` knots uniformly spaced over
    [0, f_cut] and linearly interpolated onto the m bins of the current input.
    Therefore, the parameter count does not depend on T, and each weight always
    acts on the same physical frequency.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    modes : int or None, optional
        Number of learnable frequency knots. If None, one knot every
        `df_knot` Hz. Default is None.
    fs : float, optional
        Sampling rate [Hz] of the tensor this layer receives
        (fs_input / 2**level inside the U-Net). Default is 100.0.
    f_max : float, optional
        Physical cutoff [Hz]. Default is 20.0.
    nyq_frac : float, optional
        Fraction of the Nyquist frequency allowed at this level (<= 1).
        Default is 0.8.
    df_knot : float, optional
        Knot spacing [Hz] used when `modes` is None. Default is 0.25.
    """
    def __init__(
            self,
            in_channels,
            out_channels,
            modes=None,
            fs=100.0,
            f_max=20.0,
            nyq_frac=0.8,
            df_knot=0.25
        ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.fs = fs
        self.f_max = f_max
        self.nyq_frac = nyq_frac

        # Knots span only the band this level can represent
        self.f_cut = float(min(self.f_max, self.nyq_frac * self.fs / 2))

        # modes=None -> one knot every df_knot Hz
        if modes is None:
            modes = int(torch.ceil(torch.tensor(self.f_cut / df_knot))) + 1
        self.modes = max(2, int(modes))

        self.scale = 1 / (in_channels * out_channels)

        self.weights = nn.Parameter(
            self.scale * torch.randn(
                in_channels, out_channels, self.modes, 2) )


    def compute_modes(self, T, fs=None):
        """
        Computes the number of retained rFFT bins for a signal of T samples.

        Parameters
        ----------
        T : int
            Number of time samples.
        fs : float or None, optional
            Sampling rate [Hz]. If None, the rate given at construction.

        Returns
        -------
        int
            Number of retained bins, between 1 and T // 2 + 1.
        """
        fs = self.fs if fs is None else float(fs)
        df = fs / T
        f_cut = min(self.f_cut, self.nyq_frac * fs / 2)

        return max(1, min(int(torch.floor(torch.tensor(f_cut / df))) + 1, T // 2 + 1))

    def _interp_weights(self, freqs):
        """
        Linearly interpolates the knot weights onto the given frequencies.

        Parameters
        ----------
        freqs : torch.Tensor
            Frequencies [Hz] of the retained bins, shape (m,).

        Returns
        -------
        torch.Tensor
            Complex weights with shape (in_channels, out_channels, m).
        """
        w = torch.view_as_complex(self.weights)  # (in_c, out_c, K)
        K = self.modes
        pos = (freqs / self.f_cut * (K - 1)).clamp(0, K - 1)
        i0 = pos.floor().long().clamp(max=K - 2)
        a = (pos - i0.to(pos.dtype)).to(w.dtype)

        return w[..., i0] * (1 - a) + w[..., i0 + 1] * a

    def compl_mul1d(self, input, weights):
        """
        Performs a complex-valued one-dimensional multiplication between Fourier
        coefficients and spectral weights.

        Parameters
        ----------
        input : torch.Tensor
            Fourier-transformed input tensor.
        weights : torch.Tensor
            Complex-valued spectral weights.

        Returns
        -------
        torch.Tensor
            Fourier-domain output after channel-wise spectral multiplication.
        """
        # (B, in_c, x) * (in_c, out_c, x)
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x, fs=None):
        """
        Applies the spectral convolution to an input waveform.

        The input is transformed to the Fourier domain, the bins up to the
        cutoff are multiplied by the interpolated complex weights, and the
        result is transformed back to the time domain.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch, channels, time).
        fs : float or None, optional
            Sampling rate [Hz]. If None, the rate given at construction.

        Returns
        -------
        torch.Tensor
            Spectral convolution output with shape
            (batch, out_channels, time).
        """
        fs = self.fs if fs is None else float(fs)
        B, _, T = x.shape
        m = self.compute_modes(T, fs)

        x_ft = torch.fft.rfft(x, dim=-1)

        out_ft = torch.zeros(
            B, self.out_channels,
            T // 2 + 1,
            dtype=torch.cfloat,
            device=x.device
        )

        freqs = torch.arange(
            m,
            device=x.device,
            dtype=torch.float32
        ) * (fs / T)

        weights = self._interp_weights(freqs)
        out_ft[:, :, :m] = self.compl_mul1d(
            x_ft[:, :, :m],
            weights
        )

        x = torch.fft.irfft(out_ft, n=T, dim=-1)

        return x


# Conv Block
class ConvBlock(nn.Module):
    """
    One-dimensional convolutional block with a residual connection and GELU
    activation.

    Parameters
    ----------
    in_ch : int
        Number of input channels.
    out_ch : int
        Number of output channels.
    kernel : int, optional
        Convolution kernel size. Default is 7.
    dilation : int, optional
        Dilation factor of the convolution. Default is 1.
    """
    def __init__(self, in_ch, out_ch, kernel=7, dilation=1):
        super().__init__()
        padding = dilation * (kernel - 1) // 2
        self.block = nn.Conv1d(
            in_ch,
            out_ch,
            kernel,
            padding=padding,
            dilation=dilation
        )

        if in_ch != out_ch:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        """
        Applies the convolution and adds the residual connection.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch, in_ch, time).

        Returns
        -------
        torch.Tensor
            Output tensor with shape (batch, out_ch, time).
        """
        y = self.block(x)

        return F.gelu(y + self.skip(x))


# Hybrid Spectral Block
class HybridSpectralBlock(nn.Module):
    """
    Hybrid convolutional block that combines local and spectral features
    through a learnable gating mechanism and a residual connection.

    Parameters
    ----------
    in_ch : int
        Number of input channels.
    out_ch : int
        Number of output channels.
    kernel : int, optional
        Kernel size of the local convolution. Default is 7.
    dilation : int, optional
        Dilation factor of the local convolution. Default is 1.
    modes : int or None, optional
        Number of learnable frequency knots in the spectral branch.
        If None, one knot every `df_knot` Hz. Default is None.
    fs : float, optional
        Effective sampling rate [Hz] of the tensor this block receives
        (fs_input / 2**level). Default is 100.0.
    f_max : float, optional
        Physical cutoff [Hz] of the spectral branch. Default is 20.0.
    nyq_frac : float, optional
        Fraction of this level's Nyquist frequency allowed. Default is 0.8.
    df_knot : float, optional
        Knot spacing [Hz] used when `modes` is None. Default is 0.25.
    use_spectral : bool, optional
        If False, the spectral output is zero and the branch has no
        parameters ("Spec-off"). Default is True.
    use_gate : bool, optional
        If False, alpha is 1 and the gate has no parameters ("Gate-off").
        Default is True.
    local_width : int, optional
        If above 1, the local convolution has local_width * out_ch channels,
        followed by a 1x1 convolution back to out_ch ("Spec-off matched").
        Default is 1.
    """
    def __init__(
            self,
            in_ch,
            out_ch,
            kernel=7,
            dilation=1,
            modes=None,
            fs=100.0,
            f_max=20.0,
            nyq_frac=0.8,
            df_knot=0.25,
            use_spectral=True,
            use_gate=True,
            local_width=1
        ):
        super().__init__()
        padding = dilation * (kernel - 1) // 2

        # Local branch
        if local_width > 1:
            wide_ch = out_ch * local_width
            self.local = nn.Sequential(
                nn.Conv1d(in_ch, wide_ch, kernel, padding=padding, dilation=dilation),
                nn.GELU(),
                nn.Conv1d(wide_ch, out_ch, kernel_size=1),
                nn.GELU(),
            )
        else:
            self.local = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel, padding=padding, dilation=dilation),
                nn.GELU(),
            )

        # Spectral branch
        self.spectral = None
        if use_spectral:
            self.spectral = SpectralConv1d(
                in_ch,
                out_ch,
                modes=modes,
                fs=fs,
                f_max=f_max,
                nyq_frac=nyq_frac,
                df_knot=df_knot
            )

        # Learnable fusion
        self.gate = None
        if use_gate:
            self.gate = nn.Sequential(
                nn.Conv1d(out_ch * 2, out_ch // 2, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(out_ch // 2, 1, kernel_size=1),
                nn.Sigmoid()
            )

        # Residual
        if in_ch != out_ch:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        """
        Extracts local and spectral features and combines them using a
        learnable gating mechanism.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Fused feature representation with shape
            (batch, out_channels, time).
        """
        local_feat = self.local(x)
        if self.spectral is not None:
            spectral_feat = self.spectral(x)
        else:
            spectral_feat = torch.zeros_like(local_feat)

        if self.gate is not None:
            fusion = torch.cat( [local_feat, spectral_feat], dim=1)
            alpha = self.gate(fusion)
            fused = local_feat + alpha * spectral_feat
        else:
            fused = local_feat + spectral_feat

        return F.gelu(fused + self.skip(x))


# Anti-alias Filter
def lowpass(x):
    """
    Fixed low-pass filter applied before a stride-2 step: a 5-tap binomial
    kernel, per channel, with no learnable parameters. The gain is 1 at 0 Hz,
    0.25 at the Nyquist frequency of the downsampled signal and 0 at the
    Nyquist frequency of the input.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor with shape (batch, channels, time).

    Returns
    -------
    torch.Tensor
        Filtered tensor with the same shape.
    """
    channels = x.shape[1]
    kernel = x.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16
    kernel = kernel.view(1, 1, 5).repeat(channels, 1, 1)
    x = F.pad(x, (2, 2), mode="replicate")

    return F.conv1d(x, kernel, groups=channels)


# Downsample Block
class DownsampleBlock(nn.Module):
    """
    Feature extraction block followed by temporal downsampling.

    The feature extraction stage can use either a conventional convolutional
    block or a hybrid spectral block.

    Parameters
    ----------
    in_ch : int
        Number of input channels.
    out_ch : int
        Number of output channels.
    kernel : int, optional
        Convolution kernel size. Default is 7.
    hybrid : bool, optional
        Whether to use a hybrid spectral block for feature extraction.
        Default is False.
    modes : int or None, optional
        Number of frequency knots when the spectral block is enabled.
        If None, derived from `df_knot`. Default is None.
    fs : float, optional
        Effective sampling rate [Hz] of the input to this block. The spectral
        branch runs before the stride-2 downsampling, so it uses this fs.
        Default is 100.0.
    f_max, nyq_frac, df_knot : float, optional
        Passed to the spectral branch (see HybridSpectralBlock).
    use_spectral, use_gate, local_width : optional
        Ablation flags of the hybrid block (see HybridSpectralBlock).
    anti_alias : bool, optional
        Whether to apply `lowpass` before the stride-2 step. The skip features
        are not filtered. Default is False.
    """
    def __init__(
            self,
            in_ch,
            out_ch,
            kernel=7,
            hybrid=False,
            modes=None,
            fs=100.0,
            f_max=20.0,
            nyq_frac=0.8,
            df_knot=0.25,
            use_spectral=True,
            use_gate=True,
            local_width=1,
            anti_alias=False
        ):
        super().__init__()
        self.anti_alias = anti_alias
        padding = kernel // 2
        if hybrid:
            self.block = HybridSpectralBlock(
                in_ch,
                out_ch,
                kernel,
                modes=modes,
                fs=fs,
                f_max=f_max,
                nyq_frac=nyq_frac,
                df_knot=df_knot,
                use_spectral=use_spectral,
                use_gate=use_gate,
                local_width=local_width
            )
        else:
            self.block = ConvBlock(in_ch, out_ch, kernel)

        self.down = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel, padding=padding, stride=2),
            nn.GELU()
        )

    def forward(self, x):
        """
        Extracts features and produces a temporally downsampled representation.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch, channels, time).

        Returns
        -------
        tuple of torch.Tensor
            Feature representation before downsampling and downsampled features.
        """
        feat = self.block(x)
        down = self.down(lowpass(feat) if self.anti_alias else feat)

        return feat, down


# Upsample Block
class UpsampleBlock(nn.Module):
    """
    Decoder block that upsamples temporal features, filters encoder skip
    features through an attention gate, and fuses both representations.

    Parameters
    ----------
    in_ch : int
        Number of input channels from the preceding decoder stage.
    skip_ch : int
        Number of channels in the encoder skip connection.
    out_ch : int
        Number of output channels.
    kernel : int, optional
        Kernel size used by the convolutional blocks. Default is 7.
    """
    def __init__(self, in_ch, skip_ch, out_ch, kernel=7):
        super().__init__()

        self.up = nn.Sequential(
            nn.Upsample(
                scale_factor=2,
                mode='linear',
                align_corners=False
            ),
            nn.Conv1d(
                in_ch,
                out_ch,
                kernel_size=3,
                padding=1
            ),
            nn.GELU()
        )

        self.skip_gate = AttentionSkipGate(
            x_ch=out_ch,
            skip_ch=skip_ch
        )
        self.block = ConvBlock(out_ch + skip_ch, out_ch, kernel)
        self.block2 = ConvBlock(out_ch, out_ch, kernel)


    def forward(self, x, skip):
        """
        Upsamples decoder features and fuses them with an attention-filtered
        encoder skip connection.

        Parameters
        ----------
        x : torch.Tensor
            Decoder input tensor.
        skip : torch.Tensor
            Encoder feature tensor used as a skip connection.

        Returns
        -------
        torch.Tensor
            Fused decoder feature representation.
        """
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(
                x,
                size=skip.shape[-1],
                mode='linear',
                align_corners=False
            )

        skip = self.skip_gate(x, skip)

        x = torch.cat([x, skip], dim=1)
        x = self.block(x)
        x = self.block2(x)

        return x


# Multiscale Bottleneck
class MultiScaleBottleneck(nn.Module):
    """
    Bottleneck block that sequentially applies convolutions with multiple
    kernel sizes and combines the result with a residual connection.

    Parameters
    ----------
    channels : int
        Number of input and output channels.
    """
    def __init__(self, channels):
        super().__init__()
        self.conv3 = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),
            nn.GELU()
        )

        self.conv5 = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=5,
                padding=2
            ),
            nn.GELU()
        )

        self.conv7 = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=7,
                padding=3
            ),
            nn.GELU()
        )

        self.proj = nn.Conv1d(
            channels,
            channels,
            kernel_size=1
        )

    def forward(self, x):
        """
        Extracts features at multiple temporal scales and applies a residual
        connection.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Multi-scale feature representation.
        """
        residual = x

        x = self.conv3(x)
        x = self.conv5(x)
        x = self.conv7(x)

        x = self.proj(x)

        return F.gelu(x + residual)


# Skip Gate
class AttentionSkipGate(nn.Module):
    """
    Attention gate for filtering encoder skip features using decoder features.

    Parameters
    ----------
    x_ch : int
        Number of channels in the decoder feature representation.
    skip_ch : int
        Number of channels in the encoder skip representation.
    inter_ch : int or None, optional
        Number of intermediate attention channels. If None, it is computed
        from the input channel dimensions.
    """
    def __init__(self, x_ch, skip_ch, inter_ch=None):
        super().__init__()

        if inter_ch is None:
            inter_ch = max(min(x_ch, skip_ch) // 2, 1)

        # Decoder projection
        self.theta_x = nn.Conv1d(
            x_ch,
            inter_ch,
            kernel_size=1,
            bias=False
        )

        # Encoder skip projection
        self.phi_skip = nn.Conv1d(
            skip_ch,
            inter_ch,
            kernel_size=1,
            bias=False
        )

        # Attention coefficients
        self.psi = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(
                inter_ch,
                1,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x, skip):
        """
        Computes attention coefficients from decoder and encoder features and
        applies them to the skip connection.

        Parameters
        ----------
        x : torch.Tensor
            Decoder feature representation.
        skip : torch.Tensor
            Encoder feature representation used as the skip connection.

        Returns
        -------
        torch.Tensor
            Attention-weighted skip features.
        """
        attention = self.theta_x(x) + self.phi_skip(skip)
        alpha = self.psi(attention)

        return skip * alpha


# ============================================================
# Full Model
# ============================================================
class FusionUNetFNO(nn.Module):
    """
    Hybrid U-Net and Fourier neural operator architecture for seismic
    phase-arrival detection.

    The model combines convolutional and spectral feature extraction in the
    encoder, multi-scale processing in the bottleneck, attention-gated skip
    connections in the decoder, and output heads for the P-wave and S-wave
    predictions (plus an optional auxiliary head).

    Parameters
    ----------
    input_channels : int, optional
        Number of input waveform channels. Default is 3.
    base_ch : int, optional
        Number of feature channels at the first encoder resolution level.
        Default is 8.
    base_norm : int, optional
        Number of groups used by GroupNorm in the refinement block.
        Default is 2.
    modes : int or None, optional
        Number of frequency knots of the first hybrid block; the second and
        the bottleneck use 3/4 and 1/2 of it. If None, one knot every
        `df_knot` Hz in every block. Default is 16.
    fs0 : float, optional
        Sampling rate [Hz] of the input waveform. Each hybrid block gets the
        rate of its own input (fs0/2, fs0/4, fs0/8). Default is 100.0.
    f_max, nyq_frac, df_knot : float, optional
        Passed to the spectral branches (see SpectralConv1d).
    hybrid : bool, optional
        If False, every HybridSpectralBlock is a ConvBlock ("FUFNO 0").
        Default is True.
    use_spectral, use_gate, local_width : optional
        Ablation flags of the hybrid blocks (see HybridSpectralBlock).
    anti_alias : bool, optional
        Whether to apply `lowpass` before every stride-2 step. Default is False.
    use_aux_head : bool, optional
        Whether to keep the third output, trained on max(P, S) to help training
        and never used for picking. If False, the output has 2 channels.
        Default is True.
    """
    def __init__(
            self,
            input_channels=3,
            base_ch=8,
            base_norm=2,
            modes=16,
            fs0=100.0,
            f_max=20.0,
            nyq_frac=0.8,
            df_knot=0.25,
            hybrid=True,
            use_spectral=True,
            use_gate=True,
            local_width=1,
            anti_alias=False,
            use_aux_head=True
        ):
        super().__init__()
        self.n_outputs = 3 if use_aux_head else 2
        spec = dict(
            f_max=f_max,
            nyq_frac=nyq_frac,
            df_knot=df_knot,
            use_spectral=use_spectral,
            use_gate=use_gate,
            local_width=local_width
        )

        # Encoder
        self.enc1 = DownsampleBlock(
            input_channels,
            base_ch,
            kernel=7,
            hybrid=False,
            anti_alias=anti_alias
        )
        self.enc2 = DownsampleBlock(
            base_ch,
            base_ch * 2,
            kernel=5,
            hybrid=hybrid,
            modes=modes,
            fs=fs0 / 2,
            anti_alias=anti_alias,
            **spec
        )
        self.enc3 = DownsampleBlock(
            base_ch * 2,
            base_ch * 4,
            kernel=3,
            hybrid=hybrid,
            modes=None if modes is None else int((3/4)*modes),
            fs=fs0 / 4,
            anti_alias=anti_alias,
            **spec
        )

        # Bottleneck
        if hybrid:
            self.bottleneck = HybridSpectralBlock(
                base_ch * 4,
                base_ch * 4,
                kernel=3,
                modes=None if modes is None else int((1/2)*modes),
                fs=fs0 / 8,
                **spec
            )
        else:
            self.bottleneck = ConvBlock(base_ch * 4, base_ch * 4, kernel=3)
        self.bottleneck_multi = MultiScaleBottleneck(base_ch * 4)

        # Decoder
        self.dec3 = UpsampleBlock(
            base_ch * 4,
            base_ch * 4,
            base_ch * 2,
            kernel=3
        )
        self.dec2 = UpsampleBlock(
            base_ch * 2,
            base_ch * 2,
            base_ch,
            kernel=5
        )
        self.dec1 = UpsampleBlock(
            base_ch,
            base_ch,
            base_ch,
            kernel=7
        )

        # Refinement
        self.refine = nn.Sequential(
            nn.Conv1d(base_ch, base_ch, kernel_size=5, padding=2),
            nn.GroupNorm(base_norm, base_ch),
            nn.GELU(),

            nn.Conv1d(base_ch, base_ch // 2, kernel_size=5, padding=2),
            nn.GroupNorm(base_norm, base_ch // 2),
            nn.GELU()
        )

        # Output Heads
        self.outP = nn.Conv1d(base_ch // 2, 1, kernel_size=1)
        self.outS = nn.Conv1d(base_ch // 2, 1, kernel_size=1)
        self.outN = None
        if use_aux_head:
            self.outN = nn.Conv1d(base_ch // 2, 1, kernel_size=1)

        self.apply(self._init_weights)

    # Weight Init
    def _init_weights(self, m):
        """
        Initializes the trainable weights of the model layers.

        Convolutional layers are initialized using Kaiming normal initialization,
        linear layers using Xavier uniform initialization, and spectral
        convolution weights using a normal distribution.

        Parameters
        ----------
        m : torch.nn.Module
            Module whose parameters are initialized.
        """
        if isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(
                m.weight,
                nonlinearity='relu'
            )

            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)

            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, SpectralConv1d):
            nn.init.normal_(
                m.weights[..., 0],
                mean=0.0,
                std=0.02
            )

            nn.init.normal_(
                m.weights[..., 1],
                mean=0.0,
                std=0.02
            )

    def forward(self, x):
        """
        Performs a forward pass through the FusionUNetFNO model.

        The input is processed through the encoder, bottleneck, decoder, and
        refinement stages before being passed to the output heads.

        Parameters
        ----------
        x : torch.Tensor
            Input waveform tensor with shape (batch, input_channels, time).

        Returns
        -------
        torch.Tensor
            Logits of the P-wave and S-wave predictions (and of the auxiliary
            head, if enabled) with shape (batch, n_outputs, time).
        """
        # Encoder
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)

        # Bottleneck
        x = self.bottleneck(x)
        x = self.bottleneck_multi(x)

        # Decoder
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        # Refinement
        x = self.refine(x)

        # Output Heads
        xP = self.outP(x)
        xS = self.outS(x)
        if self.outN is None:
            return torch.cat([xP, xS], dim=1)

        xN = self.outN(x)
        out = torch.cat([xP, xS, xN], dim=1)

        return out
