import torch.nn.functional as F
import torch.nn as nn
import torch


# ===================================================================================================
# ===================================================================================================
#                                   FusionUNetFNO
# ===================================================================================================
# ===================================================================================================

class SpectralConv1d(nn.Module):
    """
    One-dimensional spectral convolution layer operating in the Fourier domain.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    modes1 : int
        Number of Fourier modes retained for the spectral convolution.
    """
    def __init__(self, in_channels, out_channels, modes1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1

        self.scale = 1 / (in_channels * out_channels)

        self.weights = nn.Parameter(
            self.scale * torch.randn(
                in_channels, out_channels, modes1, 2) )


    def compl_mul1d(self, input, weights):
        """
        Performs a complex-valued one-dimensional multiplication between Fourier
        coefficients and learnable spectral weights.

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

    def forward(self, x):
        """
        Applies the spectral convolution to an input waveform.

        The input is transformed to the Fourier domain, the selected low-frequency
        modes are multiplied by learnable complex weights, and the result is
        transformed back to the time domain.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Spectral convolution output with shape
            (batch, out_channels, time).
        """
        B, _, T = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)

        out_ft = torch.zeros(
            B, self.out_channels,
            T // 2 + 1,
            dtype=torch.cfloat,
            device=x.device
        )

        weights = torch.view_as_complex(self.weights)
        out_ft[:, :, :self.modes1] = self.compl_mul1d(
            x_ft[:, :, :self.modes1],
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
            dilation=dilation)

        if in_ch != out_ch:
            self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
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
        y = self.block(x)

        return F.gelu(y + self.skip(x))


# Hybrid Spectral Block
class HybridSpectralBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7, dilation=1, modes=16):
        super().__init__()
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
        modes : int, optional
            Number of Fourier modes used by the spectral branch. Default is 16.
        """
        padding = dilation * (kernel - 1) // 2
        # Local branch
        self.local = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=padding, dilation=dilation),
            nn.GELU(),
        )

        # Spectral branch
        self.spectral = SpectralConv1d(in_ch, out_ch, modes1=modes)

        # Learnable fusion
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
        spectral_feat = self.spectral(x)

        fusion = torch.cat( [local_feat, spectral_feat], dim=1)
        alpha = self.gate(fusion)
        fused = local_feat + alpha * spectral_feat

        return F.gelu(fused + self.skip(x))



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
    use_spectral : bool, optional
        Whether to use a hybrid spectral block for feature extraction.
        Default is False.
    modes : int, optional
        Number of Fourier modes used when the spectral block is enabled.
        Default is 32.
    """
    def __init__(self, in_ch, out_ch, kernel=7, use_spectral=False, modes=32):
        super().__init__()
        padding = kernel // 2
        if use_spectral:
            self.block = HybridSpectralBlock(in_ch, out_ch, kernel, modes=modes)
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
        down = self.down(feat)

        return feat, down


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
    connections in the decoder, and three output heads for P-wave, S-wave,
    and combined predictions.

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
    modes : int, optional
        Number of Fourier modes used by the spectral convolution blocks.
        Default is 16.
    """
    def __init__( self, input_channels=3, base_ch=8, base_norm=2, modes=16 ):
        super().__init__()
        # Encoder
        self.enc1 = DownsampleBlock(
            input_channels,
            base_ch,
            kernel=7,
            use_spectral=False)
        self.enc2 = DownsampleBlock(
            base_ch,
            base_ch * 2,
            kernel = 5,
            use_spectral=True,
            modes=modes)
        self.enc3 = DownsampleBlock(
            base_ch * 2,
            base_ch * 4,
            kernel = 3,
            use_spectral=True,
            modes=int((3/4)*modes))

        # Bottleneck
        self.bottleneck = HybridSpectralBlock(
            base_ch * 4,
            base_ch * 4,
            kernel = 3,
            modes=int((1/2)*modes))
        self.bottleneck_multi = MultiScaleBottleneck(base_ch * 4)

        # Decoder
        self.dec3 = UpsampleBlock(
            base_ch * 4,
            base_ch * 4,
            base_ch * 2,
            kernel=3)
        self.dec2 = UpsampleBlock(
            base_ch * 2,
            base_ch * 2,
            base_ch,
            kernel=5)
        self.dec1 = UpsampleBlock(
            base_ch,
            base_ch,
            base_ch,
            kernel=7)

        # Refinement
        self.refine = nn.Sequential(
            nn.Conv1d(base_ch, base_ch, kernel_size=5, padding=2 ),
            nn.GroupNorm(base_norm, base_ch),
            nn.GELU(),

            nn.Conv1d( base_ch, base_ch // 2, kernel_size=5, padding=2 ),
            nn.GroupNorm(base_norm, base_ch // 2),
            nn.GELU()
        )

        # Output Heads
        self.outP = nn.Conv1d(base_ch // 2, 1, kernel_size=1)
        self.outS = nn.Conv1d(base_ch // 2, 1, kernel_size=1)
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
                m.weight, nonlinearity='relu' )

            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)

            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, SpectralConv1d):
            nn.init.normal_(m.weights[..., 0],
                mean=0.0,std=0.02 )

            nn.init.normal_(m.weights[..., 1],
                mean=0.0, std=0.02 )

    def forward(self, x):
        """
        Performs a forward pass through the FusionUNetFNO model.

        The input is processed through the encoder, bottleneck, decoder, and
        refinement stages before being passed to the P-, S-, and combined-output
        heads.

        Parameters
        ----------
        x : torch.Tensor
            Input waveform tensor with shape (batch, input_channels, time).

        Returns
        -------
        torch.Tensor
            Concatenated P-wave, S-wave, and combined predictions with shape
            (batch, 3, time).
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

        xP = self.outP(x)
        xS = self.outS(x)
        xN = self.outN(x)
        out = torch.cat([xP, xS, xN], dim=1 )

        return out
