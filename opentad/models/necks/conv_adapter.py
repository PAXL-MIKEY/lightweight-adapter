import torch.nn as nn
import torch.nn.functional as F

from ..builder import NECKS
from .fpn import FPNIdentity


class ConvTemporalAdapter(nn.Module):
    """Plain temporal convolution adapter for [B, C, T] features."""

    def __init__(
        self,
        channels=512,
        kernel_size=3,
        residual=True,
    ):
        super().__init__()

        self.residual = residual
        padding = kernel_size // 2

        self.dwconv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
        )
        self.pwconv = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.gate = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1).to(dtype=x.dtype)
            x_masked = x * mask
        else:
            x_masked = x

        local = self.dwconv(x_masked)
        local = self.pwconv(local)
        local = self.norm(local.permute(0, 2, 1)).permute(0, 2, 1)
        local = F.gelu(local)

        out = self.gate(x_masked) * local
        if self.residual:
            out = x + out

        if mask is not None:
            out = out * mask
        return out


@NECKS.register_module()
class ConvFPNIdentity(nn.Module):
    """FPNIdentity followed by ConvTemporalAdapter on selected FPN levels."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_levels=0,
        scale_factor=2.0,
        start_level=0,
        end_level=-1,
        norm_cfg=dict(type="LN"),
        kernel_size=3,
        residual=True,
        adapter_levels=None,
        share_adapter=True,
    ):
        super().__init__()

        self.fpn = FPNIdentity(
            in_channels=in_channels,
            out_channels=out_channels,
            num_levels=num_levels,
            scale_factor=scale_factor,
            start_level=start_level,
            end_level=end_level,
            norm_cfg=norm_cfg,
        )

        if adapter_levels is None:
            adapter_levels = self.fpn.end_level - self.fpn.start_level
        self.adapter_levels = adapter_levels
        self.share_adapter = share_adapter

        if share_adapter:
            self.adapter = ConvTemporalAdapter(
                channels=out_channels,
                kernel_size=kernel_size,
                residual=residual,
            )
        else:
            self.adapters = nn.ModuleList(
                [
                    ConvTemporalAdapter(
                        channels=out_channels,
                        kernel_size=kernel_size,
                        residual=residual,
                    )
                    for _ in range(adapter_levels)
                ]
            )

    def forward(self, inputs, fpn_masks):
        fpn_feats, new_fpn_masks = self.fpn(inputs, fpn_masks)

        conv_feats = []
        for i, feat in enumerate(fpn_feats):
            if i < self.adapter_levels:
                if self.share_adapter:
                    feat = self.adapter(feat, new_fpn_masks[i])
                else:
                    feat = self.adapters[i](feat, new_fpn_masks[i])
            conv_feats.append(feat)

        return tuple(conv_feats), new_fpn_masks
