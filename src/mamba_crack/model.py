from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


FALLBACK_MAX_SEQLEN = 256


class DynamicSnakeConv(nn.Module):
    """Compact learned-offset convolution for curvilinear local features."""

    def __init__(self, in_channels: int, out_channels: int, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        self.offset = nn.Conv2d(in_channels, 18, kernel_size=3, padding=1) if enabled else None
        self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.base_grid = self._make_grid()

    @staticmethod
    def _make_grid() -> torch.Tensor:
        coordinates = torch.tensor(
            [[-1, -1], [0, -1], [1, -1], [-1, 0], [0, 0], [1, 0], [-1, 1], [0, 1], [1, 1]],
            dtype=torch.float32,
        )
        return coordinates.view(1, 9, 1, 1, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return F.gelu(self.projection(inputs))
        batch, _, height, width = inputs.shape
        offsets = self.offset(inputs).view(batch, 9, 2, height, width).permute(0, 1, 3, 4, 2)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=inputs.device),
            torch.linspace(-1, 1, width, device=inputs.device),
            indexing="ij",
        )
        center = torch.stack((x, y), dim=-1).view(1, 1, height, width, 2)
        scale = torch.tensor((2 / max(width - 1, 1), 2 / max(height - 1, 1)), device=inputs.device)
        samples = center + self.base_grid.to(inputs.device) * scale + offsets.tanh() * scale
        sampled = torch.stack(
            [F.grid_sample(inputs, samples[:, index], mode="bilinear", padding_mode="border", align_corners=True) for index in range(9)],
            dim=1,
        ).mean(dim=1)
        return F.gelu(self.projection(sampled))


def diagonal_snake_indices(height: int, width: int, device: torch.device) -> torch.Tensor:
    diagonals: list[list[int]] = []
    for diagonal in range(height + width - 1):
        current = []
        for row in range(height):
            column = diagonal - row
            if 0 <= column < width:
                current.append(row * width + column)
        if diagonal % 2:
            current.reverse()
        diagonals.append(current)
    return torch.tensor([index for diagonal in diagonals for index in diagonal], device=device)


def _invert(indices: torch.Tensor) -> torch.Tensor:
    inverse = torch.empty_like(indices)
    inverse[indices] = torch.arange(indices.numel(), device=indices.device)
    return inverse


def _scan_orders(height: int, width: int, snake: bool, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    base_a = diagonal_snake_indices(height, width, device) if snake else torch.arange(height * width, device=device)
    base_b = torch.arange(height * width, device=device)
    orderings = []
    for base in (base_a, base_b):
        orderings.append((base, _invert(base)))
        orderings.append((base.flip(0), _invert(base.flip(0))))
    return orderings


def _selective_scan_reference(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D_skip: torch.Tensor) -> torch.Tensor:
    batch, length, channels = u.shape
    state_size = A.shape[-1]
    state = u.new_zeros((batch, channels, state_size))
    outputs = []
    for step in range(length):
        delta_t = delta[:, step]
        a_bar = torch.exp(delta_t.unsqueeze(-1) * A.unsqueeze(0))
        bu = (delta_t * u[:, step]).unsqueeze(-1) * B[:, step].unsqueeze(1)
        state = a_bar * state + bu
        outputs.append(torch.einsum("bcn,bn->bc", state, C[:, step]))
    y = torch.stack(outputs, dim=1)
    return y + u * D_skip.view(1, 1, -1)


class SS2D(nn.Module):
    """Four-directional 2-D selective state-space scan."""

    def __init__(self, channels: int, state_size: int, snake_scan: bool = True) -> None:
        super().__init__()
        self.snake_scan = snake_scan
        self.channels = channels
        self.state_size = state_size
        self.backend = "fallback_backend"
        self._mamba = None

        try:
            from mamba_ssm import Mamba  # type: ignore

            self._mamba = Mamba(d_model=channels, d_state=state_size, d_conv=3, expand=2)
            self.backend = "mamba_ssm"
        except Exception:
            self._mamba = None
            self.in_norm = nn.LayerNorm(channels)
            self.in_proj = nn.Linear(channels, channels * 2)
            self.dwconv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
            self.dt_proj = nn.Linear(channels, channels)
            self.x_proj = nn.Linear(channels, state_size * 2 + channels)
            self.A_log = nn.Parameter(torch.log(torch.arange(1, state_size + 1, dtype=torch.float32).view(1, state_size).expand(channels, -1).clone()))
            self.skip = nn.Parameter(torch.ones(channels))
            self.output_projection = nn.Linear(channels, channels)

    def _scan_once(self, sequence: torch.Tensor) -> torch.Tensor:
        if self._mamba is not None:
            return self._mamba(sequence)
        projected, gate = self.in_proj(self.in_norm(sequence)).chunk(2, dim=-1)
        x = self.dwconv(projected.transpose(1, 2)).transpose(1, 2)
        x = F.silu(x)
        x_dbl = self.x_proj(x)
        B, C, dt = torch.split(x_dbl, [self.state_size, self.state_size, self.channels], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log).to(sequence.device)
        y = _selective_scan_reference(x, delta, A, B, C, self.skip.to(sequence.device))
        y = y * F.silu(gate)
        return self.output_projection(y)

    def _scan_orderings(self, height: int, width: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return _scan_orders(height, width, self.snake_scan, device)

    def forward(self, inputs: torch.Tensor, snake_scan: Optional[bool] = None) -> torch.Tensor:
        batch, channels, height, width = inputs.shape
        use_snake = self.snake_scan if snake_scan is None else snake_scan
        scan_inputs = inputs
        if self._mamba is None:
            length = height * width
            if length > FALLBACK_MAX_SEQLEN:
                scale = (FALLBACK_MAX_SEQLEN / length) ** 0.5
                scan_height = max(1, int(height * scale))
                scan_width = max(1, int(width * scale))
                scan_inputs = F.adaptive_avg_pool2d(
                    inputs, (scan_height, scan_width)
                )
        scan_height, scan_width = scan_inputs.shape[-2:]
        sequence = scan_inputs.flatten(2).transpose(1, 2)
        merged = torch.zeros_like(sequence)
        for ordering, inverse in _scan_orders(scan_height, scan_width, use_snake, inputs.device):
            scanned = self._scan_once(sequence.index_select(1, ordering))
            merged = merged + scanned.index_select(1, inverse)
        output = (merged / 4).transpose(1, 2).reshape(batch, channels, scan_height, scan_width)
        if (scan_height, scan_width) != (height, width):
            output = F.interpolate(output, size=(height, width), mode="bilinear", align_corners=False)
        return output


class GatedBottleneckConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 2, 8)
        self.features = nn.Conv2d(channels, hidden * 2, kernel_size=1)
        self.depthwise = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.output = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features, gate = self.features(inputs).chunk(2, dim=1)
        features = F.gelu(self.depthwise(features))
        return inputs + self.output(features * torch.sigmoid(gate))


def _group_norm(channels: int) -> nn.GroupNorm:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = _group_norm(out_channels)
        self.refine = GatedBottleneckConv(out_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.refine(F.gelu(self.norm(self.down(inputs))))


class AtrousPyramid(nn.Module):
    """ASPP with the paper's dilation rates, default ``[6, 12, 18]``."""

    def __init__(self, channels: int, dilations: tuple[int, ...] = (6, 12, 18)) -> None:
        super().__init__()
        branch_channels = max(channels // 4, 8)
        branches: list[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
                _group_norm(branch_channels),
                nn.GELU(),
            )
        ]
        for dilation in dilations:
            branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        branch_channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    _group_norm(branch_channels),
                    nn.GELU(),
                )
            )
        self.branches = nn.ModuleList(branches)
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
            nn.GELU(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(branch_channels * (len(branches) + 1), channels, kernel_size=1, bias=False),
            _group_norm(channels),
            nn.GELU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        parts = [branch(inputs) for branch in self.branches]
        pooled = self.pool(inputs)
        pooled = F.interpolate(pooled, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        parts.append(pooled)
        return self.project(torch.cat(parts, dim=1))


class SkipFuse(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.combine = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _group_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.combine(torch.cat((upsampled, skip), dim=1))


class MambaSegmenter(nn.Module):
    """DSConv, SS2D, and GBC, with an optional multi-scale decoder.

    The decoder follows Ai et al.: ASPP at dilations 6/12/18, encoder skips, and
    learnable softmax weights over upsampled scales.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        model_config = config["model"]
        channels = model_config["base_channels"]
        self.use_multiscale = bool(model_config.get("use_multiscale", False))
        self.feature_extractor = DynamicSnakeConv(
            model_config["in_channels"], channels, enabled=model_config["use_dsconv"]
        )
        self.mamba_core = SS2D(channels, model_config["state_size"], model_config["snake_scan"])
        self.gated_bottleneck = GatedBottleneckConv(channels)
        self.output_head = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.constant_(self.output_head.bias, -2.0)
        if not self.use_multiscale:
            return
        dilations = tuple(int(rate) for rate in model_config.get("aspp_dilations", [6, 12, 18]))
        self.down1 = EncoderStage(channels, channels * 2)
        self.down2 = EncoderStage(channels * 2, channels * 4)
        self.down3 = EncoderStage(channels * 4, channels * 8)
        self.aspp = AtrousPyramid(channels * 8, dilations)
        self.up2 = SkipFuse(channels * 8, channels * 4, channels * 4)
        self.up1 = SkipFuse(channels * 4, channels * 2, channels * 2)
        self.up0 = SkipFuse(channels * 2, channels, channels)
        self.scale_projections = nn.ModuleList(
            [
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
                nn.Conv2d(channels * 4, channels, kernel_size=1, bias=False),
                nn.Conv2d(channels * 8, channels, kernel_size=1, bias=False),
            ]
        )
        # Softmax of these logits is about 0.66 / 0.19 / 0.12 / 0.03, so the
        # full-resolution skip starts with most of the weight. The coarse ASPP
        # map can still gain weight if it helps, but it does not blur thin cracks
        # at the start of training.
        self.scale_weights = nn.Parameter(torch.tensor([2.0, 0.75, 0.25, -1.0], dtype=torch.float32))

    def _aggregate(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        weights = torch.softmax(self.scale_weights, dim=0)
        target = features[0].shape[-2:]
        fused = None
        for weight, projection, feature in zip(weights, self.scale_projections, features):
            aligned = projection(feature)
            if aligned.shape[-2:] != target:
                aligned = F.interpolate(aligned, size=target, mode="bilinear", align_corners=False)
            term = weight * aligned
            fused = term if fused is None else fused + term
        return fused

    def forward(self, inputs: torch.Tensor, snake_scan: Optional[bool] = None) -> torch.Tensor:
        features = self.feature_extractor(inputs)
        features = features + self.mamba_core(features, snake_scan=snake_scan)
        features = self.gated_bottleneck(features)
        if not self.use_multiscale:
            return torch.sigmoid(self.output_head(features))
        half = self.down1(features)
        quarter = self.down2(half)
        bottleneck = self.down3(quarter)
        context = self.aspp(bottleneck) + bottleneck
        decoded_quarter = self.up2(context, quarter)
        decoded_half = self.up1(decoded_quarter, half)
        decoded = self.up0(decoded_half, features)
        fused = self._aggregate((decoded, decoded_half, decoded_quarter, context))
        return torch.sigmoid(self.output_head(fused))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)