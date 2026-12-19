import itertools
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .protocol import Design

Shape = tuple[int, ...]


def partition(x: Tensor, window: Shape) -> Tensor:
    b, d, h, w, c = x.shape
    z, y, t = window
    grid = x.reshape(b, d // z, z, h // y, y, w // t, t, c)
    return grid.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, z * y * t, c)


def restore(x: Tensor, size: Shape, window: Shape) -> Tensor:
    d, h, w = size
    z, y, t = window
    cells = x.reshape(-1, d // z, h // y, w // t, z, y, t, x.size(-1))
    return cells.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(-1, d, h, w, x.size(-1))


def relative_positions(window: Shape) -> Tensor:
    axes = [torch.arange(n) for n in window]
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
    delta = coords[:, :, None] - coords[:, None, :]
    for i, n in enumerate(window):
        delta[i] += n - 1
    return (delta[0] * (2 * window[1] - 1) + delta[1]) * (2 * window[2] - 1) + delta[2]


def boundary_mask(size: Shape, padded: Shape, window: Shape, shift: Shape) -> Tensor:
    axes = []
    for n, p, s, k in zip(size, padded, shift, window, strict=True):
        source = (torch.arange(p) + s) % p
        axes.append(torch.where(source < n, (source - s) // k, -p - 1))
    labels = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    tags = partition(labels.unsqueeze(0), window)
    cross = (tags[:, :, None, :] != tags[:, None, :, :]).any(-1)
    return torch.zeros_like(cross, dtype=torch.float32).masked_fill(cross, float("-inf"))


class Neighborhood(nn.Module):
    mask: Tensor
    index: Tensor

    def __init__(self, channels: int, heads: int, size: Shape, requested: list[int], shifted: bool):
        super().__init__()
        self.size = size
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.window: Shape = tuple(min(x, y) for x, y in zip(size, requested, strict=True))
        self.shift: Shape = tuple(
            w // 2 if shifted and n > w else 0 for n, w in zip(size, self.window, strict=True)
        )
        self.padded: Shape = tuple(
            math.ceil(n / w) * w for n, w in zip(size, self.window, strict=True)
        )
        self.register_buffer(
            "mask", boundary_mask(size, self.padded, self.window, self.shift), persistent=False
        )
        self.register_buffer("index", relative_positions(self.window), persistent=False)
        self.offset = nn.Parameter(torch.empty(math.prod(2 * w - 1 for w in self.window), heads))
        nn.init.trunc_normal_(self.offset, std=0.02)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.mix = nn.Linear(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        b, d, h, w, c = x.shape
        dz, dy, dx = self.padded
        grid = F.pad(x, (0, 0, 0, dx - w, 0, dy - h, 0, dz - d))
        if any(self.shift):
            grid = torch.roll(grid, tuple(-s for s in self.shift), (1, 2, 3))
        tiles = partition(grid, self.window)
        count, tokens, _ = tiles.shape
        packed = self.qkv(tiles).reshape(count, tokens, 3, self.heads, c // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        affinity = (q * self.scale) @ k.transpose(-1, -2)
        relative = self.offset[self.index].permute(2, 0, 1)
        logits = (affinity + relative).reshape(b, -1, self.heads, tokens, tokens)
        masked = logits + self.mask[None, :, None]
        weights = masked.flatten(0, 1).softmax(-1).to(v.dtype)
        out = (weights @ v).transpose(1, 2).reshape(count, tokens, c)
        grid = restore(self.mix(out), self.padded, self.window)
        if any(self.shift):
            grid = torch.roll(grid, self.shift, (1, 2, 3))
        return grid[:, :d, :h, :w]


class SwinUnit(nn.Module):
    def __init__(
        self, width: int, heads: int, size: Shape, window: list[int], ratio: int, shifted: bool
    ):
        super().__init__()
        self.before = nn.LayerNorm(width)
        self.attend = Neighborhood(width, heads, size, window, shifted)
        self.after = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * ratio),
            nn.GELU(),
            nn.Linear(width * ratio, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attend(self.before(x))
        residual: Tensor = self.after(x)
        return x + residual


class Merge(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(width * 8), nn.Linear(width * 8, width * 2, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        _, z, y, w, _ = x.shape
        aligned = F.pad(x, (0, 0, 0, w % 2, 0, y % 2, 0, z % 2))
        octants = [
            aligned[:, i::2, j::2, k::2] for i, j, k in itertools.product(range(2), repeat=3)
        ]
        merged: Tensor = self.projection(torch.cat(octants, dim=-1))
        return merged


class PortalSwin(nn.Module):
    def __init__(self, d: Design):
        super().__init__()
        e = d.engineering
        self.chunk = e.microblocks
        self.patch = (e.patch[0], e.patch[1], e.patch[2])
        self.grid: Shape = tuple(
            n // p for n, p in zip([d.reported.slices, *e.field], e.patch, strict=True)
        )
        width = e.channels
        self.stem = nn.Conv3d(1, width, self.patch, stride=self.patch)
        self.norm = nn.LayerNorm(width)
        stages: list[nn.Module] = []
        size = self.grid
        for index, (layers, heads) in enumerate(zip(e.layers, e.heads, strict=True)):
            if index:
                stages.append(Merge(width))
                width *= 2
                size = tuple((n + 1) // 2 for n in size)
            for i in range(layers):
                stages.append(SwinUnit(width, heads, size, e.window, e.mlp_ratio, i % 2 == 1))
        stages.append(nn.LayerNorm(width))
        self.stages = nn.Sequential(*stages)
        self.width = width

    def features(
        self, x: Tensor, mask: Tensor | None = None, token: Tensor | None = None
    ) -> Tensor:
        patches = self.norm(self.stem(x).movedim(1, -1))
        if mask is not None and token is not None:
            patches = torch.where(mask[..., None], token, patches)
        output: Tensor = self.stages(patches)
        return output

    def encode(self, x: Tensor) -> Tensor:
        return self.features(x).mean((1, 2, 3))

    def forward(self, x: Tensor) -> Tensor:
        groups = []
        for block in torch.split(x, self.chunk):
            if self.training:
                groups.append(checkpoint(self.encode, block, use_reentrant=False))
            else:
                groups.append(self.encode(block))
        return torch.cat(groups)


class MaskedVolume(nn.Module):
    def __init__(self, d: Design):
        super().__init__()
        self.trunk = PortalSwin(d)
        self.mask_token = nn.Parameter(torch.zeros(d.engineering.channels))
        self.fraction = d.engineering.mask_fraction
        self.expand = 2 ** (len(d.engineering.layers) - 1)
        self.decode = nn.Linear(self.trunk.width, math.prod(self.trunk.patch) * self.expand**3)

    def draw(self, x: Tensor) -> Tensor:
        count = math.prod(self.trunk.grid)
        selected = max(1, min(count - 1, round(count * self.fraction)))
        indices = torch.rand(len(x), count, device=x.device).argsort(dim=1)
        return (indices < selected).reshape(len(x), *self.trunk.grid)

    def error(self, x: Tensor, mask: Tensor) -> Tensor:
        encoded = self.trunk.features(x, mask, self.mask_token)
        b, z, y, w, _ = encoded.shape
        s = self.expand
        detail = self.decode(encoded).reshape(b, z, y, w, s, s, s, -1)
        reconstructed = detail.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, z * s, y * s, w * s, -1)
        d, h, t = self.trunk.grid
        predicted: Tensor = reconstructed[:, :d, :h, :t]
        target = partition(x.movedim(1, -1), self.trunk.patch).reshape(b, d, h, t, -1)
        return (predicted - target).abs().mean(-1)[mask].mean()

    def forward(self, x: Tensor) -> Tensor:
        errors = []
        for block in torch.split(x, self.trunk.chunk):
            mask = self.draw(block)
            loss = checkpoint(self.error, block, mask, use_reentrant=False)
            errors.append(loss * len(block))
        return torch.stack(errors).sum() / len(x)
