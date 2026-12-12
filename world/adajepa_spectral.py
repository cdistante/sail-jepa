"""Learnable, per-field Gevrey masks for environmental AdaJEPA maps."""

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .occupancy import OccupancyGrid


_FAMILIES = ("wind", "waves", "bathymetry", "current")
_FAMILY_BY_CHANNEL = {
    **{family: family for family in _FAMILIES},
    "wind_u": "wind", "wind_v": "wind", "wave_height": "waves",
    "depth": "bathymetry", "current_u": "current", "current_v": "current",
}


def validate_occupancy_channels(metadata: dict, input_channels: int) -> None:
    """Check declared four-map or native layout, including legacy native archives."""
    layouts = {len(_FAMILIES): _FAMILIES, len(OccupancyGrid.CHANNELS): OccupancyGrid.CHANNELS}
    if input_channels not in layouts:
        raise ValueError("CJS filtering requires four physical maps or ten occupancy grid channels.")
    if "channels" in metadata:
        if tuple(metadata["channels"] or ()) != layouts[input_channels]:
            raise ValueError(f"Archive channel order must match {layouts[input_channels]}.")
    elif (input_channels != len(OccupancyGrid.CHANNELS) or metadata.get("schema_version") != 1
          or "experiment_config" not in metadata):
        raise ValueError("Missing occupancy channel names in the CJS input archive.")


class CJSSpectralFilter2D(nn.Module):
    """Apply exp(-c |xi|^(1/s)) to each physical map in Fourier space.

    The default input order is wind, waves, bathymetry, current. Pass
    `OccupancyGrid.CHANNELS` for the native environmental grid. Vector
    components share their physical family's response. Traffic, coastline
    distance, goal and restricted-area maps always pass through unchanged.
    """

    def __init__(self, height: int, width: int, channel_names: Sequence[str] | None = None):
        super().__init__()
        if height < 1 or width < 1:
            raise ValueError("Spectral filter grid dimensions must be positive.")
        self.height, self.width = height, width
        self.channel_names = tuple(_FAMILIES if channel_names is None else channel_names)
        allowed = set(OccupancyGrid.CHANNELS) | set(_FAMILIES)
        if (len(set(self.channel_names)) != len(self.channel_names)
                or not set(self.channel_names).issubset(allowed)):
            raise ValueError("CJS map channel names must be recognised and unique.")
        channels = [i for i, name in enumerate(self.channel_names) if name in _FAMILY_BY_CHANNEL]
        families = [_FAMILIES.index(_FAMILY_BY_CHANNEL[self.channel_names[i]]) for i in channels]
        if len(set(families)) != len(_FAMILIES):
            raise ValueError("CJS input requires wind, waves, bathymetry and current.")
        self.register_buffer("field_indices", torch.tensor(channels), persistent=False)
        self.register_buffer("family_indices", torch.tensor(families), persistent=False)

        # Approximate the boundary value s_current=1 with a finite trainable parameter.
        s_initial = torch.tensor([1.4, 1.3, 2.5, 1.0001])
        self.s_raw = nn.Parameter(torch.log(torch.expm1(s_initial - 1.0)))
        self.c_raw = nn.Parameter(torch.tensor([-2.0, -1.8, -4.5, -2.5]))
        fy = torch.fft.fftfreq(height)
        fx = torch.fft.rfftfreq(width)
        radius = torch.hypot(fy[:, None], fx[None, :])
        self.register_buffer("frequency_radius", radius / radius.max().clamp_min(1e-12), persistent=False)

    def forward(self, local_maps: torch.Tensor) -> torch.Tensor:
        shape = (len(self.channel_names), self.height, self.width)
        if local_maps.ndim != 4 or tuple(local_maps.shape[1:]) != shape:
            raise ValueError(f"Expected CJS maps of shape [batch, {shape}], got {tuple(local_maps.shape)}.")
        if not local_maps.is_floating_point():
            raise TypeError("CJS requires real floating-point maps.")
        # FFT support for half precision depends on hardware and grid dimensions.
        dtype = torch.float64 if local_maps.dtype == torch.float64 else torch.float32
        fields = local_maps.index_select(1, self.field_indices).to(dtype)
        s = 1.0 + F.softplus(self.s_raw.to(dtype))
        c = F.softplus(self.c_raw.to(dtype))
        radius = self.frequency_radius.to(dtype)
        # A positive base avoids a 0*log(0) gradient when learning s. At DC
        # the transfer function is exactly one, regardless of the parameters.
        power = radius.clamp_min(torch.finfo(dtype).tiny).pow(1.0 / s[:, None, None])
        mask = torch.exp(-c[:, None, None] * power).masked_fill(radius == 0, 1.0)
        # Subtract one spatially constant reference, so a broadcast plane
        # passes through bit-for-bit even when the FFT roundtrip has roundoff.
        reference = fields[..., :1, :1]
        spectrum = torch.fft.rfft2(fields - reference, norm="ortho")
        filtered = torch.fft.irfft2(spectrum * mask.index_select(0, self.family_indices),
                                    s=(self.height, self.width), norm="ortho")
        return local_maps.index_copy(1, self.field_indices, (filtered + reference).to(local_maps.dtype))
