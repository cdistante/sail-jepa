"""Surface-current layer for the Maritime World Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import xarray as xr

from config import CURRENTS, CURRENT_SAMPLING

from ._geo import TimeLike, local_east_north_metres, normalise_longitude, normalise_time
from ._netcdf import coverage_summary, ensure_in_coverage, load_temporal_netcdf


@dataclass(frozen=True)
class Current:
    """Water velocity in the East-North-Up navigation frame.

    ``direction`` is the direction *towards* which water flows, clockwise from
    true north.  Components and speed are in metres per second.
    """

    u: float
    v: float
    speed: float
    direction: float
    depth: float


class Currents:
    """Load and interpolate HYCOM current fields."""

    _VARIABLES = ("water_u", "water_v")
    _PROVIDER = "HYCOM"

    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        persist_single_snapshot: bool = True,
        coastal_fallback_max_distance_metres: float = float(
            CURRENT_SAMPLING["coastal_fallback_max_distance_metres"]
        ),
        latitude_bounds: tuple[float, float] | None = None,
        longitude_bounds: tuple[float, float] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else Path(CURRENTS)
        self.persist_single_snapshot = persist_single_snapshot
        if coastal_fallback_max_distance_metres < 0.0:
            raise ValueError("coastal_fallback_max_distance_metres must be non-negative.")
        self.coastal_fallback_max_distance_metres = float(
            coastal_fallback_max_distance_metres
        )
        self.latitude_bounds = latitude_bounds
        self.longitude_bounds = longitude_bounds
        self._dataset: xr.Dataset | None = None
        self._reported_coastal_fallback_cells: set[tuple[float, float]] = set()

    @property
    def loaded(self) -> bool:
        return self._dataset is not None

    def load(self) -> "Currents":
        """Load all HYCOM NetCDF fields from the configured directory."""

        self.close()
        self._dataset = load_temporal_netcdf(
            self.data_dir,
            self._VARIABLES,
            latitude_bounds=self.latitude_bounds,
            longitude_bounds=self.longitude_bounds,
        )
        return self

    def current(
        self,
        latitude: float,
        longitude: float,
        when: TimeLike,
        depth: float = 0.0,
    ) -> Current:
        """Interpolate the water velocity at the requested depth in metres."""

        dataset = self._require_dataset()
        longitude = float(normalise_longitude(longitude))
        if self.persist_single_snapshot and dataset.time.size == 1:
            # The current downloader requests HYCOM's present surface field.
            # Use it as a frozen disturbance for an episode rather than
            # invalidating every world step after that one timestamp.
            normalise_time(when)
            time = ensure_in_coverage(
                dataset,
                latitude,
                longitude,
                dataset.time.values[0],
                depth=depth if "depth" in dataset.coords else None,
            )
        else:
            time = ensure_in_coverage(
                dataset,
                latitude,
                longitude,
                when,
                depth=depth if "depth" in dataset.coords else None,
            )
        spatial_field = self._time_depth_field(dataset, time, depth)
        u, v = self._spatial_point(spatial_field, latitude, longitude)
        if not np.all(np.isfinite([u, v])):
            u, v = self._nearest_valid_coastal_current(
                spatial_field,
                latitude=float(latitude),
                longitude=longitude,
            )

        return Current(
            u=u,
            v=v,
            speed=float(np.hypot(u, v)),
            direction=float(np.degrees(np.arctan2(u, v)) % 360.0),
            depth=float(depth),
        )

    def sample(
        self,
        latitude: float,
        longitude: float,
        when: TimeLike,
        depth: float = 0.0,
    ) -> Current:
        """Alias for :meth:`current` to match the world-layer interface."""

        return self.current(latitude, longitude, when, depth)

    def info(self) -> dict[str, object] | None:
        """Return coverage metadata, including available depth levels."""

        if self._dataset is None:
            return None
        summary = coverage_summary(self._dataset)
        if "depth" in self._dataset.coords:
            summary["depth_range"] = (
                float(self._dataset.depth.values.min()),
                float(self._dataset.depth.values.max()),
            )
        summary["persistent_single_snapshot"] = self.persist_single_snapshot
        summary["coastal_fallback_max_distance_metres"] = (
            self.coastal_fallback_max_distance_metres
        )
        return summary

    def close(self) -> None:
        """Release loaded data."""

        if self._dataset is not None:
            self._dataset.close()
        self._dataset = None
        self._reported_coastal_fallback_cells.clear()

    def _require_dataset(self) -> xr.Dataset:
        if self._dataset is None:
            raise RuntimeError("Currents are not loaded. Call load() first.")
        return self._dataset

    @staticmethod
    def _time_depth_field(dataset, time, depth):
        field = dataset
        for name, value in (("time", time), ("depth", depth)):
            if name in field.coords:
                field = field.sel({name: value}) if field.coords[name].size == 1 else field.interp({name: value})
        return field

    def _spatial_point(self, field, latitude, longitude):
        coordinates = {}
        for name, value in (("latitude", latitude), ("longitude", longitude)):
            if field.coords[name].size == 1:
                field = field.sel({name: float(value)})
            else:
                coordinates[name] = float(value)
        if coordinates:
            field = field.interp(coordinates)
        return tuple(float(field[name].item()) for name in self._VARIABLES)

    def recover_masked_grid(self, latitude, longitude, when, depth=0.0):
        """Recover masked fast-interpolation queries on one timestamp/depth slab."""
        dataset = self._require_dataset()
        latitude = np.asarray(latitude, dtype=float)
        longitude = normalise_longitude(np.asarray(longitude, dtype=float))
        requested_time = normalise_time(when)
        if self.persist_single_snapshot and dataset.time.size == 1:
            requested_time = dataset.time.values[0]
        for reduce in (np.min, np.max):
            time = ensure_in_coverage(dataset, reduce(latitude), reduce(longitude), requested_time,
                                      depth=depth if "depth" in dataset.coords else None)
        field = self._time_depth_field(dataset, time, depth)

        # A temporal/depth corner can be masked even when spatial interpolation
        # on the chosen slab succeeds. Try that interpolation before sea-cell fallback.
        spatial = field
        coordinates = {}
        for name, values in (("latitude", latitude), ("longitude", longitude)):
            if field.coords[name].size == 1:
                spatial = spatial.isel({name: 0})
            else:
                coordinates[name] = xr.DataArray(values, dims="point")
        if coordinates:
            spatial = spatial.interp(coordinates)
        vectors = np.stack([np.broadcast_to(spatial[name].values, latitude.shape)
                            for name in self._VARIABLES], axis=-1)
        # xarray interpolates a scalar in two 1-D passes and a point vector in
        # one 2-D pass. At an exact axis node the methods can use opposite
        # neighboring intervals, which matters when one neighbor is masked.
        on_axis = np.zeros(latitude.shape, dtype=bool)
        for name, values in (("latitude", latitude), ("longitude", longitude)):
            if field.coords[name].size > 1:
                on_axis |= np.isin(values, field.coords[name].values)
        for i in np.flatnonzero(on_axis):
            vectors[i] = self._spatial_point(field, latitude[i], longitude[i])
        missing = ~np.isfinite(vectors).all(axis=1)
        if missing.any():
            vectors[missing] = self._nearest_coastal_vectors(field, latitude[missing], longitude[missing])
        return vectors

    def _nearest_valid_coastal_current(self, spatial_field, *, latitude, longitude):
        vector = self._nearest_coastal_vectors(spatial_field, np.array([latitude]), np.array([longitude]))[0]
        return float(vector[0]), float(vector[1])

    def _nearest_coastal_vectors(self, spatial_field, latitude, longitude):
        """Use the scalar tangent-plane metric and preserve row-major tie order."""
        if self.coastal_fallback_max_distance_metres <= 0.0:
            raise ValueError("Current interpolation returned missing data.")
        try:
            u, v = (spatial_field[name].transpose("latitude", "longitude").values for name in self._VARIABLES)
        except ValueError as error:
            raise ValueError("Current interpolation returned missing data.") from error
        rows, columns = np.nonzero(np.isfinite(u) & np.isfinite(v))
        if not len(rows):
            raise ValueError("Current interpolation returned missing data: no valid sea cells.")
        sea_lat = np.asarray(spatial_field.latitude.values, dtype=float)[rows]
        sea_lon = np.asarray(spatial_field.longitude.values, dtype=float)[columns]
        vectors = np.empty((len(latitude), 2))
        # Cap pairwise distance memory on large regional forecast grids.
        batch = max(1, 250_000 // len(rows))
        for start in range(0, len(latitude), batch):
            part = slice(start, start + batch)
            east, north = local_east_north_metres(sea_lat, sea_lon, latitude[part, None], longitude[part, None])
            distance = np.hypot(east, north)
            indices = np.argmin(distance, axis=1)
            nearest = distance[np.arange(len(indices)), indices]
            too_far = nearest > self.coastal_fallback_max_distance_metres
            if np.any(too_far):
                raise ValueError(
                    "Current interpolation returned missing coastal data; nearest valid sea cell "
                    f"is {nearest[too_far][0]:.0f} m away, beyond the "
                    f"{self.coastal_fallback_max_distance_metres:.0f} m fallback limit."
                )
            vectors[part, 0] = u[rows[indices], columns[indices]]
            vectors[part, 1] = v[rows[indices], columns[indices]]
            _, first = np.unique(indices, return_index=True)
            for i in np.sort(first):
                cell = (float(sea_lat[indices[i]]), float(sea_lon[indices[i]]))
                if cell not in self._reported_coastal_fallback_cells:
                    warnings.warn(
                        f"{self._PROVIDER} interpolation touched a masked coastal cell; using nearest valid sea "
                        f"current {nearest[i]:.0f} m away at ({cell[0]:.5f}, {cell[1]:.5f}).",
                        RuntimeWarning, stacklevel=3,
                    )
                    self._reported_coastal_fallback_cells.add(cell)
        return vectors
