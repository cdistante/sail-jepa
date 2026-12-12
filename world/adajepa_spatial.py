"""Sample the four environmental sources on the actual AdaJEPA cell centres."""

from dataclasses import replace

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ._geo import normalise_time, offset_latitude_longitude


class _Field:
    """Vectorized multilinear interpolation on a loaded provider's native axes."""

    def __init__(self, dataset, time_name, variables, *, persist_single_time=False):
        times = dataset[time_name].values.astype("datetime64[ns]")
        self.epoch = times[0]
        self.persist = persist_single_time and len(times) == 1
        self.has_depth = "depth" in dataset[variables[0]].dims
        names = (time_name, "depth", "latitude", "longitude") if self.has_depth else (time_name, "latitude", "longitude")
        axes = [(times - self.epoch) / np.timedelta64(1, "s"), *(dataset[k].values for k in names[1:])]
        values = np.stack([dataset[name].transpose(*names).values for name in variables], axis=-1)
        self.interpolator = RegularGridInterpolator(axes, values, bounds_error=True)

    def sample(self, latitude, longitude, when, *, depth=0.0):
        seconds = (normalise_time(when) - self.epoch) / np.timedelta64(1, "s")
        points = [np.full(latitude.shape, 0.0 if self.persist else seconds)]
        if self.has_depth:
            points.append(np.full(latitude.shape, depth))
        return self.interpolator(np.column_stack((*points, latitude, longitude)))

    def nearest_wet(self, latitude, longitude, when, maximum_distance, *, depth=0.):
        """Same bounded nearest native sea cell, without rebuilding xarray.

        Temporal interpolation precedes the wet-mask check. This does not
        fill dry cells or extend the configured coastal fallback radius.
        """
        from ._geo import normalise_longitude
        axes = self.interpolator.grid
        values = self.interpolator.values
        seconds = float((normalise_time(when)-self.epoch)/np.timedelta64(1,'s'))
        if self.persist:
            seconds = 0.
        if not axes[0][0] <= seconds <= axes[0][-1]:
            raise ValueError('Time outside native field coverage')
        i = min(max(int(np.searchsorted(axes[0],seconds))-1,0),len(axes[0])-2)
        if len(axes[0]) == 1:
            field = values[0]
        else:
            weight = (seconds-axes[0][i])/(axes[0][i+1]-axes[0][i])
            field = np.asarray(values[i],dtype=float)*(1-weight)+np.asarray(values[i+1],dtype=float)*weight
        if self.has_depth:
            depths = axes[1]
            if len(depths) != 1 or depth != depths[0]:
                raise ValueError('Fast nearest-wet sampling requires a single matching depth')
            field = field[0]
        valid = np.isfinite(field).all(axis=-1)
        lat,lon = np.meshgrid(axes[-2],axes[-1],indexing='ij')
        north = (lat-latitude)*111320.
        east = normalise_longitude(lon-longitude)*111320.*np.cos(np.radians(latitude))
        distance = np.where(valid,np.hypot(north,east),np.inf)
        row,col = np.unravel_index(np.argmin(distance),distance.shape)
        if distance[row,col] > maximum_distance:
            raise ValueError(f'Nearest complete sea cell is {distance[row,col]:.0f} m away, beyond {maximum_distance:.0f} m fallback limit')
        return field[row,col].copy()


class SpatialEnvironmentSampler:
    """Populate only the depth, wind, waves and current planes of a LocalGrid.

    The environmental model receives native forecast interpolation on a finer
    lattice; the sea state has exactly the resolution of its source products.
    The physical planner can continue using its original grid.
    """

    def __init__(self, world):
        if any(layer is None or not layer.loaded for layer in (world.weather, world.waves, world.currents, world.bathymetry)):
            raise ValueError("Spatial maps require loaded wind, wave, current and bathymetry layers.")
        self.world = world
        self.wind = _Field(world.weather.dataset, "valid_time", ("u10", "v10"))
        self.waves = _Field(world.waves._require_dataset(), "time", world.waves._VARIABLES)
        self.current = _Field(world.currents._require_dataset(), "time", world.currents._VARIABLES,
                              persist_single_time=world.currents.persist_single_snapshot)

    def _depth(self, latitude, longitude):
        layer = self.world.bathymetry
        raster = layer._require_dataset()
        transform = getattr(raster, "transform", None)
        north_up = transform is None or (transform.b == transform.d == 0 and transform.a > 0 and transform.e < 0)
        if not north_up or (raster.crs is not None and raster.crs.to_epsg() != 4326):
            return np.asarray([layer.depth(lat, lon) for lat, lon in zip(latitude, longitude)])
        bounds = raster.bounds
        columns = np.floor((longitude - bounds.left) * raster.width / (bounds.right - bounds.left)).astype(int)
        rows = np.floor((bounds.top - latitude) * raster.height / (bounds.top - bounds.bottom)).astype(int)
        if (rows < 0).any() or (rows >= raster.height).any() or (columns < 0).any() or (columns >= raster.width).any():
            raise ValueError("Spatial grid extends outside the bathymetry raster.")
        # Several tens of fine model cells commonly share the same native GEBCO pixel.
        _, first, inverse = np.unique(rows * raster.width + columns, return_index=True, return_inverse=True)
        values = [layer.depth(latitude[i], longitude[i]) for i in first]
        return np.asarray(values)[inverse]

    def populate(self, grid, observation):
        """Return a new named occupancy grid in the same east/north frame."""
        offsets = (np.arange(grid.cells) - (grid.cells - 1) / 2) * grid.resolution
        east, north = np.meshgrid(offsets, -offsets)
        lat, lon = offset_latitude_longitude(grid.origin_latitude, grid.origin_longitude, east.ravel(), north.ravel())
        when = observation.time
        # The centre point lets a prescribed wind stress act consistently on every cell.
        wind = self.wind.sample(np.append(lat, grid.origin_latitude), np.append(lon, grid.origin_longitude), when)
        if not np.isfinite(wind).all():
            raise ValueError("Missing wind on spatial grid.")
        raw_wind = complex(*wind[-1])
        observed_wind = complex(observation.wind.u, observation.wind.v)
        vectors = wind[:-1, 0] + 1j * wind[:-1, 1]
        vectors = vectors * (observed_wind / raw_wind) if abs(raw_wind) > 1e-9 else vectors + (observed_wind - raw_wind)
        sea = self.waves.sample(lat, lon, when)
        height = sea[:, 0].copy()
        for i in np.flatnonzero(~np.isfinite(sea).all(axis=1)):
            height[i] = self.world.waves.sample(lat[i], lon[i], when).height
        depth = observation.current.depth
        current = self.current.sample(lat, lon, when, depth=depth)
        missing = ~np.isfinite(current).all(axis=1)
        if missing.any():
            current[missing] = self.world.currents.recover_masked_grid(lat[missing], lon[missing], when, depth)
        planes = {"depth": self._depth(lat, lon), "wind_u": vectors.real, "wind_v": vectors.imag,
                  "wave_height": height, "current_u": current[:, 0], "current_v": current[:, 1]}
        data = grid.data.copy()
        for name, values in planes.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Missing {name} on spatial grid.")
            data[grid.channels.index(name)] = values.reshape(grid.cells, grid.cells)
        return replace(grid, data=data)
