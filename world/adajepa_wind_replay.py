"""GFS, wave and surface-current replays for the archived November missions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr
from shapely import union_all
from shapely.geometry import shape

from config import BATHYMETRY, DATA, WEATHER
from ._geo import normalise_longitude, normalise_time
from .adajepa_spatial import _Field
from .bathymetry import Bathymetry, Seabed
from .coastline import Coastline
from .currents import Current, Currents
from .waves import Wave, Waves
from .weather import Weather, Wind
from .world import MaritimeWorld


def marine_input_files(waves_dir, currents_dir):
    """Require a pair of nonempty archive directories, or neither for the original replay."""
    if waves_dir is None and currents_dir is None:
        return []
    if waves_dir is None or currents_dir is None:
        raise ValueError("Supply both --waves-dir and --currents-dir for a marine replay.")
    files = []
    for directory in (waves_dir, currents_dir):
        found = sorted(Path(directory).glob("*.nc"))
        if not found:
            raise ValueError(f"No NetCDF files in marine archive directory {directory}.")
        files.extend(found)
    return files


def _check_marine_times(dataset, label):
    """Require a time series covering all seven noon launches through the hour-long runs."""
    times = dataset.time.values.astype("datetime64[ns]")
    start, end = np.datetime64("2026-11-19T12"), np.datetime64("2026-11-25T13")
    if len(times) < 2 or times[0] > start or times[-1] < end:
        raise ValueError(f"{label} must cover 19 November 12:00 through 25 November 13:00 UTC.")
    deltas = np.diff(times)
    relevant = deltas[(times[:-1] < end) & (times[1:] > start)]
    if (relevant <= np.timedelta64(0, "s")).any() or relevant.max() > min(
        np.median(relevant), np.timedelta64(24, "h")
    ):
        raise ValueError(f"{label} has a missing time step or coarser than daily cadence in the replay week.")


class _WindArchive(Weather):
    """Use the native weather loader, with vectorized linear interpolation for speed."""

    def load(self):
        super().load()
        self.dataset = self.dataset.sel(valid_time=slice('2026-11-19', '2026-11-25'))
        expected = np.arange(np.datetime64('2026-11-19T00'), np.datetime64('2026-11-26T00'),
                             np.timedelta64(3, 'h'))
        if not np.array_equal(self.dataset.valid_time.values, expected):
            raise ValueError("Expected all 56 three-hourly GFS fields for 19–25 November.")
        self.field = _Field(self.dataset, "valid_time", ("u10", "v10"))
        return self

    def sample(self, latitude, longitude, when):
        u, v = self.field.sample(np.atleast_1d(latitude), np.atleast_1d(self._normalise_longitude(longitude)), when)[0]
        if not np.isfinite([u, v]).all():
            raise ValueError("Missing GFS wind components at the requested position and time.")
        return Wind(float(u), float(v), float(np.hypot(u, v)), float((np.degrees(np.arctan2(u, v)) + 180) % 360))


class _WindowWind(_WindArchive):
    """Load only the GFS fields bracketing the simulation window."""

    def __init__(self, files, start, end):
        super().__init__(latitude_bounds=(37., 44.), longitude_bounds=(13.5, 22.))
        self.files = files
        step = np.timedelta64(3, "h")
        first = start.astype("datetime64[3h]").astype("datetime64[ns]")
        last = end.astype("datetime64[3h]").astype("datetime64[ns]")
        if last < end:
            last += step
        self.expected_times = np.arange(first, last + step, step)

    def load(self):
        self.close()
        fields = []
        for path in self.files:
            lead = int(path.stem.rsplit("_f", 1)[1])
            valid = self._forecast_run_time(path) + np.timedelta64(lead, "h")
            if self.expected_times[0] <= valid <= self.expected_times[-1]:
                fields.append(self._load_forecast(path))
        if not fields:
            raise ValueError("Requested replay is outside GFS wind archive coverage.")
        data = xr.concat(fields, dim="valid_time", coords="minimal", compat="override").sortby("valid_time")
        if not np.array_equal(data.valid_time.values, self.expected_times):
            raise ValueError("GFS wind archive does not cover the requested window at three-hour cadence.")
        self.dataset = data
        self.field = _Field(data, "valid_time", ("u10", "v10"))
        self.loaded = True
        return self


class _StillWaves(Waves):
    def sample(self, latitude, longitude, when):
        return Wave(0., 0., 0.)


class _StillCurrents(Currents):
    def sample(self, latitude, longitude, when, depth=0.):
        return Current(0., 0., 0., 0., float(depth))


class _ArchivedWaves(Waves):
    """Point queries use the same native grid as AdaJEPA, with circular directions."""

    _COMPONENTS = ("VHM0", "VTPK", "direction_east", "direction_north")

    def load(self):
        super().load()
        data = self._require_dataset()
        angle = np.deg2rad(data.VMDR)
        self._vectors = data.assign(direction_east=np.sin(angle), direction_north=np.cos(angle))
        self._field = _Field(self._vectors, "time", self._COMPONENTS)
        return self

    def wave(self, latitude, longitude, when):
        self._require_dataset()
        longitude = float(normalise_longitude(longitude))
        values = self._field.sample(np.array([latitude]), np.array([longitude]), when)[0]
        if not np.isfinite(values).all():
            values = self._field.nearest_wet(latitude, longitude, when, self.max_nearest_valid_distance_metres)
        height, period, east, north = values
        if np.hypot(east, north) < 1e-7:
            # A perfectly opposed pair of directions has no circular mean.
            return Wave(float(height), float('nan'), float(period))
        return Wave(float(height), float(np.degrees(np.arctan2(east, north)) % 360.), float(period))

    def close(self):
        self._vectors = self._field = None
        super().close()


class _ArchivedCurrents(Currents):
    _PROVIDER = "Archived current"

    def load(self):
        super().load()
        self._field = _Field(self._require_dataset(), "time", self._VARIABLES)
        return self

    def current(self, latitude, longitude, when, depth=0.):
        self._require_dataset()
        longitude = float(normalise_longitude(longitude))
        u, v = self._field.sample(np.array([latitude]), np.array([longitude]), when, depth=depth)[0]
        if not np.isfinite([u, v]).all():
            if not self._field.has_depth or len(self._field.interpolator.grid[1]) == 1:
                u, v = self._field.nearest_wet(latitude, longitude, when,
                                              self.coastal_fallback_max_distance_metres, depth=depth)
            else:
                return super().current(latitude, longitude, when, depth)
        return Current(float(u), float(v), float(np.hypot(u, v)), float(np.degrees(np.arctan2(u, v)) % 360.), float(depth))

    def close(self):
        self._field = None
        super().close()


class _SurfaceCurrents(_ArchivedCurrents):

    @classmethod
    def _require_surface(cls, depth):
        if depth != 0.:
            raise ValueError(f"This {cls._PROVIDER} archive supplies only surface currents at depth 0 m.")

    def current(self, latitude, longitude, when, depth=0.):
        self._require_surface(depth)
        return super().current(latitude, longitude, when, depth)

    def recover_masked_grid(self, latitude, longitude, when, depth=0.):
        self._require_surface(depth)
        return super().recover_masked_grid(latitude, longitude, when, depth)


class _SMOCSurfaceCurrents(_SurfaceCurrents):
    _PROVIDER = "SMOC"


class _MEDSurfaceCurrents(_SurfaceCurrents):
    _PROVIDER = "Copernicus MED-PHY"


class _NetCDFBathymetry(Bathymetry):
    """Read the geographic GEBCO NetCDF, indexing its native south-to-north axis."""

    def load(self):
        sources = sorted(BATHYMETRY.glob('gebco_*_n*_s*_w*_e*.nc'))
        sources = [path for path in sources if 'sub_ice' not in path.name]
        if len(sources) != 1:
            raise ValueError("Expected one standard GEBCO NetCDF grid.")
        self.path = sources[0]
        with xr.open_dataset(self.path) as dataset:
            lat = dataset.lat.values
            lon = dataset.lon.values
            self.values = dataset.elevation.transpose('lat','lon').load().values
        self.dx, self.dy = lon[1] - lon[0], lat[1] - lat[0]
        if self.dx <= 0 or self.dy <= 0 or not np.allclose(np.diff(lon), self.dx) or not np.allclose(np.diff(lat), self.dy):
            raise ValueError("Expected a regular geographic GEBCO grid.")
        bounds = SimpleNamespace(left=lon[0]-self.dx/2, bottom=lat[0]-self.dy/2,
                                 top=lat[-1]+self.dy/2, right=lon[-1]+self.dx/2)
        self._dataset = SimpleNamespace(bounds=bounds, width=len(lon), height=len(lat), crs=None)
        return self

    def sample(self, latitude, longitude):
        grid = self._require_dataset()
        col = int(np.floor((longitude-grid.bounds.left)/self.dx))
        row = int(np.floor((latitude-grid.bounds.bottom)/self.dy))
        if not (0 <= col < grid.width and 0 <= row < grid.height):
            raise ValueError("Position outside GEBCO grid.")
        elev = float(self.values[row,col])
        if not np.isfinite(elev):
            raise ValueError("Missing GEBCO elevation.")
        return Seabed(elev, max(-elev, 0.), elev >= 0)

    def close(self):
        self.values = self._dataset = None


class _GeoJSONCoastline(Coastline):
    def load(self):
        data = json.loads(self.path.read_text())
        crs = data.get('crs', {}).get('properties', {}).get('name', 'CRS84')
        if not (crs.endswith('CRS84') or crs.endswith('4326')):
            raise ValueError("Expected a WGS84 coastline.")
        geometries = [shape(f['geometry']) for f in data['features']]
        if not geometries:
            raise ValueError("Expected at least one coastline geometry.")
        self._geometry = union_all(geometries)
        self._feature_count = len(geometries)
        return self


def wind_only_world(weather_dir: Path | str | None = None) -> MaritimeWorld:
    """Load the real seven-day wind and static layers, and prescribed zero sea forcing."""
    weather = _WindArchive(weather_dir, latitude_bounds=(37.,44.), longitude_bounds=(14.,22.)).load()
    wind = weather.dataset
    # Constant fields use the same domain and time range as the observed GFS.
    axes = dict(time=wind.valid_time.values[[0,-1]], latitude=wind.latitude.values[[0,-1]],
                longitude=wind.longitude.values[[0,-1]])
    dims = tuple(axes)
    zero = np.zeros((2,2,2))
    waves, currents = _StillWaves(), _StillCurrents()
    for layer in (waves, currents):
        layer._dataset = xr.Dataset({name:(dims,zero) for name in layer._VARIABLES}, coords=axes)
    return MaritimeWorld(weather=weather, waves=waves, currents=currents, bathymetry=_NetCDFBathymetry(),
                         coastline=_GeoJSONCoastline()).load()


def november_replay_world(waves_dir=None, currents_dir=None, *, weather_dir=None) -> MaritimeWorld:
    """Load both archived marine layers when supplied; otherwise reproduce the wind control."""
    if not marine_input_files(waves_dir, currents_dir):
        return wind_only_world(weather_dir)
    waves = _ArchivedWaves(waves_dir)
    currents = _ArchivedCurrents(currents_dir, persist_single_snapshot=False)
    world = MaritimeWorld(weather=_WindArchive(weather_dir, latitude_bounds=(37., 44.), longitude_bounds=(14., 22.)),
                          waves=waves, currents=currents, bathymetry=_NetCDFBathymetry(), coastline=_GeoJSONCoastline())
    try:
        world.load()
        for label, layer in (("Waves", waves), ("Currents", currents)):
            _check_marine_times(layer._require_dataset(), label)
    except Exception:
        world.close()
        raise
    return world


MARINE_ARCHIVES = ("otranto-monthly", "naples-weekly", "otranto-weekly",
                   "all-routes-20261206", "taranto-smoc-20261206")


def _archive_layout(name):
    if name not in MARINE_ARCHIVES:
        raise ValueError(f"Unknown marine archive {name!r}. Choose from {', '.join(MARINE_ARCHIVES)}.")
    if name in ("otranto-monthly", "all-routes-20261206", "taranto-smoc-20261206"):
        expanded = name != "otranto-monthly"
        root = DATA / "marine" / ("all_routes_20261119_20261206" if expanded else "otranto_v2_monthly")
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        wind_root = WEATHER if expanded else root / "weather"
        wind = [wind_root / filename for filename in sorted(manifest["wind_files_sha256"])]
        current_folder = "currents_taranto_smoc" if name == "taranto-smoc-20261206" else ("currents" if expanded else "current")
        return root / "waves", root / current_folder, wind, manifest_path
    root = DATA / "marine" / "20261119_20261125"
    wind = sorted(WEATHER.glob("gfs_med_202611*.nc"))
    return root / "waves", root / "currents", wind, root / "gridded_sources" / "waves.json"


def marine_archive_files(name) -> list[Path]:
    """Files defining a named replay, suitable for experiment provenance and cache keys."""
    waves, currents, wind, metadata = _archive_layout(name)
    return [*wind, *marine_input_files(waves, currents), metadata]


def _weekly_patch(ledger, name):
    # The weekly NetCDFs share a mostly empty container between the two sites.
    # Crop to the actual request rectangle so that interpolation cannot cross that gap.
    locations = json.loads(ledger.read_text())["locations"]
    naples = name == "naples-weekly"
    selected = [loc for loc in locations if (loc["requested_longitude"] < 16.) == naples]
    bounds = {}
    for axis in ("latitude", "longitude"):
        coords = [loc[f"requested_{axis}"] for loc in selected]
        # Returned SMOC nodes differ from the requested positions by up to ~2 m.
        bounds[f"{axis}_bounds"] = (min(coords) - 0.0002, max(coords) + 0.0002)
    return bounds


def _require_hourly_window(data, label, start, end):
    times = data.time.values.astype("datetime64[ns]")
    if not len(times) or start < times[0] or end > times[-1]:
        raise ValueError(f"{label} archive does not cover the requested UTC window {start} through {end}.")
    first = np.searchsorted(times, start, side="right") - 1
    last = np.searchsorted(times, end, side="left")
    if np.any(np.diff(times[first:last + 1]) != np.timedelta64(1, "h")):
        raise ValueError(f"Missing hourly {label} field in the requested replay window.")


def marine_replay_world(archive, *, start_time, end_time, route=None, ais=None) -> MaritimeWorld:
    """Load real wind, waves, surface currents, GEBCO and coastline for a named archive.

    The monthly V2 subset covers Otranto and Brindisi. Weekly replays use one
    of the two published November 19–25 sampling rectangles. The December 6
    archive spans all route regions with native MED-PHY surface currents.
    A separately named SMOC alternative covers the masked Taranto coast.
    Times are UTC.
    An optional GPX Route or sequence of (latitude, longitude) points is checked
    before the first simulation step. Each runtime query retains grid bounds.
    """
    start, end = normalise_time(start_time), normalise_time(end_time)
    if end < start:
        raise ValueError("The replay end time precedes its start time.")
    wave_dir, current_dir, wind, metadata = _archive_layout(archive)
    monthly = archive == "otranto-monthly"
    expanded = archive in ("all-routes-20261206", "taranto-smoc-20261206")
    bounds = {} if monthly or expanded else _weekly_patch(metadata, archive)
    waves = _ArchivedWaves(wave_dir, max_nearest_valid_distance_metres=6500. if monthly or expanded else 12000., **bounds)
    current_type = _MEDSurfaceCurrents if archive == "all-routes-20261206" else _SMOCSurfaceCurrents
    currents = current_type(current_dir, persist_single_snapshot=False, **bounds)
    world = MaritimeWorld(weather=_WindowWind(wind, start, end), waves=waves, currents=currents,
                          bathymetry=_NetCDFBathymetry(), coastline=_GeoJSONCoastline(), ais=ais)
    try:
        world.load()
        for label, layer in (("wave", waves), ("current", currents)):
            _require_hourly_window(layer._require_dataset(), label, start, end)
        if route is not None:
            for index, point in enumerate(getattr(route, "waypoints", route), start=1):
                lat, lon = (point.latitude, point.longitude) if hasattr(point, "latitude") else point
                try:
                    world.weather.sample(lat, lon, start)
                    sea = waves.sample(lat, lon, start)
                    currents.sample(lat, lon, start)
                    if world.bathymetry.sample(lat, lon).is_land:
                        raise ValueError("GEBCO identifies the waypoint as land.")
                    if not np.isfinite(sea.direction):
                        raise ValueError("Undefined wave direction.")
                except ValueError as exc:
                    raise ValueError(f"Waypoint {index} ({lat}, {lon}) outside usable {archive} coverage: {exc}") from exc
    except Exception:
        world.close()
        raise
    return world
