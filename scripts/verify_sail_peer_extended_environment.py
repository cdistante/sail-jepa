"""Verify an isolated forcing archive without registering or changing any replay.

Run from the project root using .venv-6dof-cuda/bin/python -m
scripts.verify_sail_peer_extended_environment [archive] [--output path.json].
The original archive can also be audited with the original directory as argument,
--weather data/weather and --end 2026-12-06T23:00:00.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import xarray as xr

from world._geo import METRES_PER_DEGREE_LATITUDE as M, normalise_longitude
from world.adajepa_wind_replay import (
    _ArchivedWaves, _MEDSurfaceCurrents, _NetCDFBathymetry, _SMOCSurfaceCurrents, _WindowWind,
)
from world.coverage_guidance import MarineCoverageBoundary
from world.scenario import Route


OLD = Path("data/marine/all_routes_20261119_20261206")
NEW = Path("data/marine/all_routes_20261119_20261218")
FROZEN = Path("runs/sail-jepa-final-20261210/missions/nominal")
START, OLD_END = np.datetime64("2026-11-19T00:00:00"), np.datetime64("2026-12-06T23:00:00")
HOUR = np.timedelta64(1, "h")
UNITS = {"water_u": "m s-1", "water_v": "m s-1", "VHM0": "m", "VMDR": "degree", "VTPK": "s"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wind_fields(folder, end):
    original = json.loads((OLD / "manifest.json").read_text())["wind_files_sha256"]
    files = sorted(folder.glob("gfs_med_*.nc"))
    valid, hashes = [], {}
    for path in files:
        match = re.fullmatch(r"gfs_med_(\d{8}_\d{2})_f(\d+)\.nc", path.name)
        check(match, f"Unexpected GFS filename {path}")
        cycle = np.datetime64(datetime.strptime(match[1], "%Y%m%d_%H"))
        lead = int(match[2]) * HOUR
        valid.append(cycle + lead)
        hashes[path.name] = digest(path)
        with xr.open_dataset(path, decode_timedelta=False) as ds:
            check(ds.time.values == cycle and ds.valid_time.values == valid[-1], f"GFS valid time {path}")
            factor = {"days": 24, "hours": 1, "minutes": 1 / 60, "seconds": 1 / 3600}
            hours = float(ds.step.values) * factor[ds.step.attrs["units"]]
            check(hours == int(match[2]), f"GFS forecast lead {path}")
            for name in ("u10", "v10"):
                field = ds[name]
                check(field.attrs.get("units") == "m s-1" and np.isfinite(field.values).all(),
                      f"Invalid GFS {name} field in {path}")
    check(all(hashes.get(k) == v for k, v in original.items()), "A frozen GFS field changed or is absent")
    stop = end.astype("datetime64[3h]").astype("datetime64[s]")
    if stop < end:
        stop += 3 * HOUR
    expected = np.arange(START, stop + HOUR, 3 * HOUR)
    check(np.array_equal(sorted(valid), expected), "Missing, duplicate or unrequested GFS field")
    return files, dict(fields=len(files), first_utc=str(START), last_utc=str(stop), interval_h=3,
                       unchanged_files=len(original), sha256=hashes)


def marine_layer(archive, name, times):
    folder = archive / name
    fn = "wave.nc" if name == "waves" else "current.nc"
    check(list(folder.glob("*.nc")) == [folder / fn], f"Expected exactly {folder / fn}")
    variables = ("VHM0", "VMDR", "VTPK") if name == "waves" else ("water_u", "water_v")
    with xr.open_dataset(folder / fn) as ds, xr.open_dataset(OLD / name / fn) as old:
        check(np.array_equal(ds.time.values, times), f"{name} hourly coverage mismatch")
        n = old.sizes["time"]
        check(np.array_equal(ds.time.values[:n], old.time.values), f"{name} historical times")
        for axis in ("latitude", "longitude"):
            check(np.array_equal(ds[axis], old[axis]) and (np.diff(ds[axis]) > 0).all(),
                  f"{name} changed {axis} coordinates")
        stats = {}
        for var in variables:
            check(ds[var].attrs.get("units") == UNITS[var], f"{name} {var} units")
            arr = ds[var].transpose("time", "latitude", "longitude").values
            check(np.array_equal(arr[:n], old[var].values, equal_nan=True), f"{name} changed frozen {var}")
            wet = np.isfinite(arr)
            check(not np.isinf(arr).any() and wet[0].any() and (wet == wet[0]).all(),
                  f"{name} {var} wet mask not constant")
            lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
            if var == "VHM0":
                check(lo >= 0, "Negative wave height")
            if var == "VTPK":
                check(lo > 0, "Nonpositive peak wave period")
            if var == "VMDR":
                check(0 <= lo <= hi <= 360, "Out-of-range wave direction")
            stats[var] = dict(min=lo, max=hi, units=UNITS[var], wet_cells=int(wet[0].sum()))
        return dict(fields=len(times), first_utc=str(times[0]), last_utc=str(times[-1]), interval_h=1,
                    unchanged_hours=n, constant_wet_masks=True, variables=stats, shape=dict(ds.sizes),
                    sha256=digest(folder / fn))


def route_sites(gp, checksum):
    path = FROZEN / "route_snapshot" / gp
    check(digest(path) == checksum, f"GPX changed at {path}")
    marks = Route.load_gpx(path).waypoints
    coords = np.array([(p.latitude, p.longitude) for p in marks])
    scale = M * np.array([1., np.cos(np.radians(coords[0, 0]))])
    distances = np.linalg.norm(np.diff(coords, axis=0) * scale, axis=1)
    samples = [np.linspace(a, b, int(np.ceil(d / 500)), endpoint=False)
               for a, b, d in zip(coords, coords[1:], distances)]
    return np.concatenate(samples + [coords[-1:]]), coords, scale


def test_hours(field, positions, times, radius=None, waves=False):
    """Test every site-hour. The bounded nearest wet cell is fixed by the verified static mask."""
    lat, lon = positions[:, 0], normalise_longitude(positions[:, 1])
    missing = ~np.isfinite(field.sample(lat, lon, times[0])).all(axis=-1)
    check(radius is not None or not missing.any(), "GFS interpolation failed")
    seconds = (times - field.epoch) / np.timedelta64(1, "s")
    values = field.interpolator.values
    check(not field.has_depth, "Expected two-dimensional marine products")
    # On a native hourly marine time the fallback uses exactly the selected cell's value.
    # Cross-check that selection against the actual replay at the beginning and the end.
    max_distance = 0.
    if missing.any():
        check(np.array_equal(field.interpolator.grid[0], seconds), "Expected native hourly coastal grid")
        valid = np.isfinite(values[0]).all(axis=-1)
        a, b = np.meshgrid(*field.interpolator.grid[-2:], indexing="ij")
        for x, y in zip(lat[missing], lon[missing]):
            dist = np.hypot((a - x) * M, normalise_longitude(b - y) * M * np.cos(np.radians(x)))
            ij = np.unravel_index(np.argmin(np.where(valid, dist, np.inf)), valid.shape)
            check(dist[ij] <= radius, f"Nearest wet cell outside radius at {x}, {y}")
            max_distance = max(max_distance, float(dist[ij]))
            samples = values[:, ij[0], ij[1]]
            check(np.isfinite(samples).all(), "Missing nearest wet cell")
            for i in (0, -1):
                np.testing.assert_allclose(samples[i], field.nearest_wet(x, y, times[i], radius), rtol=0, atol=1e-8)
            if waves:
                check(np.all(np.hypot(samples[:, 2], samples[:, 3]) >= 1e-7), "Undefined fallback wave direction")
    xy = np.column_stack((lat[~missing], lon[~missing]))
    if len(xy):
        for i in range(0, len(seconds), 48):
            batch = seconds[i:i + 48]
            samples = field.interpolator(np.column_stack((np.repeat(batch, len(xy)), np.tile(xy, (len(batch), 1)))))
            check(np.isfinite(samples).all(), "Nonfinite direct interpolation")
            if waves:
                check(np.all(np.hypot(samples[:, 2], samples[:, 3]) >= 1e-7), "Undefined wave direction")
    return dict(direct_sites=len(xy), nearest_wet_sites=int(missing.sum()), max_nearest_wet_m=max_distance,
                fallback_radius_m=radius)


def verify(archive, weather, end):
    start = START
    check(end >= OLD_END and end == end.astype("datetime64[h]"), "End must be a whole UTC hour after the old prefix")
    protocol = json.loads((FROZEN / "protocol.json").read_text())
    for path, checksum in protocol["environment_files_sha256"].items():
        check(digest(path) == checksum, f"Original input changed: {path}")
    times = np.arange(start, end + HOUR, HOUR)
    files, wind_stats = wind_fields(weather, end)
    layers = {key: marine_layer(archive, key, times) for key in ("waves", "currents", "currents_taranto_smoc")}
    manifest_path = archive / "manifest.json"
    manifest_digest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        check(manifest["wind_files_sha256"] == wind_stats["sha256"], "GFS files differ from manifest")
        check([np.datetime64(t.removesuffix("Z")) for t in manifest["common_coverage_utc"]] == [start, end],
              "Incorrect coverage dates in manifest")
        if end > OLD_END:
            check(manifest["route_files_sha256"] == protocol["routes"], "GPX manifest differs from benchmark")
            for name, stats in layers.items():
                check(stats["sha256"] == manifest[name]["output_sha256"], f"Wrong {name} file digest in manifest")
        manifest_digest = digest(manifest_path)
    layers["wind"] = wind_stats
    routes = {}
    epochs = sorted({t for t in (start, OLD_END, OLD_END + np.timedelta64(30, "m"), OLD_END + HOUR,
                                  OLD_END + 2 * HOUR, end) if t <= end})
    with ExitStack() as stack:
        def loaded(obj):
            stack.callback(obj.close)
            return obj.load()
        wind = loaded(_WindowWind(files, start, end))
        waves = loaded(_ArchivedWaves(archive / "waves", max_nearest_valid_distance_metres=6500.))
        bathymetry = loaded(_NetCDFBathymetry())
        standard = loaded(_MEDSurfaceCurrents(archive / "currents", persist_single_snapshot=False))
        smoc = loaded(_SMOCSurfaceCurrents(archive / "currents_taranto_smoc", persist_single_snapshot=False))
        for gp, checksum in protocol["routes"].items():
            sites, marks, scale = route_sites(gp, checksum)
            currents = smoc if Path(gp).stem == "Taranto" else standard
            boundary = MarineCoverageBoundary(SimpleNamespace(waves=waves, currents=currents), marks[0])
            margin = float(boundary.query((sites - marks[0]) * scale)[0].min())
            depth = min(bathymetry.sample(x, y).depth for x, y in sites)
            check(margin >= 0 and depth >= 2., f"Marine or depth guard failed on {gp}")
            checks = dict(wind=test_hours(wind.field, sites, times),
                          waves=test_hours(waves._field, sites, times, waves.max_nearest_valid_distance_metres, True),
                          currents=test_hours(currents._field, sites, times, currents.coastal_fallback_max_distance_metres))
            for t in epochs:
                for x, y in marks:
                    u, w, c = wind.sample(x, y, t), waves.sample(x, y, t), currents.sample(x, y, t)
                    check(np.isfinite([u.u, u.v, w.height, w.direction, w.peak_period, c.u, c.v]).all(),
                          f"Invalid replay sample on {gp} at {t}")
            routes[gp] = dict(gpx_sha256=checksum, targets=len(marks) - 1, sites=len(sites),
                              current_product="SMOC" if currents is smoc else "MED-PHY",
                              route_time_cap_s=int(protocol["baseline"][gp]["route_time_cap_s"]),
                              min_gebco_depth_m=depth, min_coverage_margin_m=margin, checks=checks)
    targets = sum(x["targets"] for x in routes.values())
    sites = sum(x["sites"] for x in routes.values())
    check((len(routes), targets, sites) == (17, 124, 936), "Unexpected route inventory")
    launches = {}
    for date in ("2026-11-19", "2026-11-26", "2026-12-01", "2026-12-06"):
        seconds = int((end - np.datetime64(date)) / np.timedelta64(1, "s"))
        limited = [g for g, x in routes.items() if x["route_time_cap_s"] > seconds]
        launches[date] = dict(available_hours=seconds / 3600, full_caps=len(routes) - len(limited),
                              routes_with_longer_caps=limited)
    return dict(verified_utc=datetime.now(timezone.utc).isoformat(), archive=str(archive), weather=str(weather),
                manifest_sha256=manifest_digest, verifier_sha256=digest(__file__),
                start_utc=str(start), end_utc=str(end), frozen_files_checked=len(protocol["environment_files_sha256"]),
                routes_checked=len(routes), ordered_targets=targets, max_step_m=500, sites=sites,
                hourly_wind_wave_current_triplets=len(times) * sites, replay_sample_times=list(map(str, epochs)),
                scalar_replay_triplets=(targets + len(routes)) * len(epochs), launches=launches,
                scope="GPX centreline samples and provider wet masks. Actual sailing tracks can diverge from these routes. "
                      "Launch coverage uses the full original route budgets, before the one-hour Small Route override.",
                layers=layers, routes=routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=NEW)
    parser.add_argument("--weather", type=Path, help="Defaults to the weather subdirectory of the given archive")
    parser.add_argument("--end", default="2026-12-18T23:00:00")
    parser.add_argument("--output", type=Path, help="Optional JSON audit file. No files are written by default.")
    args = parser.parse_args()
    result = verify(args.archive, args.weather or args.archive / "weather", np.datetime64(args.end.removesuffix("Z")))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("layers", "routes")}, indent=2, allow_nan=False))
