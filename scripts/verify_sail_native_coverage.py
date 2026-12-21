"""Audit the immutable dated marine archives against frozen GPX geometry before replay.
Run python -m scripts.verify_sail_native_coverage from the repository root.
"""
import hashlib, json
from pathlib import Path
import numpy as np
from world.scenario import Route
from world.adajepa_wind_replay import marine_replay_world
from world.coverage_guidance import MarineCoverageBoundary
from world._geo import METRES_PER_DEGREE_LATITUDE as M
FS=Path('runs/sail-jepa-final-20261210/missions')
ROOT=Path('runs/sail-peer-all17-20261215/coverage')
ROOT.mkdir(exist_ok=True,parents=True)
manifest=json.loads((FS/'nominal/protocol.json').read_text())
digest=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
dates=['2026-11-19','2026-11-26','2026-12-01','2026-12-06']
start=np.datetime64('2026-11-19T00:00:00')
end=np.datetime64('2026-12-06T23:00:00')
epochs=[np.datetime64(d+'T00:00:00') for d in dates]+[end]
output=dict(archive_start_utc=str(start),archive_end_utc=str(end),
            sample_utc=list(map(str,epochs)),step_along_route_m=500,source_digests_checked=len(manifest['environment_files_sha256']),
            routes={},layers={},criteria="Native interpolation plus existing nearest wet sea fallback. No new spatial filling or time extension.")
assert len(manifest['routes'])==17
for cond in ['nominal','weather_minus','hydrodynamics']:
    src=FS/cond
    alt=json.loads((src/'protocol.json').read_text())
    for key in ['routes','environment_files_sha256']:
        assert manifest[key]==alt[key]
    for gp,h in alt['routes'].items():
        assert digest(src/'route_snapshot'/gp)==h
        assert alt['baseline'][gp]['route_time_cap_s']==manifest['baseline'][gp]['route_time_cap_s']
for p,h in manifest['environment_files_sha256'].items():assert digest(p)==h
for archive in ['all-routes-20261206','taranto-smoc-20261206']:
    w=marine_replay_world(archive,start_time=start,end_time=end)
    try:
        for name,field in [('wind',w.weather.field),('wave',w.waves._field),(archive+'_current',w.currents._field)]:
            times,lat,lon=field.interpolator.grid[0],*field.interpolator.grid[-2:]
            mask=np.isfinite(field.interpolator.values).all(axis=-1)
            assert np.all(mask==mask[0])
            assert len(times)==(145 if name=='wind' else 432)
            assert (np.diff(times)==(10800 if name=='wind' else 3600)).all()
            assert field.epoch==start
            output['layers'][name]=dict(fields=len(times),first_utc=str(field.epoch.astype('datetime64[s]')),
                last_utc=str(field.epoch.astype('datetime64[s]')+np.timedelta64(int(times[-1]),'s')),
                lat_bounds=[float(min(lat)),float(max(lat))],lon_bounds=[float(min(lon)),float(max(lon))],constant_mask=True)
        for gp,h in manifest['routes'].items():
            if ('Taranto' in gp)!=('taranto' in archive):continue
            r=Route.load_gpx(FS/'nominal'/'route_snapshot'/gp)
            coords=np.array([(p.latitude,p.longitude) for p in r.waypoints])
            origin=coords[0]
            scale=np.array([M,M*np.cos(np.deg2rad(origin[0]))])
            chart=MarineCoverageBoundary(w,origin)
            lengths=np.linalg.norm(np.diff(coords,axis=0)*scale,axis=1)
            sites=np.concatenate([np.linspace(x,y,int(np.ceil(dx/500)),endpoint=False) for x,y,dx in zip(coords,coords[1:],lengths)]+[coords[-1:]])
            min_margin=chart.query((sites-origin)*scale)[0].min()
            assert min_margin>=0,(gp,min_margin)
            depths=[w.bathymetry.sample(float(a),float(b)).depth for a,b in sites]
            assert min(depths)>=2
            for t in epochs:
                for a,b in coords:
                    wind=w.weather.sample(a,b,t)
                    wave=w.waves.sample(a,b,t)
                    current=w.currents.sample(a,b,t)
                    assert np.isfinite([wind.u,wind.v,wave.height,wave.direction,wave.peak_period,current.u,current.v]).all()
            cap=int(manifest['baseline'][gp]['route_time_cap_s'])
            output['routes'][gp]=dict(archive=archive,gpx_sha256=h,targets=len(coords)-1,sampled_locations=len(sites),
                min_marine_coverage_margin_m=float(min_margin),min_sampled_gebco_depth_m=float(min(depths)),
                original_route_cap_s=cap,nominal_reference_seconds=manifest['baseline'][gp]['elapsed_s'],
                latest_full_cap_departure_utc=str(end-np.timedelta64(cap,'s')),
                available_seconds_under_original_cap={d:min(cap,int((end-t)/np.timedelta64(1,'s'))) for d,t in zip(dates,epochs)})
    finally:w.close()
assert len(output['routes'])==17
output['ordered_targets']=sum(a['targets'] for a in output['routes'].values())
output['route_sites']=sum(a['sampled_locations'] for a in output['routes'].values())
output['point_triplet_checks']=(output['ordered_targets']+len(output['routes']))*len(epochs)
output['available_s_by_start_utc']={d:int((end-t)/np.timedelta64(1,'s')) for d,t in zip(dates,epochs)}
output['caps_exceeding_available']={d:sum(row['original_route_cap_s']>ts for row in output['routes'].values()) for d,ts in output['available_s_by_start_utc'].items()}
(ROOT/'native_coverage.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in output.items() if k!='routes'},indent=2))
