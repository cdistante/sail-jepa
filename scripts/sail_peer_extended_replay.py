"""Opt-in replay adapter for the 18 December extension. The frozen replay registry is unchanged."""
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np
from world import adajepa_wind_replay as replay

ARCHIVE=Path('data/marine/all_routes_20261119_20261218')
END='2026-12-18T23:00:00'
def archive_for_route(route):
    return json.loads((ARCHIVE/'manifest.json').read_text())['route_archive_selection'][str(route)]

def marine_replay_world(archive, *, start_time, end_time, route=None, ais=None):
    """Reuse the original interpolation and coastal handling in isolated worker processes."""
    stamp=replay.normalise_time(end_time)
    if stamp>np.datetime64(END):
        raise ValueError(f'Cannot replay beyond {END}Z')
    choices={'all-routes-20261218':('all-routes-20261206','currents'),
             'taranto-smoc-20261218':('taranto-smoc-20261206','currents_taranto_smoc')}
    legacy,current=choices[archive]
    metadata=ARCHIVE/'manifest.json'
    files=[ARCHIVE/'weather'/k for k in sorted(json.loads(metadata.read_text())['wind_files_sha256'])]
    def layout(label):
        if label!=legacy: raise ValueError(label)
        return ARCHIVE/'waves', ARCHIVE/current, files, metadata
    # The patch ends as soon as the world is built. Never call this adapter from concurrent threads.
    with patch.object(replay,'_archive_layout',layout):
        return replay.marine_replay_world(legacy,start_time=start_time,end_time=end_time,route=route,ais=ais)
