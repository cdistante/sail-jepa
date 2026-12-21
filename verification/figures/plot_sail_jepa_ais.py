"""Draw a matched traffic replay from its normalized figure_input.json export."""

import argparse
import json
from math import atan2, degrees, hypot, isclose
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MarkerPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D
import numpy as np


ARM_IDS = ('calibrated_nmpc', 'sail_jepa')
ARM_STYLE = (('#294b82', '--', 'o'), ('#087c66', '-', 's'))
CONTACT = '#a65418'
CONTACT_SECOND = '#6e4c87'
NO_AIS = '#70628b'
WAYPOINT = '#465966'
INK = '#173044'
MUTED = '#506473'
CURRENT = '#396a80'
WIND = '#625088'
GRID = '#dfe8ee'
WATER = LinearSegmentedColormap.from_list('depth', ('#eef6fa', '#c1ddea', '#8eb8d1', '#5990b5'))
HULL = MarkerPath([(0, 1), (-.58, -.65), (0, -.38), (.58, -.65), (0, 1)],
                  [MarkerPath.MOVETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.CLOSEPOLY])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def field(sample, name):
    value = sample.get(name)
    return float(value) if value is not None else float('nan')


def position(sample):
    return float(sample['east_m']), float(sample['north_m'])


def sample_lookup(samples, label):
    times = [float(row['time_s']) for row in samples]
    require(len(times) > 0 and np.isfinite(times).all()
            and all(a < b for a, b in zip(times, times[1:])), f'{label} has invalid sample timestamps')
    require(np.isfinite([position(row) for row in samples]).all(), f'{label} has invalid positions')
    return {round(time, 6): row for time, row in zip(times, samples)}


def read_data(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    require(data['schema_version'] == 1, 'Expected figure_input.json schema version 1')
    require(data['source_kind'] in ('synthetic', 'recorded'), 'Expected a declared AIS source kind')
    arms = data['arms']
    require(tuple(arm['id'] for arm in arms) == ARM_IDS, 'Expected calibrated NMPC and SAIL-JEPA, in that order')
    lookups = [sample_lookup(arm['samples'], arm['label']) for arm in arms]
    for arm, lookup in zip(arms, lookups):
        require(min(lookup) == 0 and isclose(max(lookup), arm['metrics']['elapsed_s'], abs_tol=1e-5),
                f'{arm["label"]} track must run from launch to its recorded termination')
        require(0 <= arm['reached_waypoints'] <= arm['target_waypoints'], f'Invalid waypoint count for {arm["label"]}')
    contacts = {str(craft['id']): sample_lookup(craft['samples'], craft['label']) for craft in data['contacts']}
    require(len(contacts) == len(data['contacts']), 'Contact IDs must be unique')
    grid = data['bathymetry']
    east, north, depth = (np.asarray(grid[name], dtype=float) for name in ('east_m', 'north_m', 'depth_m'))
    require(east.ndim == north.ndim == 1 and len(east) > 1 and len(north) > 1 and
            np.isfinite(east).all() and np.isfinite(north).all() and np.all(np.diff(east) > 0)
            and np.all(np.diff(north) > 0) and depth.shape == (len(north), len(east)), 'Invalid GEBCO chart grid')
    origin = data['origin']
    require(-90 <= origin['latitude_deg'] <= 90 and -180 <= origin['longitude_deg'] <= 180,
            'Invalid geographic origin for the chart')
    return data, lookups, contacts, (east, north, depth)


def read_no_ais_control(path, data, lookups):
    reference, reference_lookups, contacts, _ = read_data(path)
    require(not contacts and reference.get('reference_kind') == 'no_contacts',
            'The optional control must be a no-AIS replay')
    for key in ('route_label', 'start_utc', 'origin', 'waypoints', 'protocol_sha256'):
        require(reference[key] == data[key], f'The no-AIS control does not match {key}')
    control = reference_lookups[0]
    forcing = [f'{variable}_{direction}_mps' for variable in ('wind', 'current') for direction in ('east', 'north')]
    require(all(isclose(field(control[0.], key), field(lookups[0][0.], key), abs_tol=1e-6) for key in forcing),
            'The no-AIS control does not match the logged launch forcing')
    return reference['arms'][0], control


def common_snapshots(lookups, contacts):
    """Select three shared frames near the logged crossing without time extrapolation."""
    shared = set(lookups[0]) & set(lookups[1])
    common = sorted(time for time in shared if any(time in track for track in contacts.values()))
    better = [(min(field(lookups[0][time], 'nearest_center_m'), field(lookups[1][time], 'nearest_center_m')), time)
              for time in common if all(np.isfinite(field(track[time], 'nearest_center_m')) for track in lookups)]
    if not better:
        return []
    _, closest = min(better)
    cadence = float(np.median(np.diff(common))) if len(common) > 1 else 5.
    step = max(4 * cadence, min(30., .11 * (common[-1] - common[0])))
    return sorted({min(common, key=lambda time: (abs(time - requested), time))
                   for requested in (closest - step, closest, closest + step)})


def marker(ax, row, color, size):
    heading = field(row, 'heading_deg')
    assert np.isfinite(heading)
    symbol = MarkerStyle(HULL.transformed(Affine2D().rotate_deg(-heading)))
    ax.scatter(*position(row), marker=symbol, s=size, linewidth=.55, color=color,
               edgecolor='white', zorder=7)


def render(data, boats, contacts, grid, output, control):
    require(data['source_kind']=='synthetic' and len(contacts)==1,
            'Use the single-ferry fixture included in Supplement S3.')
    ferry = next(iter(contacts.values()))
    times = common_snapshots(boats, contacts)
    require(times==[125.,155.,185.], 'Use the sealed Small Route crossing.')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3, 'pdf.fonttype':42,
        'text.color':INK,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
        'axes.edgecolor':'#869ca7','axes.linewidth':.55,'axes.labelpad':1.9,
        'xtick.major.size':2.0,'ytick.major.size':2.0,'xtick.major.pad':2.2,'ytick.major.pad':2.2})
    fig = plt.figure(figsize=(5.23,5.46))
    chart = fig.add_axes((.103,.509,.363,.369))
    zoom = fig.add_axes((.573,.509,.406,.369))
    for ax in [chart,zoom]:
        ax.set_aspect('equal')
        ax.set_xlabel('East (m)')
        ax.set_axisbelow(True)
        ax.grid(lw=.35, color='#b6cad2', zorder=0)
    chart.set_ylabel('North (m)')
    chart.set_xlim(-145,468)
    chart.set_ylim(-155,609)
    chart.set_xticks([0,200,400])
    chart.set_yticks([0,200,400,600])
    zoom.set_xlim(-6,47)
    zoom.set_ylim(-6,55)
    zoom.set_xticks([0,10,20,30,40])
    zoom.set_yticks([0,10,20,30,40,50])
    zoom.set_facecolor('#f6f9fa')
    east,north,depth = grid
    cells = (east[None,:] > -330) & (east[None,:] < 650) & (north[:,None] > -387) & (north[:,None]<841)
    lo,hi = np.nanmin(depth[cells]),np.nanmax(depth[cells])
    sea = chart.pcolormesh(east,north,depth,cmap=LinearSegmentedColormap.from_list(
        'water',['#f1f8fb','#aed5e8']),norm=Normalize(lo,hi),shading='nearest',zorder=-1)
    chart.plot(*zip(*(position(x) for x in data['waypoints'])),ls=':',lw=.85,color=WAYPOINT,zorder=2)
    for k,row in enumerate(data['waypoints']):
        chart.scatter(*position(row),s=16, facecolor='white', edgecolor=INK, marker='D',lw=.8,zorder=6)
        dx,dy=[(-4,7),(8,-5),(-8,1)][k]
        chart.annotate(row['name'],position(row),xytext=(dx,dy),textcoords='offset points',
                       ha='left' if dx>0 else 'right',va='center',color=INK,zorder=8,
                       bbox=dict(fc='white',ec='none',pad=.65,alpha=.90))
    chart.plot(*zip(*(position(r) for r in ferry.values())),color=CONTACT,lw=1.2,ls='-.',zorder=3)
    for k,t in enumerate(times):
        marker(chart,ferry[t],CONTACT,57)
        dx,dy=[(9,0),(10,0),(12,0)][k]
        chart.annotate(f'{t:g} s',position(ferry[t]),xytext=(dx,dy),textcoords='offset points',
                       color='#8a4113',va='center',zorder=8,bbox=dict(fc='white',ec='none',pad=.65,alpha=.87))
    chart.add_patch(Rectangle((-6,-6),53,61,fc='none',ec=MUTED,lw=.65,ls='--',zorder=5))
    for ax,limit in [(chart,2155),(zoom,215)]:
        ax.plot(*zip(*(position(r) for t,r in control[1].items() if t<=limit)),
                color=NO_AIS,lw=1.3,ls=(0,(1.2,1.8)),zorder=3.1)
        for k,boat in enumerate(boats):
            col,style,_ = ARM_STYLE[k]
            ax.plot(*zip(*(position(r) for t,r in boat.items() if t<=limit)),
                    color=col,ls=style,lw=[.98,2.1][k],zorder=[4.5,4][k])
            if ax==zoom:
                for t in times:
                    marker(ax,boat[t],col,[93,43][k])
        if ax==zoom:
            for t,(dx,dy) in zip(times,[(10,-3),(10,2),(11,4)]):
                ax.annotate(f'{t:g} s',position(boats[1][t]),xytext=(dx,dy),textcoords='offset points',
                            color=INK,zorder=8,bbox=dict(fc='white',ec='none',pad=.65,alpha=.92))
            ax.annotate('Start',(0,0),xytext=(13,-7),textcoords='offset points',color=MUTED)
    fig.text(.103,.900,'(a)  Full route',size=9.4,weight='bold')
    fig.text(.573,.900,'(b)  First 215 s',size=9.4,weight='bold')
    handles=[Line2D([],[],color=c,ls=l,lw=1.55,label=n) for c,l,n in
       [(ARM_STYLE[0][0],'--','NMPC'),(ARM_STYLE[1][0],'-','SAIL-JEPA'),
        (CONTACT,'-.','Ferry'),(NO_AIS,(0,(1.2,1.8)),'NMPC, no AIS'),(WAYPOINT,':','Plan')]]
    fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.505,.999),
         frameon=False,handlelength=1.75,handletextpad=.41,columnspacing=.92,fontsize=8.3)
    cax = fig.add_axes((.104,.391,.180,.016))
    cb=fig.colorbar(sea,cax=cax,orientation='horizontal')
    cb.set_ticks([lo,hi]); cb.outline.set_linewidth(.45)
    fig.text(.104,.418,'Depth (m)',fontsize=8.3,weight='bold')
    for key,label,x,col,offset in [('wind','Launch wind from',.377,WIND,180),('current','Launch current to',.698,CURRENT,0)]:
        v=[field(boats[0][0.], f'{key}_{c}_mps') for c in ('east','north')]
        val = f'{hypot(*v):.2f} m/s, {(degrees(atan2(*v))+offset)%360:.0f}°T'
        fig.text(x,.418,label,color=col,weight='bold')
        fig.text(x,.382,val,color=col)
    fig.text(.103,.320,'(c)  Ferry separation and guard vetoes',weight='bold',size=9.4)
    distances = fig.add_axes((.118,.164,.858,.139))
    events = fig.add_axes((.118,.085,.858,.061),sharex=distances)
    distances.set_xlim(0,350)
    distances.set_ylim(0,730)
    distances.set_yticks([0,300,600])
    distances.set_ylabel('Range (m)')
    distances.tick_params(axis='x',labelbottom=False)
    for ax in [distances,events]:
        for side in ('top','right'): ax.spines[side].set_visible(False)
        ax.grid(axis='both' if ax is distances else 'x',color=GRID,lw=.5)
    for k,boat in enumerate(boats):
        col,style,_=ARM_STYLE[k]
        tt=[t for t in boat if t<=350]
        distances.plot(tt,[field(boat[t],'nearest_center_m') for t in tt],color=col,
                       ls=style,lw=[.95,2.15][k],zorder=[4.5,4][k])
        veto=[t for t in tt if boat[t]['guard_intervention']]
        events.scatter(veto,[1-k]*len(veto),marker='|',s=41,lw=.95,color=col)
    for k,arm in enumerate(data['arms']):
        metrics=arm['metrics']
        s=f"Min. {metrics['min_separation_m']:.2f} m"
        distances.text(.495,.82-.23*k,s,color=ARM_STYLE[k][0],ha='center',weight='bold',
                       transform=distances.transAxes)
    events.set_yticks([0,1]); events.set_yticklabels(['SAIL','NMPC'])
    events.set_ylim(-.45,1.45)
    events.set_xlabel('Elapsed time (s)')
    events.spines['left'].set_visible(False)
    events.tick_params(axis='y',length=0)
    fig.savefig(output,metadata={'Title':'Small Route, shared AIS guard and synthetic ferry',
                                 'CreationDate':None,'ModDate':None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('figure-inputs/small_ferry.json'))
    parser.add_argument('--no-ais-control',type=Path,default=Path('figure-inputs/small_no_ais.json'))
    parser.add_argument('--output',type=Path,default=Path('ais-replay.pdf'))
    args = parser.parse_args()
    data,boats,contacts,grid = read_data(args.input)
    control = read_no_ais_control(args.no_ais_control,data,boats)
    render(data,boats,contacts,grid,args.output,control)


if __name__=='__main__':
    main()
