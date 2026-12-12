"""Preserve access to the unchanged archived marine products during guidance.

Coverage is metadata, not invented forcing: native interpolation and the
existing nearest-wet radii remain unchanged. The guard activates only near a
coverage boundary, otherwise delegating to the prior guide without changes.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from ._geo import METRES_PER_DEGREE_LATITUDE as M
from .coastal_sailing_guidance import CoastalSailingGuidance


class NativeCoverageBoundary:
    def __init__(self,field,radius,origin):
        self.origin=np.asarray(origin);self.scale=M*np.cos(np.radians(origin[0]));self.radius=float(radius)
        mask=np.isfinite(field.interpolator.values).all(axis=-1)
        if field.has_depth:
            if mask.shape[1]!=1:raise ValueError('Coverage guard requires surface-only marine fields')
            mask=mask[:,0]
        if not np.all(mask==mask[0]):raise ValueError('Coverage guard requires a time-invariant native wet mask')
        self.mask=mask[0];self.lat,self.lon=field.interpolator.grid[-2:]
        rows,cols=np.nonzero(self.mask)
        if not len(rows):raise ValueError('No complete native marine cell')
        self.centres=np.column_stack([(self.lat[rows]-origin[0])*M,(self.lon[cols]-origin[1])*self.scale])
        self.tree=cKDTree(self.centres)

    def query(self,positions):
        p=np.atleast_2d(positions);lat=self.origin[0]+p[:,0]/M;lon=self.origin[1]+p[:,1]/self.scale
        i=np.clip(np.searchsorted(self.lat,lat)-1,0,len(self.lat)-2);j=np.clip(np.searchsorted(self.lon,lon)-1,0,len(self.lon)-2)
        inside=(lat>=self.lat[0])&(lat<=self.lat[-1])&(lon>=self.lon[0])&(lon<=self.lon[-1])
        # Fully wet interpolation is valid even when a coarse grid's cell
        # centre is farther away than the coastal nearest-wet fallback radius.
        direct=inside&self.mask[i,j]&self.mask[i+1,j]&self.mask[i,j+1]&self.mask[i+1,j+1]
        _,ids=self.tree.query(p,k=min(8,len(self.centres)))
        if ids.ndim==1:ids=ids[:,None]
        delta=self.centres[ids]-p[:,None,:]
        corrected=delta.copy();corrected[:,:,1]*=(np.cos(np.radians(lat))/np.cos(np.radians(self.origin[0])))[:,None]
        distances=np.linalg.norm(corrected,axis=-1);choice=np.argmin(distances,axis=1)
        selected=delta[np.arange(len(p)),choice];normal=selected/np.maximum(np.linalg.norm(selected,axis=1)[:,None],1.e-12)
        margin=self.radius-distances[np.arange(len(p)),choice]
        margin=np.where(direct,np.inf,margin)
        # The real field raises before nearest-wet fallback outside its axes.
        edge=np.column_stack([(lat-self.lat[0])*M,(self.lat[-1]-lat)*M,(lon-self.lon[0])*self.scale,(self.lon[-1]-lon)*self.scale])
        edge_index=np.argmin(edge,axis=1);edge_margin=edge[np.arange(len(p)),edge_index]
        edge_normal=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])[edge_index]
        use_edge=edge_margin<margin
        return np.minimum(margin,edge_margin),np.where(use_edge[:,None],edge_normal,normal)


class MarineCoverageBoundary:
    def __init__(self,world,origin):
        self.boundaries=[NativeCoverageBoundary(world.waves._field,world.waves.max_nearest_valid_distance_metres,origin),
                         NativeCoverageBoundary(world.currents._field,world.currents.coastal_fallback_max_distance_metres,origin)]

    def query(self,positions):
        values=[b.query(positions) for b in self.boundaries];margins=np.stack([x[0] for x in values]);normals=np.stack([x[1] for x in values]);choice=np.argmin(margins,axis=0);ids=np.arange(margins.shape[1])
        return margins[choice,ids],normals[choice,ids]

    def coast(self,position):
        d,n=self.query(position);return float(d[0]),n[0]

    def safe_ray(self,position,velocity):
        positions=np.asarray(position)+np.linspace(0.,600.,13)[:,None]*velocity
        margins,_=self.query(positions)
        if margins.min()<0:return False
        if margins[0]<75.:return bool(margins[1:].min()>=margins[0]-1. and margins[-1]>margins[0])
        return bool(margins.min()>=75.)


@dataclass
class CoverageSailingGuidance(CoastalSailingGuidance):
    coverage_active: bool=False

    def reference(self,state,start,target,wind_from,elapsed,leg,*,controller,forcing,
                  safe_course=None,recovery_course=None,coast=None,coverage=None):
        kwargs=dict(controller=controller,forcing=forcing,safe_course=safe_course,recovery_course=recovery_course,coast=coast)
        if coverage is None:return super().reference(state,start,target,wind_from,elapsed,leg,**kwargs)
        margin,normal=coverage.coast(state[:2]);target_margin,_=coverage.coast(target)
        threshold=max(25.,min(500.,target_margin-80.));exit_margin=min(threshold+200.,target_margin+100.)
        if margin<threshold:self.coverage_active=True
        elif margin>exit_margin:self.coverage_active=False
        if not self.coverage_active:return super().reference(state,start,target,wind_from,elapsed,leg,**kwargs)
        temporary=state[:2]+1000.*normal
        def guarded(callback):
            return lambda p,v:(callback is None or callback(p,v)) and coverage.safe_ray(p,v)
        kwargs.update(safe_course=guarded(safe_course),recovery_course=guarded(recovery_course))
        anchor,direction,info=super().reference(state,state[:2],temporary,wind_from,elapsed,leg,**kwargs)
        info.setdefault('temporary_target_ne_m',temporary.tolist())
        info.update(coverage_recovery=True,coverage_margin_m=margin,coverage_activation_m=threshold,coverage_exit_m=exit_margin)
        return anchor,direction,info
