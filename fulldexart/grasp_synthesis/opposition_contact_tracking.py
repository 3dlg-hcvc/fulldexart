"""Joint geometry correspondence per annotated opposition pair (diagnostic).

Candidates are actual triangle projections, not primitive coordinates. Persistent
previous contact locations regularize assignment; no object/finger rules.
"""
import numpy as np
import trimesh


def select_pair(mesh, centers, normals, previous=None, minimum_angle_deg=150, motion_context=None,
                candidate_limit=128, max_distance=None, require_incidence=False, return_face_ids=False):
    candidates=[]
    for center, normal in zip(centers,normals):
        ids=(np.arange(len(mesh.faces)) if motion_context is not None else
             np.flatnonzero(mesh.face_normals@normal<0))
        q=trimesh.triangles.closest_point(mesh.triangles[ids],np.broadcast_to(center,(len(ids),3)))
        distance=((q-center)**2).sum(1)
        selection=distance.copy()
        if motion_context is not None:
            velocity=motion_velocity(q,motion_context)
            alignment=np.abs((mesh.face_normals[ids]*velocity).sum(-1))
            # A 20 mm correspondence tradeoff, in metres squared. The
            # current hand normal must not exclude the desired object side.
            selection += .02**2 * np.maximum(.8-alignment,0)**2
        if max_distance is not None:
            bound=float(np.broadcast_to(max_distance,(2,))[len(candidates)])
            selection=np.where(distance<=bound**2,selection,np.inf)
        if require_incidence:
            selection=np.where(mesh.face_normals[ids]@normal<=-.25,selection,np.inf)
        order=np.argsort(selection)[:candidate_limit]
        order=order[np.isfinite(selection[order])]
        candidates.append((q[order],mesh.face_normals[ids[order]],distance[order],ids[order]))
    a,na,da,ia=candidates[0];b,nb,db,ib=candidates[1]
    delta=b[None]-a[:,None];length=np.linalg.norm(delta,axis=-1)
    direction=delta/np.maximum(length[:,:,None],1e-9)
    # Opposite sides: each outward normal points away from the other contact.
    valid=(na@nb.T<=np.cos(np.deg2rad(minimum_angle_deg)))&(length>1e-5)
    valid&=(na[:,None,:]*direction).sum(-1)<0
    valid&=(nb[None,:,:]*direction).sum(-1)>0
    score=da[:,None]+db[None,:]
    if motion_context is not None:
        va=motion_velocity(a,motion_context);vb=motion_velocity(b,motion_context)
        ca=(na*va).sum(-1)[:,None];cb=(nb*vb).sum(-1)[None,:]
        drive=np.maximum(np.minimum(ca,-cb),np.minimum(-ca,cb))
        velocity=motion_velocity((a[:,None]+b[None,:]).reshape(-1,3)/2,motion_context).reshape(delta.shape)
        across=np.abs((direction*velocity).sum(-1))
        score += .02**2*(np.maximum(.8-drive,0)**2+np.maximum(.8-across,0)**2)
    if previous is not None:
        score=score+.25*(((a-previous[0])**2).sum(1)[:,None]+((b-previous[1])**2).sum(1)[None,:])
    score=np.where(valid,score,np.inf)
    if not np.isfinite(score).any():
        if candidate_limit < min(len(mesh.faces), 2048):
            return select_pair(mesh,centers,normals,previous,minimum_angle_deg,motion_context,
                               candidate_limit=min(candidate_limit*2,len(mesh.faces),2048),
                               max_distance=max_distance,require_incidence=require_incidence,return_face_ids=return_face_ids)
        raise RuntimeError('No jointly opposed actual-geometry contacts in candidate neighborhood')
    i,j=np.unravel_index(np.argmin(score),score.shape)
    result=(np.array([a[i],b[j]]),np.array([na[i],nb[j]]))
    return (*result,np.array([ia[i],ib[j]])) if return_face_ids else result


def motion_velocity(points, context):
    """Unit local articulation velocity in the same frame as the contacts."""
    axis=np.asarray(context['axis'],float);axis=axis/max(np.linalg.norm(axis),1e-12)
    if context['joint_type'] in ('revolute','continuous'):
        v=np.cross(axis,np.asarray(points)-np.asarray(context['origin']))
    elif context['joint_type']=='prismatic':v=np.broadcast_to(axis,np.asarray(points).shape).copy()
    else:raise ValueError('Unsupported articulated joint')
    v=v*np.sign(context['delta'])
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
