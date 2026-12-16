"""The closed-state plan carried back to the episode's start. The twin round placed and optimized grasps on the closed twin
(<episode>_cp, the moving parts at their end state); its results are written into the round of the original episode, every hand
and every point moved rigidly with the part by the twin's T_world_end_to_start, so the placement scoring judges the carried
grasps where the episode starts:

  - optimized grasps: <twin>/stage3/grasp_joint_optimization_round_<twin tag>_<v>/<fit>/ -> <episode>/stage3/
    grasp_joint_optimization_round_<tag>_<v>/<fit>/ (joint_grasp_trace.npz: the hand vertices of every state carried, the MANO
    global orientation rotated and the translation solved exactly; the json and the other files copied);
  - <runs>/<tag>/seats_*, trace_* (+ the grasp chord field .chords.npz) under the original episode's name: points (chord ends,
    surface vertices, descent targets) carried, vectors (normals, forces, slide directions, gradients) rotated, placements' (R, t)
    composed with the carry, MANO hands carried.
The evaluations are not copied: the placement scoring and the hand-first measures then judge the carried grasps on the original
episode.
"""
import json
import shutil
from pathlib import Path

import numpy as np

POINTS = {'p', 'q', 'pos', 'centre', 'center', 'contact', 'com', 'o'}      # ('anchor', 'nb' are surface indices in traces)
VECTORS = {'d', 'grad', 'dir', 'F_net', 'f_p', 'f_q', 'n', 'normal', 'axis_dir'}


def rotvec_to_mat(v):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.asarray(v, float)).as_matrix()


def mat_to_rotvec(M):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(M).as_rotvec()


class Carry:
    """The rigid carry x -> R x + t (Tw: 4x4) of points, vectors, MANO hands (J0: the hand's root joint at zero pose) and the
    records holding them."""

    def __init__(self, Tw, J0):
        self.R, self.t, self.J0 = Tw[:3, :3], Tw[:3, 3], np.asarray(J0, float)

    def pt(self, x):
        return (np.asarray(x, float) @ self.R.T + self.t)

    def vec(self, x):
        return np.asarray(x, float) @ self.R.T

    def hand(self, go, tr):
        """MANO global orientation (rotation vector) and translation carried: the root turns about J0 (checked at load)."""
        go, tr = np.asarray(go, float), np.asarray(tr, float)
        go2 = mat_to_rotvec(self.R @ rotvec_to_mat(go.reshape(-1, 3)).reshape(-1, 3, 3)) if go.ndim > 1 else mat_to_rotvec(self.R @ rotvec_to_mat(go))
        tr2 = (self.J0 + tr) @ self.R.T + self.t - self.J0
        return go2, tr2

    def json(self, x, key=None):
        if isinstance(x, dict):
            out = dict(x)
            if 'R' in x and 't' in x and isinstance(x['R'], list) and isinstance(x['t'], list) and len(x['t']) == 3:
                Rm = np.asarray(x['R'], float)
                Rm = rotvec_to_mat(Rm) if Rm.size == 3 else Rm.reshape(3, 3)
                Rn = self.R @ Rm
                out['R'] = (mat_to_rotvec(Rn) if np.asarray(x['R']).size == 3 else Rn.reshape(-1)).round(7).tolist()
                out['t'] = self.pt(x['t']).round(7).tolist()
                if isinstance(x.get('d'), list) and len(x['d']) == 3:
                    out['d'] = self.vec(x['d']).round(7).tolist()
                for k, v in x.items():
                    if k not in ('R', 't', 'd'):
                        out[k] = self.json(v, k)
                return out
            if 'global_orient' in x and 'transl' in x and 'betas' not in x:
                go, tr = self.hand(x['global_orient'], x['transl'])
                out['global_orient'], out['transl'] = np.round(go, 7).tolist(), np.round(tr, 7).tolist()
                for k, v in x.items():
                    if k not in ('global_orient', 'transl'):
                        out[k] = self.json(v, k)
                return out
            return {k: self.json(v, k) for k, v in x.items()}
        if isinstance(x, list):
            flt = lambda a: isinstance(a, float)  # noqa: E731  (coordinates are floats; indices are ints)
            if key in POINTS and len(x) == 3 and all(map(flt, x)):
                return self.pt(x).round(7).tolist()
            if key in VECTORS and len(x) == 3 and all(map(flt, x)):
                return self.vec(x).round(7).tolist()
            if key in POINTS and x and isinstance(x[0], list) and len(x[0]) == 3 and all(map(flt, x[0])):
                return self.pt(x).round(7).tolist()
            return [self.json(v, key) for v in x]
        return x


def root_joint(hand_params, device='cpu'):
    """J0 of the episode's hand (betas, scale, native SMPL-X context) -> (J0, the parameters as tensors, the hand model module,
    the tensor constructor)."""
    import torch
    from fulldexart.grasp_synthesis.grasp_taxonomy import contact as K
    p = dict(hand_params)
    T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float32)  # noqa: E731
    base = {k: (T(v) if k in ('betas', 'global_orient', 'transl', 'hand_pose') else v) for k, v in p.items()}
    zero = dict(base, global_orient=T(np.zeros(3)), transl=T(np.zeros(3)))
    with torch.no_grad():
        _v, j = K.mano_forward(zero, device)
    return np.asarray(j.detach().cpu().numpy(), float).reshape(-1, 3)[0], base, K, T


def carry_episode(twin_tag, tag, tw, *, runs, episodes):
    """One twin's results in round <twin tag> carried to its original episode in round <tag> (optimized grasps, placements /
    trace json and the grasp chord field); -> the record (or why nothing was carried)."""
    runs, episodes = Path(runs), Path(episodes)
    src_run, dst_run = runs / twin_tag, runs / tag
    dst_run.mkdir(parents=True, exist_ok=True)
    cp = json.loads((episodes / tw / 'stage3' / 'closed_plan.json').read_text(encoding='utf-8'))
    ep = cp['original']
    Tw = np.asarray(cp['T_world_end_to_start'], float)
    tr_f = src_run / f'trace_placement_{tw}.json'
    trace = json.loads(tr_f.read_text(encoding='utf-8')) if tr_f.exists() else {}
    hp = next((h for rec in trace.values() for h in (rec.get('hands') or {}).values()), None)
    if hp is None:                                     # no traced hands: the hand of any of the twin's optimized grasps
        fz = next(iter(sorted((episodes / tw / 'stage3').glob(f'grasp_joint_optimization_round_{twin_tag}_*/*/joint_grasp_trace.npz'))), None)
        if fz is None:
            return 'no trace hands and no fits'
        z0 = np.load(fz, allow_pickle=True)
        hp = dict(betas=np.asarray(z0['hand_betas'], float), global_orient=np.asarray(z0['hand_global_orient'][-1], float),
                  transl=np.asarray(z0['hand_transl'][-1], float), hand_pose=np.asarray(z0['hand_pose'][-1], float),
                  is_rhand=bool(z0['hand_is_rhand']), scale=float(z0['hand_scale']))
        if 'native_smplx_hand_json' in z0.files and str(z0['native_smplx_hand_json']) not in ('', 'null'):
            hp['native_smplx_hand'] = json.loads(str(z0['native_smplx_hand_json']))
    J0, base, K, T = root_joint(hp)
    C = Carry(Tw, J0)
    # the convention check: the MANO hand carried by (orientation, translation) == its vertices carried
    import torch
    with torch.no_grad():
        V0 = K.mano_forward(base, 'cpu')[0].detach().cpu().numpy().reshape(-1, 3)
        go2, tr2 = C.hand(np.asarray(hp['global_orient'], float), np.asarray(hp['transl'], float))
        V1 = K.mano_forward(dict(base, global_orient=T(go2), transl=T(tr2)), 'cpu')[0].detach().cpu().numpy().reshape(-1, 3)
    err = float(np.abs(V1 - C.pt(V0)).max())
    assert err < 2e-4, f'{ep}: the MANO carry is off by {err * 1000:.2f} mm'
    rename = lambda d: {k.replace(f'{tw}::', f'{ep}::'): v for k, v in d.items()}  # noqa: E731
    for kind in ('seats', 'trace'):
        for f in src_run.glob(f'{kind}_*_{tw}.json'):
            d = json.loads(f.read_text(encoding='utf-8'))
            (dst_run / f.name.replace(tw, ep)).write_text(json.dumps(rename(C.json(d))), encoding='utf-8')
    for f in src_run.glob(f'trace_*_{tw}.{tw}.chords.npz'):
        z = dict(np.load(f, allow_pickle=True))
        for k in ('Vf', 'P', 'Q'):
            if k in z:
                z[k] = C.pt(z[k])
        for k in ('Nf',):
            if k in z:
                z[k] = C.vec(z[k])
        np.savez(dst_run / f.name.replace(tw, ep), **z)
    nfit = 0
    for fs in sorted((episodes / tw / 'stage3').glob(f'grasp_joint_optimization_round_{twin_tag}_*')):
        v = fs.name.split(f'grasp_joint_optimization_round_{twin_tag}_', 1)[1]
        fd = episodes / ep / 'stage3' / f'grasp_joint_optimization_round_{tag}_{v}'
        fd.mkdir(exist_ok=True)
        for c in sorted(fs.iterdir()):
            if c.is_file():
                shutil.copyfile(c, fd / c.name); continue
            (fd / c.name).mkdir(exist_ok=True)
            for g in c.iterdir():
                if g.name.startswith('non_target_sdf'):
                    continue
                if g.name == 'joint_grasp_trace.npz':
                    z = dict(np.load(g, allow_pickle=True))
                    z['hand_vertices'] = C.pt(z['hand_vertices'].reshape(-1, 3)).reshape(z['hand_vertices'].shape).astype(np.float32)
                    go2, tr2 = C.hand(z['hand_global_orient'], z['hand_transl'])
                    z['hand_global_orient'], z['hand_transl'] = go2.astype(np.float32), tr2.astype(np.float32)
                    np.savez(fd / c.name / g.name, **z)
                elif g.is_file():
                    shutil.copyfile(g, fd / c.name / g.name)
            nfit += 1
    return dict(twin=tw, fits=nfit, mano_check_mm=round(err * 1000, 4))
