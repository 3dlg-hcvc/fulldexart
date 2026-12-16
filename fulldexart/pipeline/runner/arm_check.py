"""Does a body motion's manipulation make the active arm implausible?

Two ranges, each measured per frame of the run's generated body:
  shoulder twist  degrees past the shoulder's twist range (anatomical_ranges): the swing-twist decomposition of the shoulder joint
                  about the body's rest upper-arm axis, side-signed;
  wrist           degrees outside the wrist's range of motion in real data (wrist_comfort.rom_excess on the motion prior's wrist
                  axes: the three axes' degrees outside the 0.1 / 99.9 % band, summed).
The worsening of a range is the most it gets outside over the manipulation minus how far outside it already is at the grasp frame:
an arm that is outside at the grasp and stays there does not count, only a manipulation that makes it worse. The check fires when
either range worsens by more than tau.
"""
import json
from pathlib import Path

import numpy as np

TAU_DEG = 20.0


def measure(npz_path):
    """-> (side, segment boundaries, {range: per-frame excess (deg)}, per-frame shoulder twist (deg)) of a body motion run."""
    import torch

    from fulldexart.body_motion import arm_anatomy as SP
    from fulldexart.body_motion import wrist_comfort as WC
    from fulldexart.body_motion.anatomical_ranges import SHOULDER_TWIST_MAX_DEG as SHI
    from fulldexart.body_motion.anatomical_ranges import SHOULDER_TWIST_MIN_DEG as SLO
    from fulldexart.body_motion.anatomical_ranges import side_signed
    from fulldexart.priors.models.fk import FK
    from fulldexart.priors.models.decoder import wrist_axes
    from fulldexart.scene.native_hand_factorization import select_model
    from fulldexart.scene.native_smplx_hand import decode
    z = np.load(npz_path, allow_pickle=True)
    side = 'right' if str(z['active_side']).startswith('r') else 'left'
    hand = decode(z)
    g = str(np.asarray(z['production_gender'] if 'production_gender' in z.files else 'male').reshape(()))
    model = select_model(hand or {'gender': g}, 'cpu')
    beta = torch.tensor(np.asarray(z['production_betas'], np.float32).reshape(1, -1))
    bp = torch.as_tensor(np.asarray(z['body_pose']), dtype=torch.float32).reshape(-1, 21, 3)
    wi, si = SP.ARM[side]['wrist'] - 1, SP.ARM[side]['shoulder'] - 1
    with torch.no_grad():
        sa = SP.shoulder_twist_axis(model, beta, 'cpu', side)
        tw = side_signed(SP.twist_about(bp[:, si], sa), side).numpy().astype(float)
        wr = np.degrees(WC.rom_excess(bp[:, wi], side, wrist_axes(FK('cpu'), torch.device('cpu'))).numpy().astype(float))
    sh = np.maximum(0., np.maximum(SLO - tw, tw - SHI))
    seg = json.loads(str(z['segment_boundaries_json']))
    return side, seg, dict(shoulder_twist=sh, wrist_rom=wr), tw


def check(run_dir, tau=TAU_DEG, out=None):
    """The arm check of a body motion run (run_dir/manipulation_motion_full.npz); the record is written to `out` (default
    run_dir/arm_check.json). -> dict(status 'ok', trigger, trigger_ranges, tau, side, manipulation, per range grasp_excess,
    max_excess, worsening, first_frame_past_tau)."""
    run = Path(run_dir)
    side, seg, X, tw = measure(run / 'manipulation_motion_full.npz')
    m0, m1 = [int(v) for v in seg['manipulation'][:2]]
    rec = dict(run=str(run), side=side, tau=tau, manipulation=[m0, m1],
               shoulder_twist_deg=dict(grasp=round(float(tw[m0]), 1), min=round(float(tw[m0:m1].min()), 1),
                                       max=round(float(tw[m0:m1].max()), 1)))
    trig = []
    for k, x in X.items():
        gex = float(x[m0])
        w = x[m0:m1] - gex
        idx = np.flatnonzero(w > tau)
        rec[k] = dict(grasp_excess=round(gex, 1), max_excess=round(float(x[m0:m1].max()), 1), worsening=round(float(w.max()), 1),
                      first_frame_past_tau=int(m0 + idx[0]) if len(idx) else None)
        if len(idx):
            trig.append(k)
    rec['trigger'] = bool(trig)
    rec['trigger_ranges'] = trig
    Path(out or run / 'arm_check.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return dict(rec, status='ok')
