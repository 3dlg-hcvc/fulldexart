"""Several contacts solved together: fingers closing on a fixed object, every bone moving with its own joint, all
touched segments in one tissue region.

GROUPS lists the finger groups and their joints; posed() poses the tissue and bones; lerp_flex() interpolates hand poses; run()
closes a hand from one pose to another on an object with the finite element model and reports each group's contact.
"""

import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from fulldexart.hand_simulation.deformable_hand.fem import State
from fulldexart.hand_simulation.deformable_hand.hand_data import recovered_pressure
from fulldexart.hand_simulation.deformable_hand.mano_surface import GROUPS


def lerp_flex(f0, f1, s):
    """The pose between two: joint angles linearly, full poses per joint (slerp)."""
    if isinstance(f0, dict):
        return {k: tuple((a + s * (b - a) for a, b in zip(f0[k], f1[k]))) for k in f0}
    (r0, t0), (r1, t1) = (f0, f1)
    d = Rotation.from_matrix(np.einsum('jba,jbc->jac', r0, r1)).as_rotvec()
    rel = np.einsum('jab,jbc->jac', r0, Rotation.from_rotvec(s * d).as_matrix())
    return (rel, (1 - s) * np.asarray(t0, float) + s * np.asarray(t1, float))


def posed(m, pose):
    """The posed tissue and bones for joint angles or a full pose."""
    if isinstance(pose, dict):
        return m.pose_nodes(pose)[0]
    rel, t = pose
    return m.pose_nodes_rel(np.asarray(rel), root_t=np.asarray(t, float))[0]


def run(
    hr,
    flexes,
    obj,
    el,
    contact_joints=None,
    mu=1.0,
    max_force=20.0,
    tag='',
    verbose=True,
    shifts=None,
    follow_rest=True,
    record=False,
    min_j=0.25,
    controller=None,
    max_steps=60,
    rigid_tol=0.0,
    offset=None,
    j_near=None,
):
    """Closes the hand from pose f0 to f1 on an object with the finite element model, the touched finger segments and
    their neighbours in one tissue region, every step displacement controlled (a failed step is halved). Returns the steps' states,
    the contact of every finger group and the solver's record."""
    m = hr.model
    n_skin = m.n_skin
    tic0 = time.perf_counter()
    pose0 = hr.pose(flexes[0])
    vol = hr.volume(pose0, el)
    gid = vol.meta['global_ids']
    lab = np.full(len(gid), -1)
    sk = gid < n_skin
    lab[sk] = hr.skin_label[gid[sk]]
    if contact_joints is not None:
        vol.contact = vol.contact & np.isin(lab, contact_joints)
    solver = hr.solver(vol, obj, mu=mu, pivot=pose0.Tw[0])
    setup = time.perf_counter() - tic0
    presc, free, cid = (solver.presc, solver.free, solver.contact.ids)
    cgroup = np.array([next((g for g, js in GROUPS.items() if lab[c] in js), 'palm') for c in cid])
    free_glob = np.zeros(len(m.nodes), bool)
    free_glob[gid[free]] = True
    rigid_skin = np.flatnonzero(~free_glob[:n_skin])
    if contact_joints is not None:
        own = np.isin(hr.skin_label, contact_joints)
        rigid_skin = rigid_skin[own[rigid_skin]]
    if controller is not None and hasattr(controller, 'rigid_skin'):
        controller.rigid_skin = rigid_skin
    st = State(x=vol.X.copy(), t=np.zeros(3), R=np.eye(3))
    x_prev = pose0.x[gid]
    rows = []
    rec = dict(u=[], fn=[], ft=[], slip=[], step=[], xc=[])
    A = solver.contact.area
    stop = None
    sh = np.zeros((len(flexes), 3)) if shifts is None else np.asarray(shifts, float)
    pose_hist, sh_hist = ([flexes[0]], [sh[0]])
    dl_hist = [float(offset.delta) if offset is not None else 0.0]
    n_steps = max_steps if controller is not None else len(flexes) - 1
    rest_s = [0.0]
    failed_steps = []
    lbs_bad = [np.zeros(len(vol.tets), bool)]

    def attempt(st, x_lbs_from, flex_to, t_to, dl_to, depth):
        if offset is not None:
            offset.delta = dl_to
        x_lbs = posed(m, flex_to)[gid]
        if follow_rest:
            t0 = time.perf_counter()
            Dm, params, bad = hr.rest_at(vol, x_lbs, x_prev=x_lbs_from, Dm_prev=solver.mesh.Dm)
            solver.set_rest(Dm, params)
            lbs_bad[0] = bad
            rest_s[0] += time.perf_counter() - t0
        solver.set_prescribed(x_lbs[presc])
        guess = (st.x + (x_lbs - x_lbs_from) + (t_to - st.t), t_to)
        new = solver.solve_step(
            st,
            np.eye(3),
            load=np.zeros(3),
            fixed_t_mask=np.ones(3, bool),
            t_target=t_to,
            guess=guess,
            max_iter=150,
            tol=1e-08,
            lagging=0,
            substeps=0,
        )
        if new.info['converged'] or depth <= 0:
            return (new, x_lbs, new.info['iterations'])
        return (None, x_lbs, new.info['iterations'])

    def solve_to(st, x_from, f_from, f_to, t_from, t_to, dl_from, dl_to, depth=2):
        new, x_lbs, its = attempt(st, x_from, f_to, t_to, dl_to, 0 if depth <= 0 else 1)
        if new is not None and new.info['converged']:
            return (new, x_lbs, its, 1)
        if depth <= 0:
            return (new, x_lbs, its, 1)
        f_mid, t_mid, dl_mid = (lerp_flex(f_from, f_to, 0.5), 0.5 * (t_from + t_to), 0.5 * (dl_from + dl_to))
        mid, x_mid, its1, n1 = solve_to(st, x_from, f_from, f_mid, t_from, t_mid, dl_from, dl_mid, depth - 1)
        if mid is None or not mid.info['converged']:
            return (mid, x_mid, its + its1, n1)
        end, x_end, its2, n2 = solve_to(mid, x_mid, f_mid, f_to, t_mid, t_to, dl_mid, dl_to, depth - 1)
        return (end, x_end, its + its1 + its2, n1 + n2)

    for k in range(1, n_steps + 1):
        if controller is not None:
            nxt = controller(k, rows)
            if nxt is None:
                stop = f'step {k}: closing done'
                break
            f_k, s_k = (nxt[0], np.asarray(nxt[1], float))
            dl_k = float(nxt[2]) if len(nxt) > 2 else dl_hist[-1]
        else:
            f_k, s_k, dl_k = (flexes[k], sh[k], dl_hist[-1])
        tic = time.perf_counter()
        keep = (solver.mesh.Dm.copy(), solver.mesh.params.copy(), lbs_bad[0].copy())
        new, x_lbs, its, pieces = solve_to(st, x_prev, pose_hist[-1], f_k, sh_hist[-1], s_k, dl_hist[-1], dl_k)
        sec = time.perf_counter() - tic
        bad_step = None
        if new is None or not new.info['converged']:
            bad_step = f'step {k}: not converged'
        else:
            xr = posed(m, f_k)[rigid_skin] + s_k
            pen = obj.query(xr)[0].min() if len(rigid_skin) else np.inf
            if pen < -rigid_tol:
                bad_step = f'step {k}: rigid skin {pen * 1000000.0:.0f} um inside the object'
        if bad_step is not None:
            if controller is not None and hasattr(controller, 'failed') and controller.failed(k, bad_step):
                solver.set_rest(keep[0], keep[1])
                lbs_bad[0] = keep[2]
                if offset is not None:
                    offset.delta = dl_hist[-1]
                failed_steps.append(bad_step)
                if verbose:
                    print(f'  [{tag}] {bad_step}: move taken back ({controller.failed_note(k)})', flush=True)
                continue
            stop = bad_step
            break
        st, x_prev = (new, x_lbs)
        pose_hist.append(f_k)
        sh_hist.append(s_k)
        dl_hist.append(dl_k)
        fv = solver.contact_force_vectors(st)
        ft = st.ft if st.ft is not None else np.zeros_like(fv)
        if record:
            rec['u'].append((st.x[free] - (x_lbs[free] + s_k)).astype(np.float32))
            rec['fn'].append(fv.astype(np.float32))
            rec['ft'].append(ft.astype(np.float32))
            rec['slip'].append((st.slip if st.slip is not None else np.zeros(len(cid))).astype(np.int8))
            rec['step'].append(k)
            rec['xc'].append(st.x[cid].astype(np.float32))
        f = fv + ft
        per = {g: np.round(f[cgroup == g].sum(0), 5).tolist() for g in GROUPS if (cgroup == g).any()}
        pn = np.linalg.norm(fv, axis=1)
        p_rec = recovered_pressure(st.x[cid], pn, A)
        on = p_rec > max(0.01 * p_rec.max(), 20.0) if p_rec.max() > 0 else np.zeros(len(A), bool)
        J_all = solver.element_J(st.x)
        J = J_all[~lbs_bad[0]] if (~lbs_bad[0]).any() else J_all
        valid = np.flatnonzero(~lbs_bad[0]) if (~lbs_bad[0]).any() else np.arange(len(J_all))
        e_min = int(vol.meta['global_elems'][valid[int(np.argmin(J_all[valid]))]])
        J_judge = float(J.min())
        if j_near is not None:
            loaded = cid[pn > 1e-06]
            J_judge = 1.0
            if len(loaded):
                dd, _ = cKDTree(st.x[loaded]).query(st.x[vol.tets[valid]].mean(1), distance_upper_bound=j_near)
                if np.isfinite(dd).any():
                    J_judge = float(J_all[valid][np.isfinite(dd)].min())
        tot = float(sum((np.linalg.norm(v) for v in per.values())))
        rows.append(
            dict(
                step=k,
                s=k / max(n_steps, 1),
                per_group=per,
                force_norm_sum=tot,
                area_mm2=float(A[on].sum() * 1000000.0),
                peak_kpa=float(p_rec.max() / 1000.0),
                min_J=float(J.min()),
                min_J_all=float(J_all.min()),
                lbs_degenerate=int(lbs_bad[0].sum()),
                min_J_joint=int(m.elem_joint[e_min]),
                min_J_depth_mm=float(m.elem_depth[e_min] * 1000.0),
                min_J_judged=J_judge,
                offset_mm=dl_k * 1000.0,
                iterations=int(its),
                pieces=int(pieces),
                seconds=round(sec, 3),
                pinned_iterations=int(new.info.get('pinned', 0)),
            )
        )
        if verbose:
            gs = ', '.join((f'{g} {np.linalg.norm(v):.2f}' for g, v in per.items() if np.linalg.norm(v) > 0.001))
            print(
                f"  [{tag}] step {k:2d}: |F| by group (N): {gs or '-'}; area {rows[-1]['area_mm2']:.0f} mm2, min J {rows[-1]['min_J']:.2f}"
                + (f' (near contact {J_judge:.2f})' if j_near is not None else '')
                + f" (LBS-collapsed {rows[-1]['lbs_degenerate']}: {rows[-1]['min_J_all']:.2f}), "
                + (f'offset {dl_k * 1000.0:.2f} mm, ' if offset is not None else '')
                + f"{its} it{('' if pieces == 1 else f' ({pieces} pieces)')}, {sec:.2f} s",
                flush=True,
            )
        if tot > max_force or J_judge < min_j:
            stop = (
                f"step {k}: limit (force {tot:.1f} N, min J {J_judge:.2f}{(' near the contact' if j_near is not None else '')})"
            )
            break
    if stop is None and controller is not None:
        stop = f'max steps ({n_steps})'
    solver.release()
    total = time.perf_counter() - tic0
    arrays = None
    if record:
        arrays = dict(
            global_ids=gid.astype(np.int32),
            global_elems=vol.meta['global_elems'].astype(np.int32),
            rigid=vol.rigid,
            contact_ids=cid.astype(np.int32),
            free_ids=free.astype(np.int32),
            X=vol.X.astype(np.float32),
            contact_area=A.astype(np.float32),
            step=np.array(rec['step'], np.int32),
        )
        if rec['u']:
            arrays.update(
                u=np.stack(rec['u']),
                fn=np.stack(rec['fn']),
                ft=np.stack(rec['ft']),
                slip=np.stack(rec['slip']),
                xc=np.stack(rec['xc']),
            )
    return dict(
        tag=tag,
        arrays=arrays,
        poses=pose_hist,
        shifts=np.array(sh_hist),
        tets=int(len(vol.tets)),
        failed_steps=failed_steps,
        contact_candidates=int(len(cid)),
        setup_s=round(setup, 2),
        rest_update_s=round(rest_s[0], 2),
        solve_s=round(sum((r['seconds'] for r in rows)), 2),
        total_s=round(total, 2),
        stop=stop,
        rows=rows,
    )
