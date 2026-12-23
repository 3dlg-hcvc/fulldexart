"""The key body pose solver on the GPU: the terms of key_poses, evaluated for all starts at once and replayed as one
compiled graph per step. It returns what key_poses.solve_program returns.
"""

from __future__ import annotations
import math
import time
import types
import numpy as np
import torch
import fulldexart.body_motion.key_poses as GK
import fulldexart.body_motion.key_poses as _GK
from fulldexart.body_motion.key_poses import CONT_SLOTS, ELBOW_SLOT, FLEX_SIGN, RX, TOE_SLOTS, com_of, standing_effort, support_halfplanes
from fulldexart.body_motion.key_poses import spine_twist_deg

LAST_TIMING = {}
_GK_SOLVE = GK.solve_program
_ACTIVE = __import__("threading").local()
_SDF_CACHE = []
_SDF_CACHE_MAX = 24


def _sdf_key(solids, floor, lo_y, hi_y, device):
    return (
        tuple((id(c) for c in solids)),
        float(floor),
        tuple(np.asarray(lo_y, np.float64).tolist()),
        tuple(np.asarray(hi_y, np.float64).tolist()),
        0.02,
        str(device),
    )


def _sdf_cached(key, solids):
    for k_, keep_, s_ in _SDF_CACHE:
        if k_ == key and len(keep_) == len(solids) and all((a is b for (a, b) in zip(keep_, solids))):
            return s_
    return None


def _sdf_host(solids, floor, lo_y, hi_y, device):
    from fulldexart.scene.scene_occupancy import _build_grid

    c = np.array([[x, y, z] for x in (lo_y[0], hi_y[0]) for y in (lo_y[1], hi_y[1]) for z in (lo_y[2], hi_y[2])])
    cz = np.stack([c[:, 0], -c[:, 2], c[:, 1] - floor], 1)
    lo = cz.min(0)
    shape = tuple((int(math.ceil(v)) for v in (cz.max(0) - lo) / 0.02))
    (sdf, occupied) = _build_grid(solids, lo, shape, 0.02, floor, device)
    return (lo, shape, sdf, occupied)


def _sdf_object(host, floor, device):
    import fulldexart.scene.scene_occupancy as SO

    (lo, shape, sdf, occupied) = host
    s = SO.SceneSDF.__new__(SO.SceneSDF)
    (s.lo, s.shape, s.occupied) = (lo, shape, occupied)
    s.grid = torch.tensor(
        np.ascontiguousarray(np.asarray(sdf, np.float32).transpose(2, 1, 0))[None, None], device=device
    )
    (s.pitch, s.floor) = (0.02, float(floor))
    s.lo_t = torch.tensor(s.lo, dtype=torch.float32, device=device)
    s.ext = torch.tensor([0.02 * v for v in s.shape], dtype=torch.float32, device=device)
    return s


def scene_sdfs(lists, floor, lo_y, hi_y, device="cpu"):
    keys = [_sdf_key(L, floor, lo_y, hi_y, device) if L is not None else None for L in lists]
    todo = {}
    for k_, L in zip(keys, lists):
        if k_ is not None and k_ not in todo and (_sdf_cached(k_, L) is None):
            todo[k_] = L
    if todo:
        n_th = int(torch.get_num_threads() or 1)
        items = list(todo.items())
        if n_th > 1 and len(items) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(min(n_th, len(items))) as ex:
                hosts = list(ex.map(lambda kv: _sdf_host(kv[1], floor, lo_y, hi_y, device), items))
        else:
            hosts = [_sdf_host(L, floor, lo_y, hi_y, device) for (_, L) in items]
        for (k_, L), host in zip(items, hosts):
            _SDF_CACHE.append((k_, list(L), _sdf_object(host, floor, device)))
        del _SDF_CACHE[:-_SDF_CACHE_MAX]
    return [_sdf_cached(k_, L) if k_ is not None else None for (k_, L) in zip(keys, lists)]


class _LeanSMPLX:
    def __init__(self, model, betas, left_hand_pose, right_hand_pose, *, ordered=False, vertex_ids=None):
        import torch.nn.functional as F
        from smplx.lbs import blend_shapes, vertices2joints

        n = int(left_hand_pose.shape[0])
        (self.n, self.model, self.F) = (n, model, F)
        assert not model.use_pca and (not getattr(model, "use_face_contour", False)) and (model.joint_mapper is None)
        assert hasattr(model, "transl")
        (dev, dtype) = (betas.device, betas.dtype)
        g = lambda nm: getattr(model, nm).detach().reshape(1, -1).expand(n, -1)
        (self.jaw, self.leye, self.reye) = (g("jaw_pose"), g("leye_pose"), g("reye_pose"))
        (self.lh, self.rh) = (left_hand_pose.expand(n, -1), right_hand_pose.expand(n, -1))
        par = model.parents
        self.par = [int(x) for x in (par.tolist() if torch.is_tensor(par) else par)]
        self.ordered = ordered
        if not ordered:
            # All joints at a given depth depend only on the preceding level.
            # Build the gathers once, outside the optimizer and CUDA graph capture.
            levels = [[0]]
            depths = [0]
            for joint, parent in enumerate(self.par[1:], 1):
                depth = depths[parent] + 1
                depths.append(depth)
                if depth == len(levels):
                    levels.append([])
                levels[depth].append(joint)
            index = lambda ids: torch.tensor(ids, dtype=torch.long, device=dev)
            self.levels = [
                (index(curr), index([prev.index(self.par[j]) for j in curr]))
                for prev, curr in zip(levels, levels[1:])
            ]
            self.joint_order = index(np.argsort([j for level in levels for j in level]))
        with torch.no_grad():
            betas_n = betas.expand(n, -1)
            shape_components = torch.cat([betas_n, g("expression")], dim=-1)
            shapedirs = torch.cat([model.shapedirs, model.expr_dirs], dim=-1)
            v_shaped = model.v_template + blend_shapes(shape_components, shapedirs)
            J = vertices2joints(model.J_regressor, v_shaped)
            joints = torch.unsqueeze(J, dim=-1)
            rel_joints = joints.clone()
            rel_joints[:, 1:] -= joints[:, torch.as_tensor(self.par[1:], dtype=torch.long, device=dev)]
            (self.v_shaped, self.rel_joints) = (v_shaped, rel_joints)
            self.joints_homogen = F.pad(joints, [0, 0, 0, 1])
            self.posedirs, self.weights = model.posedirs, model.lbs_weights
            if vertex_ids is not None:
                # Shape and joints use the full mesh. Only pose offsets and
                # skinning are separable by vertex, as in pose_refinement.
                cols = (3 * vertex_ids[:, None] + torch.arange(3, device=dev)).reshape(-1)
                self.v_shaped = v_shaped[:, vertex_ids]
                self.posedirs = model.posedirs[:, cols]
                self.weights = model.lbs_weights[vertex_ids]
            self.ident = torch.eye(3, dtype=dtype, device=dev)
            n_rest = int(model.vertex_joint_selector.extra_joints_idxs.numel()) + int(model.lmk_faces_idx.numel())
            self.rest_rows = torch.zeros(n, n_rest, 3, dtype=dtype, device=dev)
        self.nj = int(model.J_regressor.shape[0])

    def __call__(self, body_pose, global_orient, transl, *, hands=None):
        from smplx.lbs import batch_rodrigues, transform_mat

        (F, m, n) = (self.F, self.model, self.n)
        (body_pose, global_orient, transl) = (
            body_pose.reshape(n, 63),
            global_orient.reshape(n, 3),
            transl.reshape(n, 3),
        )
        left, right = (self.lh, self.rh) if hands is None else hands
        full_pose = torch.cat(
            [
                global_orient.reshape(-1, 1, 3),
                body_pose.reshape(-1, m.NUM_BODY_JOINTS, 3),
                self.jaw.reshape(-1, 1, 3),
                self.leye.reshape(-1, 1, 3),
                self.reye.reshape(-1, 1, 3),
                left.reshape(-1, 15, 3),
                right.reshape(-1, 15, 3),
            ],
            dim=1,
        ).reshape(-1, 165)
        full_pose += m.pose_mean
        rot_mats = batch_rodrigues(full_pose.view(-1, 3)).view([n, -1, 3, 3])
        pose_feature = (rot_mats[:, 1:, :, :] - self.ident).view([n, -1])
        pose_offsets = torch.matmul(pose_feature, self.posedirs).view(n, -1, 3)
        v_posed = pose_offsets + self.v_shaped
        transforms_mat = transform_mat(rot_mats.reshape(-1, 3, 3), self.rel_joints.reshape(-1, 3, 1)).reshape(
            -1, self.nj, 4, 4
        )
        if self.ordered:
            # Trajectory IK is sensitive to the accumulation order of gradients
            # from siblings. Match smplx.lbs.batch_rigid_transform there.
            # Each local transform is consumed exactly once. Unbinding joins
            # their gradients without scattering each into a full joint array.
            local = transforms_mat.unbind(1)
            chain = [local[0]]
            for i, parent in enumerate(self.par[1:], 1):
                chain.append(torch.matmul(chain[parent], local[i]))
            transforms = torch.stack(chain, dim=1)
        else:
            chain = [transforms_mat[:, :1]]
            for joints, parents in self.levels:
                chain.append(torch.matmul(chain[-1].index_select(1, parents), transforms_mat.index_select(1, joints)))
            transforms = torch.cat(chain, dim=1).index_select(1, self.joint_order)
        posed_joints = transforms[:, :, :3, 3]
        rel_transforms = transforms - F.pad(torch.matmul(transforms, self.joints_homogen), [3, 0, 0, 0, 0, 0, 0, 0])
        W = self.weights.unsqueeze(dim=0).expand([n, -1, -1])
        T = torch.matmul(W, rel_transforms.view(n, self.nj, 16)).view(n, -1, 4, 4)
        homogen_coord = torch.ones([n, v_posed.shape[1], 1], dtype=v_posed.dtype, device=v_posed.device)
        v_posed_homo = torch.cat([v_posed, homogen_coord], dim=2)
        v_homo = torch.matmul(T, torch.unsqueeze(v_posed_homo, dim=-1))
        vertices = v_homo[:, :, :3, 0]
        joints = torch.cat([posed_joints, self.rest_rows], dim=1)
        joints += transl.unsqueeze(dim=1)
        vertices += transl.unsqueeze(dim=1)
        return types.SimpleNamespace(vertices=vertices, joints=joints)


class _PriorEnergy:
    def __init__(self, prior, dev):
        from fulldexart.priors.models import api as A, canon as C, model as M, state as S

        (self.A, self.C, self.M, self.S) = (A, C, M, S)
        (self.prior, self.p, self.net) = (prior, prior.p, prior.p.net)
        dt = torch.float32
        T_ = lambda v: torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
        (self.canon, self.canon_kw) = (prior.canon, dict(prior.canon_kw))
        ax = C.rest_axes()
        self.ax = {s: {k: T_(v) for (k, v) in ax[s].items()} for s in ax}
        self.hinge = {k: T_(v) for (k, v) in C.HINGE.items()}
        self.R0 = A._R0.to(device=dev, dtype=dt)
        self.block_idx = [
            torch.as_tensor([S.J[n_] for n_ in js], dtype=torch.long, device=dev) if kind == "rot" else None
            for (_, js, kind) in S.BLOCKS
        ]
        self.order = torch.arange(M.NB, device=dev)
        with torch.no_grad():
            self.std_logdet = self.p.charts.std_logdet()

    def canonicalize(self, body_pose, hinge=True, pronation=True, split=None, tol=0.0):
        C = self.C
        from fulldexart.priors.models.state import quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat

        split = C.PRONATION_SPLIT if split is None else split
        bp = body_pose.reshape(-1, 21, 3)
        q = list(rotvec_to_quat(bp).unbind(1))
        RAMP = C.RAMP

        def apply(qq, v):
            v = v.expand(qq.shape[0], 3)
            (w, xyz) = (qq[:, 3:], qq[:, :3])
            t = 2 * torch.cross(xyz, v, dim=-1)
            return v + w * t + torch.cross(xyz, t, dim=-1)

        def axis_q(axis, deg):
            h = torch.deg2rad(deg)[:, None] / 2
            return torch.cat([torch.sin(h) * axis[None], torch.cos(h)], -1)

        def hinge_(prox, joint, u, f, h, flex_sign):
            d = apply(q[joint], f)
            target = f @ h
            off = torch.rad2deg(
                torch.asin((d @ h).clamp(-0.999999, 0.999999)) - torch.asin(target.clamp(-0.999999, 0.999999))
            )
            ud = d @ u
            A = d @ h - ud * (u @ h)
            B = torch.cross(u.expand_as(d), d, dim=-1) @ h
            C_ = ud * (u @ h)
            rho = torch.sqrt(A**2 + B**2 + 1e-12)
            phi = torch.atan2(B, A)
            ac = torch.acos(((target - C_) / rho).clamp(-0.999999, 0.999999))
            cands = [phi + ac, phi - ac]
            cands = [torch.atan2(torch.sin(c), torch.cos(c)) for c in cands]
            fperp = f - f @ h * h
            score = []
            for c in cands:
                (cc, ss) = (torch.cos(c)[:, None], torch.sin(c)[:, None])
                dd = d * cc + torch.cross(u.expand_as(d), d, dim=-1) * ss + (d @ u)[:, None] * u * (1 - cc)
                dp = dd - (dd @ h)[:, None] * h
                th = (
                    torch.rad2deg(torch.atan2(torch.cross(fperp.expand_as(dp), dp, dim=-1) @ h, dp @ fperp)) * flex_sign
                )
                score.append(torch.rad2deg(c.abs()) + 3.0 * (-th - 30.0).clamp_min(0))
            a = torch.rad2deg(torch.where(score[0] <= score[1], cands[0], cands[1]))
            sep = torch.rad2deg(torch.acos(ud.clamp(-0.999999, 0.999999)))
            a = a * ((sep - RAMP[0]) / (RAMP[1] - RAMP[0])).clamp(0, 1)
            if tol > 0:
                a = a * ((off.abs() - tol) / off.abs().clamp_min(1e-06)).clamp(0, 1)
            q[prox] = quat_mul(q[prox], axis_q(u, -a))
            q[joint] = quat_mul(axis_q(u, a), q[joint])

        def twist_split(qq, axis):
            p = (qq[:, :3] @ axis)[:, None] * axis[None]
            t = torch.cat([p, qq[:, 3:]], -1)
            t = t / (t.norm(dim=-1, keepdim=True) + 1e-12)
            ang = torch.rad2deg(quat_to_rotvec(t) @ axis)
            return (ang, quat_mul(qq, quat_conj(t)))

        for s, J in C.SIDES.items():
            A_ = self.ax[s]
            if hinge:
                hinge_(J["shoulder"], J["elbow"], A_["upper"], A_["fore"], self.hinge["elbow"], C.FLEX_SIGN["elbow", s])
                hinge_(J["hip"], J["knee"], A_["thigh"], A_["shin"], self.hinge["knee"], C.FLEX_SIGN["knee", s])
            if pronation:
                f = A_["fore"]
                (ge, Se) = twist_split(q[J["elbow"]], f)
                (bwi, Swi) = twist_split(quat_conj(q[J["wrist"]]), f)
                (bw, Sw) = (-bwi, quat_conj(Swi))
                tot = ge + bw
                q[J["elbow"]] = quat_mul(Se, axis_q(f, split * tot))
                q[J["wrist"]] = quat_mul(axis_q(f, (1 - split) * tot), Sw)
        return quat_to_rotvec(torch.stack(q, 1))

    def tilt(self, global_orient):
        from fulldexart.priors.models.state import quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat

        q = quat_mul(rotvec_to_quat(global_orient), quat_conj(self.R0).expand(len(global_orient), 4))
        qi = quat_conj(q)
        tw = torch.stack([torch.zeros_like(qi[:, 0]), torch.zeros_like(qi[:, 0]), qi[:, 2], qi[:, 3]], -1)
        tw = tw / (tw.norm(dim=-1, keepdim=True) + 1e-12)
        s = quat_mul(tw, q)
        return quat_to_rotvec(s)[:, :2]

    def to_tokens(self, root_h, root_tilt, rot):
        from fulldexart.priors.models.state import BLOCKS, MAX_DIM, log_jacobian, quat_conj, quat_mul, quat_to_rotvec, rotvec_to_quat

        ch = self.p.charts
        q = rotvec_to_quat(rot)
        x = quat_to_rotvec(quat_mul(quat_conj(ch.ref_q).expand_as(q), q))
        (out, lj) = ([], [])
        for (name, js, kind), idx in zip(BLOCKS, self.block_idx):
            if kind == "root_h":
                out.append(root_h)
                lj.append(torch.zeros_like(root_h[:, 0]))
            elif kind == "root_tilt":
                out.append(root_tilt)
                lj.append(log_jacobian(torch.cat([root_tilt, torch.zeros_like(root_tilt[:, :1])], -1)))
            else:
                out.append(x[:, idx].reshape(len(x), -1))
                lj.append(log_jacobian(x[:, idx]).sum(-1))
        lj = torch.stack(lj, -1)
        B = root_h.shape[0]
        tok = root_h.new_zeros(B, len(BLOCKS), MAX_DIM)
        for i, b in enumerate(out):
            d = b.shape[-1]
            tok[:, i, :d] = (b - ch.mu[i, :d]) / ch.sd[i, :d]
        return (tok, lj)

    def net_block_nll(self, tok, ctx):
        from fulldexart.priors.models.state import BLOCK_DIMS

        (net, NB) = (self.net, self.M.NB)
        c0 = net.ctx(ctx)
        seq = [c0]
        for t in range(NB - 1):
            seq.append(net.inp[t](tok[:, t, : BLOCK_DIMS[t]]) + net.block_emb[t])
        x = torch.stack(seq, 1) + net.query_emb[self.order][None]
        mask = torch.triu(torch.full((NB, NB), float("-inf"), device=tok.device), 1)
        h = net.norm(net.tf(x, mask=mask, is_causal=True))
        out = tok.new_zeros(tok.shape[0], NB)
        for t in range(NB):
            out[:, t] = net.heads[t].nll(h[:, t], tok[:, t, : BLOCK_DIMS[t]])
        return out

    def energy(self, go, body_pose, pelvis_height, ctx):
        bp = body_pose.reshape(len(go), 21, 3)
        h = pelvis_height.reshape(-1, 1)
        if self.canon:
            bp = self.canonicalize(bp, **self.canon_kw)
        t = self.tilt(go)
        (tok, lj) = self.to_tokens(h, t, bp)
        n = self.net_block_nll(tok, self.p.context(ctx, None))
        return (n + self.std_logdet + lj).sum(-1)


def _same(a, b):
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)) or a.shape != b.shape or a.dtype != b.dtype:
            return False
        return bool(
            torch.equal(a, b)
            or (
                a.is_floating_point()
                and torch.equal(torch.nan_to_num(a, nan=7.25), torch.nan_to_num(b, nan=7.25))
                and bool((a.isnan() == b.isnan()).all())
            )
        )
    return a == b


def solve_program(
    e,
    prior,
    grasp,
    stand=None,
    steps=1200,
    margin=0.01,
    w_wrist=50.0,
    w_wrist_rot=20.0,
    w_scene=100.0,
    w_prior=0.05,
    w_floor=20.0,
    w_balance=10.0,
    w_hyper=1000.0,
    w_init=2.0,
    w_feet=20.0,
    lr=0.008,
    contact_support=True,
    contact_m=0.015,
    feet_groups=None,
    w_wrist_rom=0.0,
    w_self=0.0,
    w_hang=0.0,
    w_lean=0.0,
    lean_free_deg=10.0,
    centre=None,
    w_centre=0.0,
    w_reach=0.0,
    reach_max=0.6,
    face=None,
    w_face=0.0,
    face_free_deg=35.0,
    w_step=0.0,
    step_free_cm=10.0,
    keep_best=False,
    feet_relative_balance=False,
    w_ext=0.0,
    ext_max=0.85,
    w_wrist_comfort=0.0,
    w_roll=4.0,
    roll_step_deg=4.0,
    select="score",
    w_effort=0.0,
    w_cont=0.0,
    cont_pelvis=0.0,
    fallback="depth",
    trace=None,
    w_stack=0.0,
    w_drop=0.0,
    cont_height=1.0,
    select_prior=0.0,
    w_wpeople=0.0,
    w_apeople=0.0,
    arm_branch_deg=0.0,
    select_data=None,
    w_twist=0.0,
    twist_free_deg=20.0,
):
    kw_all = dict(
        steps=steps,
        margin=margin,
        w_wrist=w_wrist,
        w_wrist_rot=w_wrist_rot,
        w_scene=w_scene,
        w_prior=w_prior,
        w_floor=w_floor,
        w_balance=w_balance,
        w_hyper=w_hyper,
        w_init=w_init,
        w_feet=w_feet,
        lr=lr,
        contact_support=contact_support,
        contact_m=contact_m,
        feet_groups=feet_groups,
        w_wrist_rom=w_wrist_rom,
        w_self=w_self,
        w_hang=w_hang,
        w_lean=w_lean,
        lean_free_deg=lean_free_deg,
        centre=centre,
        w_centre=w_centre,
        w_reach=w_reach,
        reach_max=reach_max,
        face=face,
        w_face=w_face,
        face_free_deg=face_free_deg,
        w_step=w_step,
        step_free_cm=step_free_cm,
        keep_best=keep_best,
        feet_relative_balance=feet_relative_balance,
        w_ext=w_ext,
        ext_max=ext_max,
        w_wrist_comfort=w_wrist_comfort,
        w_roll=w_roll,
        roll_step_deg=roll_step_deg,
        select=select,
        w_effort=w_effort,
        w_cont=w_cont,
        cont_pelvis=cont_pelvis,
        fallback=fallback,
        trace=trace,
        w_stack=w_stack,
        w_drop=w_drop,
        cont_height=cont_height,
        select_prior=select_prior,
    )
    if w_wpeople > 0:
        kw_all["w_wpeople"] = w_wpeople
    if w_apeople > 0:
        kw_all["w_apeople"] = w_apeople
    if arm_branch_deg > 0:
        kw_all["arm_branch_deg"] = arm_branch_deg
    if w_twist > 0:
        kw_all["w_twist"] = w_twist
        kw_all["twist_free_deg"] = twist_free_deg
    if select_data is not None:
        kw_all["select_data"] = select_data
    dev = e.dev
    if not str(dev).startswith("cuda") or getattr(_ACTIVE, "on", False):
        return _GK_SOLVE(e, prior, grasp, stand, **kw_all)
    phase = {"loop": False}
    _ACTIVE.on = True
    try:
        return _solve_fast(e, prior, grasp, stand, kw_all, phase=phase)
    except Exception as exc:
        if not isinstance(exc, _Fallback) and phase["loop"]:
            raise
        msg = str(exc) if isinstance(exc, _Fallback) else f"fast setup failed ({type(exc).__name__}: {str(exc)[:300]})"
        print(
            f"not computed: the compiled key-pose solver (the plain one runs: slower, same result) ({type(exc).__name__}: {exc})",
            flush=True,
        )
        LAST_TIMING.clear()
        LAST_TIMING["fallback"] = msg
        try:
            prior.to("cpu")
        except Exception:
            pass
        return _GK_SOLVE(e, prior, grasp, stand, **kw_all)
    finally:
        _ACTIVE.on = False


class _Fallback(Exception):
    pass


def _solve_fast(e, prior, grasp, stand, kw_all, phase=None):
    (steps, margin, w_wrist, w_wrist_rot, w_scene) = (
        kw_all[k] for k in ("steps", "margin", "w_wrist", "w_wrist_rot", "w_scene")
    )
    (w_prior, w_floor, w_balance, w_hyper, w_init, w_feet, lr) = (
        kw_all[k] for k in ("w_prior", "w_floor", "w_balance", "w_hyper", "w_init", "w_feet", "lr")
    )
    (contact_support, contact_m, feet_groups, w_wrist_rom) = (
        kw_all[k] for k in ("contact_support", "contact_m", "feet_groups", "w_wrist_rom")
    )
    lean_free_deg = float(kw_all.get("lean_free_deg", 10.0))
    (w_self, w_hang, w_lean, centre, w_centre, w_reach, reach_max) = (
        kw_all[k] for k in ("w_self", "w_hang", "w_lean", "centre", "w_centre", "w_reach", "reach_max")
    )
    (face, w_face, face_free_deg, w_step, step_free_cm, keep_best) = (
        kw_all[k] for k in ("face", "w_face", "face_free_deg", "w_step", "step_free_cm", "keep_best")
    )
    (feet_relative_balance, w_ext, ext_max, w_wrist_comfort, w_roll, roll_step_deg) = (
        kw_all[k] for k in ("feet_relative_balance", "w_ext", "ext_max", "w_wrist_comfort", "w_roll", "roll_step_deg")
    )
    (select, w_effort, w_cont, fallback, trace) = (
        kw_all[k] for k in ("select", "w_effort", "w_cont", "fallback", "trace")
    )
    (cont_pelvis, w_stack) = (kw_all["cont_pelvis"], kw_all["w_stack"])
    (w_drop, cont_height) = (kw_all["w_drop"], kw_all["cont_height"])
    select_prior = kw_all.get("select_prior", 0.0)
    w_wpeople = float(kw_all.get("w_wpeople", 0.0) or 0.0)
    w_apeople = float(kw_all.get("w_apeople", 0.0) or 0.0)
    arm_branch_deg = float(kw_all.get("arm_branch_deg", 0.0) or 0.0)
    w_twist = float(kw_all.get("w_twist", 0.0) or 0.0)
    twist_free_deg = float(kw_all.get("twist_free_deg", 20.0))
    select_data = kw_all.get("select_data")
    posture_select_data = GK.posture_select_data
    tm = {}
    t_start = time.perf_counter()
    from fulldexart.priors.models.fk import FK
    from fulldexart.priors.models.state import quat_mul, quat_to_rotvec, rotvec_to_quat

    dev = e.dev
    T = lambda a_: torch.tensor(np.asarray(a_, np.float32), device=dev)
    nfk = FK(dev)
    qRX = T(RX.as_quat())[None]
    seed_toes = T(_GK.run_toes(e))
    W = e.model.lbs_weights.detach()
    dom = W.argmax(1)
    rid = torch.as_tensor(e.rid, device=dev).long()
    not_hand = torch.ones(W.shape[0], dtype=torch.bool, device=dev)
    not_hand[rid] = False
    not_hand = not_hand & ~torch.isin(
        dom,
        torch.tensor(
            [18, 20] + list(range(25, 40)) if e.side == "left" else [19, 21] + list(range(40, 55)), device=dev
        ),
    )
    try:
        from fulldexart.priors.models.decoder import wrist_axes, wrist_excess

        w_axes = wrist_axes(nfk, dev)
    except ImportError:
        wrist_excess = w_axes = None
        if w_wrist_rom > 0:
            raise
    (sc_self, self_keep) = (None, None)
    if w_self > 0:
        from fulldexart.body_motion.body_self_collision import BodySelfCollision

        sc_self = BodySelfCollision(e.model, e.betas, device=dev, deterministic=e.deterministic)
        arms_ = ("l_arm_upper", "l_arm_lower", "l_hand", "r_arm_upper", "r_arm_lower", "r_hand")
        bodyp_ = ("torso", "l_leg_upper", "r_leg_upper")
        self_keep = [
            i
            for (i, (a_, b_)) in enumerate(sc_self.pairs)
            if a_ in arms_ and b_ in bodyp_ or (b_ in arms_ and a_ in bodyp_)
        ]
    free_ = "left" if e.side == "right" else "right"
    free_j = (16, 18, 20) if free_ == "left" else (17, 19, 21)
    free_slots = [12, 15, 17, 19] if free_ == "left" else [13, 16, 18, 20]
    stands = (
        []
        if stand is None
        else [dict(stand, name=stand.get("name", "stand"))]
        if isinstance(stand, dict)
        else list(stand)
    )
    groups = [dict(g, kind="grasp") for g in grasp] + [dict(s_, kind="stand") for s_ in stands]
    (Pg, P_) = (len(grasp), len(groups))
    names = [g["name"] for g in groups]
    fg = [list(range(P_))] if not feet_groups else [[names.index(n_) for n_ in grp] for grp in feet_groups]
    assert sorted((i for grp in fg for i in grp)) == list(range(P_)), (
        f"feet_groups {feet_groups} must cover {names} once"
    )
    B = len(groups[0]["inits"])
    assert all((len(g["inits"]) == B for g in groups))
    Vs = []
    for g in groups:
        Vs.append(
            e.fk([dict(s, body_pose=np.asarray(s["body_pose"], np.float32).reshape(63)) for s in g["inits"]])[
                0
            ].reshape(-1, 3)
        )
    allv = np.concatenate(Vs)
    (lo, hi) = (allv.min(0) - 0.6, allv.max(0) + 0.6)
    t0_ = time.perf_counter()
    all_ = scene_sdfs(
        [list(g["solids"]) for g in groups] + [g["sweep"] if g.get("sweep") else None for g in groups],
        e.floor,
        lo,
        hi,
        device=dev,
    )
    (sdfs, sweep_sdfs) = (all_[:P_], all_[P_:])
    tm["sdf_s"] = time.perf_counter() - t0_
    has_sweep = any((s_ is not None for s_ in sweep_sdfs))
    act_j = [16, 18, 20] + list(range(25, 40)) if e.side == "left" else [17, 19, 21] + list(range(40, 55))
    not_arm = ~torch.isin(dom, torch.tensor(act_j, device=dev))
    N = P_ * B
    ctxN = T(np.asarray(e.ctx, np.float32)[None]).expand(N, -1)
    prior.to(dev)
    (sgn, el) = (FLEX_SIGN[e.side], ELBOW_SLOT[e.side])
    wj = 21 if e.side == "right" else 20
    sole_ids = torch.as_tensor(e.sole["anchor_vertex_ids"], device=dev).long()
    sole_h = T(_GK.sole_floor_offsets(e, _GK.run_toes(e)))
    trunk = torch.as_tensor(np.isin(dom.cpu().numpy(), [0, 1, 2, 3, 4, 5, 6, 9]), device=dev)
    allinit = [s for g in groups for s in g["inits"]]
    st_ = lambda k: T(np.stack([np.asarray(s_[k], np.float32).reshape(-1) for s_ in allinit]))
    (go_all, tl_all) = (st_("global_orient"), st_("transl"))
    bp_all = st_("body_pose").reshape(N, 21, 3).clone()
    for i_s, s_ in enumerate(stands):
        bp_all[(Pg + i_s) * B : (Pg + i_s + 1) * B] = T(np.asarray(s_["body_pose"], np.float32).reshape(21, 3))[None]
    bp_all[:, TOE_SLOTS] = seed_toes
    prep = dict(
        model=e.model, betas=e.betas, left_hand_pose=st_("left_hand_pose"), right_hand_pose=st_("right_hand_pose")
    )
    G = Pg * B
    (go_g, tl_g, bp_g) = (x[:G].clone().requires_grad_(True) for x in (go_all, tl_all, bp_all))
    bp0_g = bp_all[:G].clone()
    if stands:
        (go_s0, bp_s) = (go_all[G:], bp_all[G:])
        yaw = torch.zeros(N - G, device=dev, requires_grad=True)
        tl_s = tl_all[G:].clone().requires_grad_(True)
        params = [go_g, tl_g, bp_g, yaw, tl_s]
    else:
        params = [go_g, tl_g, bp_g]
    wp_t = T(np.stack([np.asarray(g["wrist_p"], np.float32) for g in grasp])).repeat_interleave(B, 0)
    wR_t = T(np.stack([np.asarray(g["wrist_R"], np.float32) for g in grasp])).repeat_interleave(B, 0)
    rolls = [g.get("roll") for g in grasp]
    has_roll = any((r_ is not None and float(r_["hi"]) > float(r_["lo"]) for r_ in rolls))
    if has_roll:
        lo_r = T([math.radians(float(r_["lo"])) if r_ else 0.0 for r_ in rolls]).repeat_interleave(B, 0)
        hi_r = T([math.radians(float(r_["hi"])) if r_ else 0.0 for r_ in rolls]).repeat_interleave(B, 0)
        (mid_r, half_r) = ((lo_r + hi_r) / 2, (hi_r - lo_r) / 2)
        psi = torch.atanh(((0.0 - mid_r) / half_r.clamp_min(1e-06)).clamp(-0.999, 0.999)).requires_grad_(True)
        c_r = T(np.stack([np.asarray(r_["c"] if r_ else np.zeros(3), np.float32) for r_ in rolls])).repeat_interleave(
            B, 0
        )
        u_r = T(
            np.stack([np.asarray(r_["u"] if r_ else [1.0, 0.0, 0.0], np.float32) for r_ in rolls])
        ).repeat_interleave(B, 0)
        u_r = u_r / u_r.norm(dim=-1, keepdim=True)
        Ku = torch.zeros(G, 3, 3, device=dev)
        (Ku[:, 0, 1], Ku[:, 0, 2], Ku[:, 1, 2]) = (-u_r[:, 2], u_r[:, 1], -u_r[:, 0])
        Ku = Ku - Ku.transpose(-1, -2)
        idx_r = [int(r_["idx"]) if r_ else None for r_ in rolls]
        order_r = sorted([i for i in range(Pg) if idx_r[i] is not None], key=lambda i: idx_r[i])
        params.append(psi)
    idx_c = [g.get("idx") for g in grasp]
    if all((i_ is not None for i_ in idx_c)):
        order_c = sorted(range(Pg), key=lambda i: int(idx_c[i]))
    else:
        nm_ = [g["name"] for g in grasp]
        order_c = (
            [nm_.index("closed")]
            + [i for (i, n_) in enumerate(nm_) if n_ not in ("closed", "open")]
            + ([nm_.index("open")] if "open" in nm_ else [])
        )

    def roll_now():
        return mid_r + half_r * torch.tanh(psi)

    opt = torch.optim.Adam(params, lr=lr)
    d_t = T([float(g["d"]) for g in grasp for _ in range(B)] + [float(e.d_seed)] * (N - G))
    hp = [None] * N
    hp_anchor = [None] * N
    is_grasp = torch.arange(N, device=dev) < G

    def assemble():
        g_ = torch.cat([bp_g[:, :9], seed_toes[None].expand(G, -1, -1), bp_g[:, 11:]], 1)
        if not stands:
            return (go_g, tl_g, g_)
        z = torch.zeros_like(yaw)
        qy = torch.stack([z, torch.sin(yaw / 2), z, torch.cos(yaw / 2)], -1)
        go_s = quat_to_rotvec(quat_mul(qy, rotvec_to_quat(go_s0)))
        return (torch.cat([go_g, go_s]), torch.cat([tl_g, tl_s]), torch.cat([g_, bp_s]))

    def terms_ref(*, report=False):
        (go, tl, pose) = assemble()
        o = e.body_geometry(pose.reshape(N, 63), go, tl, prep, return_verts=True)
        (V, J) = (o.vertices, o.joints)
        go_z = quat_to_rotvec(quat_mul(qRX.expand(N, -1), rotvec_to_quat(go)))
        pj = J[:, 0]
        pel_z = torch.stack([pj[:, 0], -pj[:, 2], pj[:, 1] - e.floor - d_t], -1)
        t = {}
        (Jn, Gn) = nfk(go_z[:G], pose[:G], rotations=True)
        wn = Jn[:, wj] + pel_z[:G]
        (wp_e, wR_e) = (wp_t, wR_t)
        if has_roll:
            ph_ = roll_now()
            Rr_ = (
                torch.eye(3, device=dev)[None]
                + torch.sin(ph_)[:, None, None] * Ku
                + (1 - torch.cos(ph_))[:, None, None] * (Ku @ Ku)
            )
            wp_e = ((wp_t - c_r)[:, None, :] @ Rr_.transpose(-1, -2))[:, 0] + c_r
            wR_e = Rr_ @ wR_t
            t["roll"] = ph_.pow(2)
            st_r = torch.zeros(G, device=dev)
            for a_, b_ in zip(order_r[:-1], order_r[1:]):
                cap_ = math.radians(roll_step_deg) * max(1, idx_r[b_] - idx_r[a_])
                d_ = (ph_[b_ * B : (b_ + 1) * B] - ph_[a_ * B : (a_ + 1) * B]).abs()
                st_r[b_ * B : (b_ + 1) * B] = st_r[b_ * B : (b_ + 1) * B] + torch.relu(d_ - cap_).pow(2)
            t["roll_step"] = st_r
            with torch.no_grad():
                t["roll_deg"] = torch.rad2deg(ph_)
        else:
            t["roll"] = torch.zeros(G, device=dev)
            t["roll_step"] = torch.zeros(G, device=dev)
        t["wrist_cm"] = ((wn - wp_e) * 100).norm(dim=-1)
        t["wrist_rot"] = (Gn[:, wj] - wR_e).pow(2).sum((-1, -2))
        with torch.no_grad():
            tr = (Gn[:, wj].transpose(-1, -2) @ wR_e).diagonal(dim1=-2, dim2=-1).sum(-1)
            t["wrist_rot_deg"] = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
        keep = not_hand[None] & (V[..., 1] - e.floor >= 0.08)
        sd = torch.cat([sdfs[p](V[p * B : (p + 1) * B].reshape(-1, 3)).view(B, -1) for p in range(P_)])
        sd_k = torch.where(keep, sd, torch.full_like(sd, 1.0))
        with torch.no_grad():
            touch = (sd_k < contact_m) & trunk[None] & is_grasp[:, None]
        t["contact"] = touch
        t["scene"] = (torch.relu(margin - sd_k) * 100).pow(2).sum(-1) / 100
        if has_sweep:
            (sw_rows, swm_rows) = ([], [])
            for p, s_ in enumerate(sweep_sdfs):
                Vp = V[p * B : (p + 1) * B]
                if s_ is None:
                    sw_rows.append(torch.zeros(B, device=dev))
                    swm_rows.append(torch.zeros(B, device=dev))
                    continue
                d_ = s_(Vp.reshape(-1, 3)).view(B, -1)
                d_ = torch.where(not_arm[None] & (Vp[..., 1] - e.floor >= 0.08), d_, torch.full_like(d_, 1.0))
                sw_rows.append((torch.relu(margin - d_) * 100).pow(2).sum(-1) / 100)
                swm_rows.append((torch.relu(-d_).amax(-1) * 100).detach())
            t["sweep"] = torch.cat(sw_rows)
            t["sweep_max_cm"] = torch.cat(swm_rows)
        else:
            t["sweep"] = torch.zeros(N, device=dev)
        t["prior"] = prior.energy(go_z, pose.reshape(N, 63), pel_z[:, 2:3], ctxN)
        sole = V[:, sole_ids]
        t["floor"] = ((sole[..., 1] - e.floor - sole_h) * 100).pow(2).sum(-1)
        sv = sole.view(P_, B, -1, 3)
        dev_ = torch.zeros_like(sv)
        for grp in fg:
            ref_ = sv[grp].mean(0, keepdim=True)
            dev_[grp] = sv[grp] - ref_
        t["feet_cm"] = (dev_ * 100).norm(dim=-1).amax(-1).reshape(N)
        t["feet"] = (dev_ * 100).pow(2).sum((-1, -2)).reshape(N)
        st_ = torch.zeros(P_, B, device=dev)
        if len(fg) == 2:
            mg = [sv[grp].mean((0, 2)) for grp in fg]
            d_cm = (mg[1] - mg[0])[:, [0, 2]].norm(dim=-1) * 100
            st_[fg[1]] = d_cm[None].expand(len(fg[1]), B)
            t["step_cm"] = st_.reshape(N).detach()
            t["step"] = (torch.relu(st_ - step_free_cm).pow(2) / len(fg[1])).reshape(N)
        else:
            t["step"] = torch.zeros(N, device=dev)
        c = com_of(J[:, :22])
        bal = []
        for k in range(N):
            if hp[k] is None:
                bal.append(torch.zeros((), device=dev))
            else:
                hpt = T(hp[k])
                ck = c[k, [0, 2]]
                if hp_anchor[k] is not None:
                    ck = ck - sole[k][:, [0, 2]].mean(0) + hp_anchor[k]
                bal.append(torch.relu((hpt[:, :2] @ ck + hpt[:, 2]).max()) * 100)
        t["balance_cm"] = torch.stack(bal)
        t["hyper"] = torch.relu(-sgn * pose[:G, el, 1] - math.radians(5.0)).pow(2)
        if w_effort > 0:
            (t["effort"], tau_) = standing_effort(J)
            with torch.no_grad():
                t["effort_knee_nm"] = torch.maximum(tau_["knee_l"], tau_["knee_r"])
                t["effort_hip_nm"] = tau_["hip"]
                t["effort_lumbar_nm"] = tau_["lumbar"]
        else:
            t["effort"] = torch.zeros(N, device=dev)
        if w_cont > 0 and Pg > 1:
            ct_ = torch.zeros(G, device=dev)
            for a_, b_ in zip(order_c[:-1], order_c[1:]):
                (ra_, rb_) = (slice(a_ * B, (a_ + 1) * B), slice(b_ * B, (b_ + 1) * B))
                ct_[rb_] = (
                    ct_[rb_]
                    + (pose[rb_][:, CONT_SLOTS] - pose[ra_][:, CONT_SLOTS]).pow(2).sum((-1, -2))
                    + (go[rb_] - go[ra_]).pow(2).sum(-1)
                    + cont_height * ((J[rb_, 0, 1] - J[ra_, 0, 1]) / 0.2).pow(2)
                    + cont_pelvis
                    * (
                        (
                            J[rb_, 0][:, [0, 2]]
                            - 0.5 * (J[rb_, 7] + J[rb_, 8])[:, [0, 2]]
                            - (J[ra_, 0][:, [0, 2]] - 0.5 * (J[ra_, 7] + J[ra_, 8])[:, [0, 2]])
                        )
                        / 0.2
                    )
                    .pow(2)
                    .sum(-1)
                )
            t["cont"] = ct_
        else:
            t["cont"] = torch.zeros(G, device=dev)
        if w_wpeople > 0:
            import fulldexart.body_motion.wrist_posture as WP_

            t["wrist_people"] = WP_.energy_t(pose[:G, wj - 1], e.side)
        else:
            t["wrist_people"] = torch.zeros(G, device=dev)
        if w_drop > 0 and N > G:
            h_st_ = J[G : G + B, 0, 1].detach()
            t["drop"] = (torch.relu(h_st_[None] - J[:G, 0, 1].reshape(Pg, B)) / 0.2).pow(2).reshape(G)
        else:
            t["drop"] = torch.zeros(G, device=dev)
        if w_wrist_comfort > 0 and w_axes is not None:
            import fulldexart.body_motion.wrist_comfort as WC

            exc_c = WC.comfort_excess(pose[:G, wj - 1], e.side, w_axes)
            t["wrist_comfort"] = exc_c.pow(2)
            with torch.no_grad():
                t["wrist_comfort_deg"] = torch.rad2deg(exc_c)
        else:
            t["wrist_comfort"] = torch.zeros(G, device=dev)
        if wrist_excess is not None:
            exc = wrist_excess(pose[:G, wj - 1], e.side, w_axes, 0.0)
            t["wrist_rom"] = exc.pow(2)
            with torch.no_grad():
                t["wrist_rom_deg"] = torch.rad2deg(exc)
        else:
            t["wrist_rom"] = torch.zeros(G, device=dev)
        if w_hang > 0:
            mask_ = torch.ones(21, device=dev)
            mask_[free_slots] = 0.0
            t["dev"] = ((pose[:G] - bp0_g).pow(2) * mask_[None, :, None]).sum((-1, -2))
            down_ = torch.tensor([0.0, -1.0, 0.0], device=dev)
            ua = J[:G, free_j[1]] - J[:G, free_j[0]]
            fa = J[:G, free_j[2]] - J[:G, free_j[1]]
            t["hang"] = (
                1 - ua / ua.norm(dim=-1, keepdim=True) @ down_ + (1 - fa / fa.norm(dim=-1, keepdim=True) @ down_)
            )
        else:
            t["dev"] = (pose[:G] - bp0_g).pow(2).sum((-1, -2))
            t["hang"] = torch.zeros(G, device=dev)
        if sc_self is not None:
            dp_ = sc_self.penetration_depths(V[:G])[:, self_keep] * 100
            t["self"] = dp_.topk(min(8, dp_.shape[-1]), dim=-1).values.pow(2).mean(-1).sum(-1)
            with torch.no_grad():
                t["self_cm"] = dp_.amax((-1, -2))
        else:
            t["self"] = torch.zeros(G, device=dev)
        if w_lean > 0:
            upv = J[:G, 12] - J[:G, 0]
            upv = upv / upv.norm(dim=-1, keepdim=True)
            lt = J[:G, 1] - J[:G, 2]
            lt = torch.stack([lt[:, 0], torch.zeros_like(lt[:, 0]), lt[:, 2]], -1)
            lt = lt / lt.norm(dim=-1, keepdim=True)
            side_ = torch.rad2deg(torch.atan2((upv * lt).sum(-1), upv[:, 1]))
            t["lean"] = torch.relu(side_.abs() - lean_free_deg).pow(2)
            with torch.no_grad():
                t["lean_side_deg"] = side_.abs()
        else:
            t["lean"] = torch.zeros(G, device=dev)
        if w_twist > 0:
            tw_ = spine_twist_deg(pose[:G])
            t["twist"] = torch.relu(tw_.abs() - float(twist_free_deg)).pow(2)
            with torch.no_grad():
                t["twist_deg"] = tw_.abs()
        if w_stack > 0:
            lr_s = J[:G, 1] - J[:G, 2]
            fw_s = torch.stack([-lr_s[:, 2], torch.zeros_like(lr_s[:, 0]), lr_s[:, 0]], -1)
            fw_s = fw_s / fw_s.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            ah_s = ((J[:G, 0] - 0.5 * (J[:G, 7] + J[:G, 8])) * fw_s).sum(-1) * 100.0
            up_s = J[:G, 12] - J[:G, 0]
            ln_s = torch.rad2deg(torch.atan2((up_s * fw_s).sum(-1), up_s[:, 1]))
            t["stack"] = torch.relu(-ln_s - 2.0).pow(2)
            t["stack"] = t["stack"] + torch.relu(-12.0 - ah_s).pow(2)
            with torch.no_grad():
                t["stack_ahead_cm"] = ah_s
                t["stack_lean_deg"] = ln_s
        else:
            t["stack"] = torch.zeros(G, device=dev)
        if w_reach > 0:
            hz_ = (J[:G, wj] - J[:G, 0])[:, [0, 2]].norm(dim=-1)
            t["reach"] = (torch.relu(hz_ - reach_max) * 100).pow(2)
            with torch.no_grad():
                t["reach_m"] = hz_
        else:
            t["reach"] = torch.zeros(G, device=dev)
        if w_ext > 0:
            (sh_j, el_j) = (17, 19) if e.side == "right" else (16, 18)
            Ls_ = (J[:G, el_j] - J[:G, sh_j]).norm(dim=-1) + (J[:G, wj] - J[:G, el_j]).norm(dim=-1)
            ext_ = (J[:G, wj] - J[:G, sh_j]).norm(dim=-1) / Ls_
            t["ext"] = (torch.relu(ext_ - ext_max) * 100).pow(2)
            with torch.no_grad():
                t["ext_ratio"] = ext_
        else:
            t["ext"] = torch.zeros(G, device=dev)
        if w_apeople > 0:
            import fulldexart.body_motion.wrist_posture as WP_

            (sh_a, el_a) = (17, 19) if e.side == "right" else (16, 18)
            t["arm_people"] = WP_.arm_energy_t(J[:G, sh_a], J[:G, el_a], J[:G, wj])
        else:
            t["arm_people"] = torch.zeros(G, device=dev)
        if face is not None and w_face > 0:
            lr_ = J[:, 1] - J[:, 2]
            fw_ = torch.stack([-lr_[:, 2], torch.zeros_like(lr_[:, 0]), lr_[:, 0]], -1)
            fw_ = fw_ / fw_.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            if isinstance(face, dict):
                fpt_ = (
                    T(np.stack([np.asarray(g_["face_point"], np.float32) for g_ in groups])).repeat_interleave(B, 0)
                    if face.get("per_pose")
                    else T(face["point"])
                )
                d_ = (fpt_ - J[:, 0]) * T([1.0, 0.0, 1.0])
                d_ = d_ / d_.norm(dim=-1, keepdim=True).clamp_min(1e-06)
                ang_ = torch.rad2deg(torch.arccos((fw_ * d_).sum(-1).clamp(-0.999999, 0.999999)))
            else:
                fc_ = T(np.asarray(face, np.float32))
                fc_ = fc_ / fc_.norm().clamp_min(1e-06)
                ang_ = torch.rad2deg(torch.arccos((fw_ @ fc_).clamp(-0.999999, 0.999999)))
            t["face"] = torch.relu(ang_ - face_free_deg).pow(2)
            with torch.no_grad():
                t["face_deg"] = ang_
        else:
            t["face"] = torch.zeros(N, device=dev)
        if centre is not None and w_centre > 0:
            off_ = (J[:, 0] - T(centre["point"])) @ T(centre["lat"])
            (lo_c, hi_c) = (float(centre["band"][0]), float(centre["band"][1]))
            t["centre"] = ((torch.relu(lo_c - off_) + torch.relu(off_ - hi_c)) * 100).pow(2)
            with torch.no_grad():
                t["centre_offset_cm"] = off_ * 100
        else:
            t["centre"] = torch.zeros(N, device=dev)
        if report:
            return t, V, J, sole, sd_k
        return (t, V, J, sole)

    lean = _LeanSMPLX(
        e.model, e.betas, prep["left_hand_pose"], prep["right_hand_pose"], ordered=e.deterministic
    )
    penergy = _PriorEnergy(prior, dev)
    LI = lambda x_: torch.as_tensor(list(x_), dtype=torch.long, device=dev)
    idx02 = LI([0, 2])
    fg_t = [LI(grp) for grp in fg]
    cont_t = LI(CONT_SLOTS)
    hang_mask = None
    if w_hang > 0:
        hang_mask = torch.ones(21, device=dev)
        hang_mask[free_slots] = 0.0
    down_c = torch.tensor([0.0, -1.0, 0.0], device=dev)
    fc_c = None
    fp_c = xz_c = None
    if face is not None and w_face > 0:
        if isinstance(face, dict):
            fp_c = (
                T(np.stack([np.asarray(g_["face_point"], np.float32) for g_ in groups])).repeat_interleave(B, 0)
                if face.get("per_pose")
                else T(face["point"])
            )
            xz_c = T([1.0, 0.0, 1.0])
        else:
            fc_c = T(np.asarray(face, np.float32))
            fc_c = fc_c / fc_c.norm().clamp_min(1e-06)
    cpt_c = clat_c = None
    if centre is not None and w_centre > 0:
        (cpt_c, clat_c) = (T(centre["point"]), T(centre["lat"]))
    eye3 = torch.eye(3, device=dev)
    hpb = {"K": 0, "buf": None, "anc": torch.zeros(N, 2, device=dev)}

    def hp_upload():
        Ks = [len(h_) for h_ in hp if h_ is not None]
        Kmax = max(Ks) if Ks else 0
        if hpb["buf"] is None or Kmax > hpb["K"]:
            Kp = max(16, int(math.ceil(max(Kmax, 1) / 8.0) * 8))
            hpb["K"] = Kp
            hpb["buf"] = torch.zeros(N, Kp, 3, device=dev)
        Kp = hpb["K"]
        host = np.zeros((N, Kp, 3), np.float32)
        host[:, :, 2] = -1e30
        for k in range(N):
            if hp[k] is not None:
                host[k, : len(hp[k])] = np.asarray(hp[k], np.float32)
        hpb["buf"].copy_(torch.from_numpy(host))
        if hp_anchor[0] is not None:
            torch.stack(hp_anchor, out=hpb["anc"])
        return Kp

    rs = {"self": torch.zeros((), device=dev), "scene": torch.zeros((), device=dev)}

    def terms_fast():
        (go, tl, pose) = assemble()
        o = lean(pose.reshape(N, 63), go, tl)
        (V, J) = (o.vertices, o.joints)
        go_z = quat_to_rotvec(quat_mul(qRX.expand(N, -1), rotvec_to_quat(go)))
        pj = J[:, 0]
        pel_z = torch.stack([pj[:, 0], -pj[:, 2], pj[:, 1] - e.floor - d_t], -1)
        t = {}
        (Jn, Gn) = nfk(go_z[:G], pose[:G], rotations=True)
        wn = Jn[:, wj] + pel_z[:G]
        (wp_e, wR_e) = (wp_t, wR_t)
        if has_roll:
            ph_ = roll_now()
            Rr_ = eye3[None] + torch.sin(ph_)[:, None, None] * Ku + (1 - torch.cos(ph_))[:, None, None] * (Ku @ Ku)
            wp_e = ((wp_t - c_r)[:, None, :] @ Rr_.transpose(-1, -2))[:, 0] + c_r
            wR_e = Rr_ @ wR_t
            t["roll"] = ph_.pow(2)
            st_r = torch.zeros(G, device=dev)
            for a_, b_ in zip(order_r[:-1], order_r[1:]):
                cap_ = math.radians(roll_step_deg) * max(1, idx_r[b_] - idx_r[a_])
                d_ = (ph_[b_ * B : (b_ + 1) * B] - ph_[a_ * B : (a_ + 1) * B]).abs()
                st_r[b_ * B : (b_ + 1) * B] = st_r[b_ * B : (b_ + 1) * B] + torch.relu(d_ - cap_).pow(2)
            t["roll_step"] = st_r
            with torch.no_grad():
                t["roll_deg"] = torch.rad2deg(ph_)
        else:
            t["roll"] = torch.zeros(G, device=dev)
            t["roll_step"] = torch.zeros(G, device=dev)
        t["wrist_cm"] = ((wn - wp_e) * 100).norm(dim=-1)
        t["wrist_rot"] = (Gn[:, wj] - wR_e).pow(2).sum((-1, -2))
        with torch.no_grad():
            tr = (Gn[:, wj].transpose(-1, -2) @ wR_e).diagonal(dim1=-2, dim2=-1).sum(-1)
            t["wrist_rot_deg"] = torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
        keep = not_hand[None] & (V[..., 1] - e.floor >= 0.08)
        # A single split joins gradients once, avoiding a full-body zero
        # buffer per pose in the backward pass of independent slices.
        by_pose = V.split(B)
        sd = torch.cat([sdfs[p](by_pose[p].reshape(-1, 3)).view(B, -1) for p in range(P_)])
        sd_k = torch.where(keep, sd, torch.full_like(sd, 1.0))
        with torch.no_grad():
            touch = (sd_k < contact_m) & trunk[None] & is_grasp[:, None]
        t["contact"] = touch
        t["scene"] = (torch.relu(margin - sd_k) * 100).pow(2).sum(-1) / 100
        if has_sweep:
            (sw_rows, swm_rows) = ([], [])
            sweep_poses = V.split(B)
            for p, s_ in enumerate(sweep_sdfs):
                Vp = sweep_poses[p]
                if s_ is None:
                    sw_rows.append(torch.zeros(B, device=dev))
                    swm_rows.append(torch.zeros(B, device=dev))
                    continue
                d_ = s_(Vp.reshape(-1, 3)).view(B, -1)
                d_ = torch.where(not_arm[None] & (Vp[..., 1] - e.floor >= 0.08), d_, torch.full_like(d_, 1.0))
                sw_rows.append((torch.relu(margin - d_) * 100).pow(2).sum(-1) / 100)
                swm_rows.append((torch.relu(-d_).amax(-1) * 100).detach())
            t["sweep"] = torch.cat(sw_rows)
            t["sweep_max_cm"] = torch.cat(swm_rows)
        else:
            t["sweep"] = torch.zeros(N, device=dev)
        t["prior"] = penergy.energy(go_z, pose.reshape(N, 63), pel_z[:, 2:3], ctxN)
        sole = V[:, sole_ids]
        t["floor"] = ((sole[..., 1] - e.floor - sole_h) * 100).pow(2).sum(-1)
        sv = sole.view(P_, B, -1, 3)
        dev_ = torch.zeros_like(sv)
        for gt_ in fg_t:
            ref_ = sv[gt_].mean(0, keepdim=True)
            dev_[gt_] = sv[gt_] - ref_
        t["feet_cm"] = (dev_ * 100).norm(dim=-1).amax(-1).reshape(N)
        t["feet"] = (dev_ * 100).pow(2).sum((-1, -2)).reshape(N)
        st_ = torch.zeros(P_, B, device=dev)
        if len(fg) == 2:
            mg = [sv[gt_].mean((0, 2)) for gt_ in fg_t]
            d_cm = (mg[1] - mg[0])[:, idx02].norm(dim=-1) * 100
            st_[fg_t[1]] = d_cm[None].expand(len(fg[1]), B)
            t["step_cm"] = st_.reshape(N).detach()
            t["step"] = (torch.relu(st_ - step_free_cm).pow(2) / len(fg[1])).reshape(N)
        else:
            t["step"] = torch.zeros(N, device=dev)
        c = com_of(J[:, :22])
        # hp_upload pads absent halfplanes with a large negative offset.
        # One batched product replaces a matvec and backward pass per pose.
        buf, anc = hpb["buf"], hpb["anc"]
        ck = c[:, idx02]
        if feet_relative_balance:
            ck = ck - sole[:, :, idx02].mean(1) + anc
        distances = torch.bmm(buf[:, :, :2], ck.unsqueeze(-1)).squeeze(-1) + buf[:, :, 2]
        t["balance_cm"] = torch.relu(distances.amax(1)) * 100
        t["hyper"] = torch.relu(-sgn * pose[:G, el, 1] - math.radians(5.0)).pow(2)
        if w_effort > 0:
            (t["effort"], tau_) = standing_effort(J)
            with torch.no_grad():
                t["effort_knee_nm"] = torch.maximum(tau_["knee_l"], tau_["knee_r"])
                t["effort_hip_nm"] = tau_["hip"]
                t["effort_lumbar_nm"] = tau_["lumbar"]
        else:
            t["effort"] = torch.zeros(N, device=dev)
        if w_cont > 0 and Pg > 1:
            ct_ = torch.zeros(G, device=dev)
            for a_, b_ in zip(order_c[:-1], order_c[1:]):
                (ra_, rb_) = (slice(a_ * B, (a_ + 1) * B), slice(b_ * B, (b_ + 1) * B))
                ct_[rb_] = (
                    ct_[rb_]
                    + (pose[rb_][:, cont_t] - pose[ra_][:, cont_t]).pow(2).sum((-1, -2))
                    + (go[rb_] - go[ra_]).pow(2).sum(-1)
                    + cont_height * ((J[rb_, 0, 1] - J[ra_, 0, 1]) / 0.2).pow(2)
                    + cont_pelvis
                    * (
                        (
                            J[rb_, 0][:, idx02]
                            - 0.5 * (J[rb_, 7] + J[rb_, 8])[:, idx02]
                            - (J[ra_, 0][:, idx02] - 0.5 * (J[ra_, 7] + J[ra_, 8])[:, idx02])
                        )
                        / 0.2
                    )
                    .pow(2)
                    .sum(-1)
                )
            t["cont"] = ct_
        else:
            t["cont"] = torch.zeros(G, device=dev)
        if w_wpeople > 0:
            import fulldexart.body_motion.wrist_posture as WP_

            t["wrist_people"] = WP_.energy_t(pose[:G, wj - 1], e.side)
        else:
            t["wrist_people"] = torch.zeros(G, device=dev)
        if w_drop > 0 and N > G:
            h_st_ = J[G : G + B, 0, 1].detach()
            t["drop"] = (torch.relu(h_st_[None] - J[:G, 0, 1].reshape(Pg, B)) / 0.2).pow(2).reshape(G)
        else:
            t["drop"] = torch.zeros(G, device=dev)
        if w_wrist_comfort > 0 and w_axes is not None:
            import fulldexart.body_motion.wrist_comfort as WC

            exc_c = WC.comfort_excess(pose[:G, wj - 1], e.side, w_axes)
            t["wrist_comfort"] = exc_c.pow(2)
            with torch.no_grad():
                t["wrist_comfort_deg"] = torch.rad2deg(exc_c)
        else:
            t["wrist_comfort"] = torch.zeros(G, device=dev)
        if wrist_excess is not None:
            exc = wrist_excess(pose[:G, wj - 1], e.side, w_axes, 0.0)
            t["wrist_rom"] = exc.pow(2)
            with torch.no_grad():
                t["wrist_rom_deg"] = torch.rad2deg(exc)
        else:
            t["wrist_rom"] = torch.zeros(G, device=dev)
        if w_hang > 0:
            t["dev"] = ((pose[:G] - bp0_g).pow(2) * hang_mask[None, :, None]).sum((-1, -2))
            ua = J[:G, free_j[1]] - J[:G, free_j[0]]
            fa = J[:G, free_j[2]] - J[:G, free_j[1]]
            t["hang"] = (
                1 - ua / ua.norm(dim=-1, keepdim=True) @ down_c + (1 - fa / fa.norm(dim=-1, keepdim=True) @ down_c)
            )
        else:
            t["dev"] = (pose[:G] - bp0_g).pow(2).sum((-1, -2))
            t["hang"] = torch.zeros(G, device=dev)
        if sc_self is not None:
            dp_ = sc_self.penetration_depths(V[:G], self_keep) * 100
            t["self"] = dp_.topk(min(8, dp_.shape[-1]), dim=-1).values.pow(2).mean(-1).sum(-1)
            with torch.no_grad():
                t["self_cm"] = dp_.amax((-1, -2))
        else:
            t["self"] = torch.zeros(G, device=dev)
        if w_lean > 0:
            upv = J[:G, 12] - J[:G, 0]
            upv = upv / upv.norm(dim=-1, keepdim=True)
            lt = J[:G, 1] - J[:G, 2]
            lt = torch.stack([lt[:, 0], torch.zeros_like(lt[:, 0]), lt[:, 2]], -1)
            lt = lt / lt.norm(dim=-1, keepdim=True)
            side_ = torch.rad2deg(torch.atan2((upv * lt).sum(-1), upv[:, 1]))
            t["lean"] = torch.relu(side_.abs() - lean_free_deg).pow(2)
            with torch.no_grad():
                t["lean_side_deg"] = side_.abs()
        else:
            t["lean"] = torch.zeros(G, device=dev)
        if w_twist > 0:
            tw_ = spine_twist_deg(pose[:G])
            t["twist"] = torch.relu(tw_.abs() - float(twist_free_deg)).pow(2)
            with torch.no_grad():
                t["twist_deg"] = tw_.abs()
        if w_stack > 0:
            lr_s = J[:G, 1] - J[:G, 2]
            fw_s = torch.stack([-lr_s[:, 2], torch.zeros_like(lr_s[:, 0]), lr_s[:, 0]], -1)
            fw_s = fw_s / fw_s.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            ah_s = ((J[:G, 0] - 0.5 * (J[:G, 7] + J[:G, 8])) * fw_s).sum(-1) * 100.0
            up_s = J[:G, 12] - J[:G, 0]
            ln_s = torch.rad2deg(torch.atan2((up_s * fw_s).sum(-1), up_s[:, 1]))
            t["stack"] = torch.relu(-ln_s - 2.0).pow(2)
            t["stack"] = t["stack"] + torch.relu(-12.0 - ah_s).pow(2)
            with torch.no_grad():
                t["stack_ahead_cm"] = ah_s
                t["stack_lean_deg"] = ln_s
        else:
            t["stack"] = torch.zeros(G, device=dev)
        if w_reach > 0:
            hz_ = (J[:G, wj] - J[:G, 0])[:, idx02].norm(dim=-1)
            t["reach"] = (torch.relu(hz_ - reach_max) * 100).pow(2)
            with torch.no_grad():
                t["reach_m"] = hz_
        else:
            t["reach"] = torch.zeros(G, device=dev)
        if w_ext > 0:
            (sh_j, el_j) = (17, 19) if e.side == "right" else (16, 18)
            Ls_ = (J[:G, el_j] - J[:G, sh_j]).norm(dim=-1) + (J[:G, wj] - J[:G, el_j]).norm(dim=-1)
            ext_ = (J[:G, wj] - J[:G, sh_j]).norm(dim=-1) / Ls_
            t["ext"] = (torch.relu(ext_ - ext_max) * 100).pow(2)
            with torch.no_grad():
                t["ext_ratio"] = ext_
        else:
            t["ext"] = torch.zeros(G, device=dev)
        if w_apeople > 0:
            import fulldexart.body_motion.wrist_posture as WP_

            (sh_a, el_a) = (17, 19) if e.side == "right" else (16, 18)
            t["arm_people"] = WP_.arm_energy_t(J[:G, sh_a], J[:G, el_a], J[:G, wj])
        else:
            t["arm_people"] = torch.zeros(G, device=dev)
        if fc_c is not None or fp_c is not None:
            lr_ = J[:, 1] - J[:, 2]
            fw_ = torch.stack([-lr_[:, 2], torch.zeros_like(lr_[:, 0]), lr_[:, 0]], -1)
            fw_ = fw_ / fw_.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            if fp_c is not None:
                d_ = (fp_c - J[:, 0]) * xz_c
                d_ = d_ / d_.norm(dim=-1, keepdim=True).clamp_min(1e-06)
                ang_ = torch.rad2deg(torch.arccos((fw_ * d_).sum(-1).clamp(-0.999999, 0.999999)))
            else:
                ang_ = torch.rad2deg(torch.arccos((fw_ @ fc_c).clamp(-0.999999, 0.999999)))
            t["face"] = torch.relu(ang_ - face_free_deg).pow(2)
            with torch.no_grad():
                t["face_deg"] = ang_
        else:
            t["face"] = torch.zeros(N, device=dev)
        if cpt_c is not None:
            off_ = (J[:, 0] - cpt_c) @ clat_c
            (lo_c, hi_c) = (float(centre["band"][0]), float(centre["band"][1]))
            t["centre"] = ((torch.relu(lo_c - off_) + torch.relu(off_ - hi_c)) * 100).pow(2)
            with torch.no_grad():
                t["centre_offset_cm"] = off_ * 100
        else:
            t["centre"] = torch.zeros(N, device=dev)
        return (t, V, J, sole)

    def pad(x):
        return torch.cat([x, torch.zeros(N - G, device=dev)]) if N > G else x

    def objective_rows(t, ramp, w_dev):
        return (
            pad(
                w_wrist * t["wrist_cm"].pow(2)
                + w_wrist_rot * t["wrist_rot"]
                + w_hyper * t["hyper"]
                + w_dev * t["dev"]
                + w_prior * t["prior"][:G]
                + w_wrist_rom * t["wrist_rom"]
                + ramp * w_self * t["self"]
                + w_hang * t["hang"]
                + w_lean * t["lean"]
                + (w_twist * t["twist"] if w_twist > 0 else 0.0)
                + w_stack * t["stack"]
                + w_reach * t["reach"]
                + w_ext * t["ext"]
                + w_wrist_comfort * t["wrist_comfort"]
                + w_roll * t["roll"]
                + 1000.0 * t["roll_step"]
                + w_cont * t["cont"]
                + w_wpeople * t["wrist_people"]
                + w_apeople * t["arm_people"]
                + w_drop * t["drop"]
            )
            + ramp * w_scene * (t["scene"] + t["sweep"])
            + w_floor * t["floor"]
            + w_balance * t["balance_cm"].pow(2)
            + w_feet * t["feet"]
            + w_centre * t["centre"]
            + w_face * t["face"]
            + w_step * t["step"]
            + w_effort * t["effort"]
        )

    def objective_rows_fast(t, w_dev):
        return (
            pad(
                w_wrist * t["wrist_cm"].pow(2)
                + w_wrist_rot * t["wrist_rot"]
                + w_hyper * t["hyper"]
                + w_dev * t["dev"]
                + w_prior * t["prior"][:G]
                + w_wrist_rom * t["wrist_rom"]
                + rs["self"] * t["self"]
                + w_hang * t["hang"]
                + w_lean * t["lean"]
                + (w_twist * t["twist"] if w_twist > 0 else 0.0)
                + w_stack * t["stack"]
                + w_reach * t["reach"]
                + w_ext * t["ext"]
                + w_wrist_comfort * t["wrist_comfort"]
                + w_roll * t["roll"]
                + 1000.0 * t["roll_step"]
                + w_cont * t["cont"]
                + w_wpeople * t["wrist_people"]
                + w_apeople * t["arm_people"]
                + w_drop * t["drop"]
            )
            + rs["scene"] * (t["scene"] + t["sweep"])
            + w_floor * t["floor"]
            + w_balance * t["balance_cm"].pow(2)
            + w_feet * t["feet"]
            + w_centre * t["centre"]
            + w_face * t["face"]
            + w_step * t["step"]
            + w_effort * t["effort"]
        )

    def set_ramp(ramp):
        rs["self"].fill_(ramp * w_self)
        rs["scene"].fill_(ramp * w_scene)

    def rebuild_polygons(t, V, sole):
        sole_xz = sole.detach()[:, :, idx02]
        sole_h = sole_xz.cpu().numpy()
        anchors = sole_xz.mean(1).unbind() if feet_relative_balance else [None] * N
        # Only contacting vertices enter the hull. Boolean indexing preserves
        # pose and vertex order without copying a full body for each hit.
        contacts = None
        if contact_support:
            con = t["contact"]
            counts = con.sum(1).cpu().numpy()
            if counts.any():
                packed = V.detach()[con][:, idx02].cpu().numpy()
                contacts = np.split(packed, counts.cumsum()[:-1])
        for k in range(N):
            sxz = sole_h[k]
            if contacts is not None and len(contacts[k]):
                sxz = np.concatenate([sxz, contacts[k]])
            try:
                hp[k] = support_halfplanes(sxz)
            except Exception:
                hp[k] = None
            hp_anchor[k] = anchors[k]

    def rebuild_polygons_ref(t, V, sole):
        for k in range(N):
            sxz = sole[k][:, [0, 2]].detach().cpu().numpy()
            if contact_support and bool(t["contact"][k].any()):
                sxz = np.concatenate([sxz, V[k][t["contact"][k]][:, [0, 2]].detach().cpu().numpy()])
            try:
                hp[k] = support_halfplanes(sxz)
            except Exception:
                hp[k] = None
            hp_anchor[k] = sole[k][:, [0, 2]].mean(0).detach() if feet_relative_balance else None

    tm["setup_s"] = time.perf_counter() - t_start

    def compare(tag, ramp0):
        with torch.no_grad():
            (tr_, Vr, Jr, sr) = terms_ref()
            (tf_, Vf, Jf, sf) = terms_fast()
            set_ramp(ramp0)
            (rows_r, rows_f) = (objective_rows(tr_, ramp0, w_init), objective_rows_fast(tf_, w_init))
        bad = [k_ for k_ in tr_ if k_ not in tf_ or not _same(tr_[k_], tf_[k_])] + [k_ for k_ in tf_ if k_ not in tr_]
        if not _same(rows_r, rows_f):
            bad.append("objective rows")
        if not _same(Vr, Vf):
            bad.append("vertices")
        if not _same(Jr[:, :55], Jf[:, :55]):
            bad.append("joints")
        if not _same(sr, sf):
            bad.append("soles")
        if bad:
            raise _Fallback(f"stand-in check ({tag}) differs from the original in {bad}")
        return (tr_, Vr, sr)

    t_chk = time.perf_counter()
    hp_upload()
    (t0c, V0c, s0c) = compare("no support polygons", min(1.0, 1.0 / (0.3 * steps)))
    rebuild_polygons_ref(t0c, V0c, s0c)
    hp_ref_ = [None if h_ is None else h_.copy() for h_ in hp]
    an_ref_ = [None if a_ is None else a_.clone() for a_ in hp_anchor]
    rebuild_polygons(t0c, V0c, s0c)
    if any(
        (
            (a_ is None) != (b_ is None) or (a_ is not None and (not np.array_equal(a_, b_)))
            for (a_, b_) in zip(hp_ref_, hp)
        )
    ) or any(
        (
            (a_ is None) != (b_ is None) or (a_ is not None and (not torch.equal(a_, b_)))
            for (a_, b_) in zip(an_ref_, hp_anchor)
        )
    ):
        raise _Fallback("support polygon rebuild differs from the original")
    hp_upload()
    compare("with support polygons", 0.5)
    for k in range(N):
        hp[k] = None
        hp_anchor[k] = None
    tm["check_s"] = time.perf_counter() - t_chk
    gst = {"key": None, "graph": None, "out": None, "captures": 0, "replays": 0, "eager": 0, "capture_s": 0.0}

    def fwd_bwd():
        (t, V, J, sole) = terms_fast()
        per_row = objective_rows_fast(t, w_init)
        loss = per_row.sum()
        loss.backward()
        return dict(
            t={k_: v_.detach() for (k_, v_) in t.items()},
            V=V.detach(),
            J=J.detach(),
            sole=sole.detach(),
            per_row=per_row.detach(),
        )

    def capture(key):
        tc_ = time.perf_counter()
        gst["graph"] = gst["out"] = None
        torch.cuda.synchronize()
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for p_ in params:
                p_.grad = None
            ref_out = fwd_bwd()
            ref = dict(
                t={k_: v_.detach().clone() for (k_, v_) in ref_out["t"].items()},
                per_row=ref_out["per_row"].detach().clone(),
                V=ref_out["V"].detach().clone(),
                sole=ref_out["sole"].detach().clone(),
            )
        torch.cuda.current_stream(dev).wait_stream(s)
        del ref_out
        for p_ in params:
            p_.grad = None
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fwd_bwd()
        g.replay()
        torch.cuda.synchronize()
        bad = [k_ for k_ in ref["t"] if not _same(ref["t"][k_], out["t"][k_].detach())]
        if (
            not _same(ref["per_row"], out["per_row"].detach())
            or not _same(ref["V"], out["V"].detach())
            or (not _same(ref["sole"], out["sole"].detach()))
        ):
            bad.append("rows / vertices / soles")
        if bad:
            raise _Fallback(f"graph replay differs from its eager run in {bad}")
        gst.update(key=key, graph=g, out=out)
        gst["captures"] += 1
        gst["capture_s"] += time.perf_counter() - tc_

    hist = []
    rows_b = torch.arange(N, device=dev) % B
    best_tot = torch.full((B,), float("inf"), device=dev)
    best_par = [p_.detach().clone() for p_ in params]
    row_sel = [torch.arange(p_.shape[0], device=dev) % B for p_ in params]
    t_best = int(0.3 * steps)
    imp_log = torch.zeros(max(steps - t_best, 1), B, dtype=torch.bool, device=dev) if keep_best else None
    t_loop = time.perf_counter()
    use_graph = True
    key = hp_upload()
    if phase is not None:
        phase["loop"] = True
    for it in range(steps):
        ramp = min(1.0, (it + 1) / (0.3 * steps))
        set_ramp(ramp)
        if use_graph and it > 0:
            if gst["key"] != key:
                try:
                    capture(key)
                except _Fallback:
                    raise
                except Exception as exc:
                    print(
                        f"not computed: the compiled graph of a solver step (its steps run uncompiled: slower, same result) ({type(exc).__name__}: {exc})",
                        flush=True,
                    )
                    use_graph = False
                    gst["graph"] = gst["out"] = None
                    for p_ in params:
                        p_.grad = None
                    torch.cuda.synchronize()
            if use_graph:
                gst["graph"].replay()
                out = gst["out"]
                gst["replays"] += 1
        if not use_graph or it == 0:
            for p_ in params:
                p_.grad = None
            out = fwd_bwd()
            gst["eager"] += 1
        (t, V, J, sole, per_row) = (out["t"], out["V"], out["J"], out["sole"], out["per_row"])
        if it % 25 == 0:
            rebuild_polygons(t, V, sole)
            key = hp_upload()
        if trace is not None and (it % 25 == 0 or it == steps - 1):
            with torch.no_grad():
                trace(
                    it,
                    J[:, :22].detach().cpu().numpy(),
                    {
                        n_: t[n_].detach().float().cpu().numpy()
                        for n_ in (
                            "wrist_cm",
                            "wrist_rot_deg",
                            "scene",
                            "sweep",
                            "prior",
                            "balance_cm",
                            "feet_cm",
                            "effort",
                            "hang",
                            "cont",
                            "lean",
                            "wrist_rom_deg",
                            "self",
                        )
                        if n_ in t and torch.is_tensor(t[n_]) and (t[n_].dim() == 1)
                    },
                    per_row.detach().cpu().numpy(),
                    [g_["name"] for g_ in groups],
                    B,
                )
        if keep_best and it >= t_best:
            with torch.no_grad():
                tot = torch.zeros(B, device=dev).index_add_(0, rows_b, per_row.detach())
                imp = tot < best_tot
                best_tot = torch.where(imp, tot, best_tot)
                imp_log[it - t_best] = imp
                for p_, bp_, rsel_ in zip(params, best_par, row_sel):
                    m_ = imp[rsel_].view(-1, *[1] * (p_.dim() - 1))
                    bp_.copy_(torch.where(m_, p_.detach(), bp_))
        opt.step()
        if it % 100 == 0 or it == steps - 1:
            th_ = {n_: v.detach().cpu().numpy() for (n_, v) in t.items() if n_ != "contact"}
            hist.append({n_: [round(float(x), 3) for x in v] for (n_, v) in th_.items()})
    torch.cuda.synchronize()
    tm["loop_s"] = time.perf_counter() - t_loop
    best_it = [-1] * B
    if keep_best and steps > t_best:
        il_ = imp_log.cpu().numpy()
        for b_ in range(B):
            w_ = np.nonzero(il_[:, b_])[0]
            if len(w_):
                best_it[b_] = int(w_[-1]) + t_best
    gst["graph"] = gst["out"] = None
    for p_ in params:
        p_.grad = None
    t_fin = time.perf_counter()
    with torch.no_grad():
        if keep_best and steps > t_best:
            for p_, bp_ in zip(params, best_par):
                p_.copy_(bp_)
            (t, V, J, sole) = terms_ref()
            rebuild_polygons_ref(t, V, sole)
        t, V, J, sole, signed = terms_ref(report=True)
        (go, tl, pose) = assemble()
        obj_row = objective_rows(t, 1.0, 0.0).cpu().numpy()
    prior.to("cpu")
    # Reuse the final masked scene distances and transfer each field once,
    # avoiding a second grid query and per-scalar synchronizations per start.
    lab = dom.cpu().numpy()
    depths = np.maximum(-signed.cpu().numpy().astype(np.float64), 0.0)
    t["contact"] = t["contact"].sum(1)
    t = {name: value.cpu().numpy() for name, value in t.items()}
    V, J, go, tl, pose = (value.detach().cpu().numpy() for value in (V, J, go, tl, pose))
    per = []
    for k in range(N):
        (p, b) = divmod(k, B)
        depth = depths[k]
        parts = {}
        for g_, js in (
            ("head", [12, 15, 22, 23, 24]),
            ("torso", [3, 6, 9, 13, 14]),
            ("hips", [0, 1, 2]),
            ("legs", [4, 5]),
            ("feet", [7, 8, 10, 11]),
            ("arms", list(range(16, 20))),
        ):
            m = np.isin(lab, js) & (depth > 0)
            if m.any():
                parts[g_] = round(100 * float(depth[m].max()), 1)
        src = allinit[k]
        st = dict(
            global_orient=go[k].astype(np.float32),
            transl=tl[k].astype(np.float32),
            body_pose=pose[k].reshape(63).astype(np.float32),
            left_hand_pose=np.asarray(src["left_hand_pose"], np.float32).reshape(45),
            right_hand_pose=np.asarray(src["right_hand_pose"], np.float32).reshape(45),
            smplx_vertices=V[k].astype(np.float32),
            smplx_joints=J[k].astype(np.float32),
        )
        sc = dict(
            pose=groups[p]["name"],
            start=b,
            depth_max_cm=round(100 * float(depth.max()), 2),
            parts_cm=parts,
            contact_support_points=int(t["contact"][k]),
            feet_spread_cm=round(float(t["feet_cm"][k]), 2),
            prior_nll=round(float(t["prior"][k]), 2),
            balance_cm=round(float(t["balance_cm"][k]), 2),
            floor_cm2=round(float(t["floor"][k]), 2),
            objective=round(float(obj_row[k]), 2),
        )
        if k < G:
            hy = float(t["hyper"][k])
            sc.update(
                wrist_cm=round(float(t["wrist_cm"][k]), 2),
                wrist_rot_deg=round(float(t["wrist_rot_deg"][k]), 2),
                hyper_deg=round(float(np.degrees(math.sqrt(hy))) + 5.0, 1) if hy > 0 else 0.0,
                joint_change_rad2=round(float(t["dev"][k]), 3),
            )
            if "wrist_rom_deg" in t:
                sc["wrist_rom_excess_deg"] = round(float(t["wrist_rom_deg"][k]), 1)
            if "wrist_people" in t and k < G:
                sc["wrist_people_nats"] = round(float(t["wrist_people"][k]), 2)
            if "arm_people" in t and k < G:
                sc["arm_people_nats"] = round(float(t["arm_people"][k]), 2)
            if "wrist_comfort_deg" in t:
                sc["wrist_comfort_excess_deg"] = round(float(t["wrist_comfort_deg"][k]), 1)
            if "self_cm" in t:
                sc["self_penetration_cm"] = round(float(t["self_cm"][k]), 2)
            if "twist_deg" in t:
                sc["spine_twist_deg"] = round(float(t["twist_deg"][k]), 1)
            if "lean_side_deg" in t:
                sc["lean_side_deg"] = round(float(t["lean_side_deg"][k]), 1)
            if w_hang > 0:
                sc["free_arm_hang"] = round(float(t["hang"][k]), 3)
            if "reach_m" in t:
                sc["pelvis_wrist_horizontal_m"] = round(float(t["reach_m"][k]), 3)
            if "ext_ratio" in t:
                sc["arm_extension"] = round(float(t["ext_ratio"][k]), 3)
            if "roll_deg" in t:
                sc["roll_deg"] = round(float(t["roll_deg"][k]), 2)
        if "effort_knee_nm" in t:
            sc["effort"] = round(float(t["effort"][k]), 3)
            sc["torque_nm"] = dict(
                knee=round(float(t["effort_knee_nm"][k]), 1),
                hip=round(float(t["effort_hip_nm"][k]), 1),
                lumbar=round(float(t["effort_lumbar_nm"][k]), 1),
            )
        if w_cont > 0 and k < G:
            sc["posture_change"] = round(float(t["cont"][k]), 3)
        if "centre_offset_cm" in t:
            sc["centre_offset_cm"] = round(float(t["centre_offset_cm"][k]), 1)
        if "face_deg" in t:
            sc["facing_off_deg"] = round(float(t["face_deg"][k]), 1)
        if "step_cm" in t:
            sc["step_cm"] = round(float(t["step_cm"][k]), 1)
        if "sweep_max_cm" in t and sweep_sdfs[p] is not None:
            sc["sweep_depth_cm"] = round(float(t["sweep_max_cm"][k]), 2)
        per.append((st, sc))
    starts = []
    for b in range(B):
        rows = [per[p * B + b][1] for p in range(P_)]
        clean = (
            all((r["depth_max_cm"] <= 1.0 for r in rows))
            and all((r["wrist_cm"] <= 1.0 for r in rows[:Pg]))
            and all((r["feet_spread_cm"] <= 2.0 for r in rows))
            and all((r.get("sweep_depth_cm", 0.0) <= 1.0 for r in rows))
        )
        starts.append(
            dict(
                start=b,
                clean=clean,
                depth_max_cm=max((r["depth_max_cm"] for r in rows)),
                sweep_depth_cm=max((r.get("sweep_depth_cm", 0.0) for r in rows), default=0.0),
                score=round(
                    sum(
                        (
                            r["prior_nll"]
                            + 2.0 * r["balance_cm"]
                            + (0.5 * r.get("wrist_rom_excess_deg", 0.0) if w_wrist_rom > 0 else 0.0)
                            + (0.5 * r.get("wrist_comfort_excess_deg", 0.0) if w_wrist_comfort > 0 else 0.0)
                            for r in rows[:Pg]
                        )
                    ),
                    2,
                ),
                objective=round(sum((r["objective"] for r in rows)), 2),
                poses=rows,
                prior_sum=round(sum((r["prior_nll"] for r in rows[:Pg])), 2),
                history=[{n_: v[b::B] for (n_, v) in h.items()} for h in hist],
            )
        )
    if select_data is not None:
        for s_ in starts:
            Jg_ = np.stack(
                [np.asarray(per[p_ * B + s_["start"]][0]["smplx_joints"], np.float64)[:22] for p_ in range(Pg)]
            )
            if select_data.get("gate") is not None:
                s_["gate_mm"] = round(
                    float(
                        select_data["gate"](
                            np.stack(
                                [
                                    np.asarray(per[p_ * B + s_["start"]][0]["smplx_joints"], np.float64)[:22]
                                    for p_ in range(P_)
                                ]
                            )
                        )
                    ),
                    1,
                )
            (g_, w_) = posture_select_data(Jg_, wj)
            s_["data_minus_prior"] = round(
                float((w_ * (g_ - np.array([r_["prior_nll"] for r_ in s_["poses"][:Pg]]))).sum()), 2
            )
            if select_data.get("name") == "census":
                import fulldexart.body_motion.recorded_low_reaches as PCN_

                m2_ = PCN_.lean_m2(Jg_, wj)
                s_["lean_m2"] = [round(float(x_), 2) for x_ in m2_]
                s_["lean_ok"] = bool((m2_[w_ < 0.5] <= PCN_.CHI2_95).all())
                hq_ = PCN_.features(Jg_, wj)["h"]
                s_["lean_core"] = round(float(m2_[hq_ < 75.0].max()) if (hq_ < 75.0).any() else 0.0, 2)
    pool = [s for s in starts if s["clean"]] or starts
    if select_data is not None and select_data.get("anat") is not None:
        import fulldexart.body_motion.arm_twist as AT_ag_
        import fulldexart.body_motion.arm_anatomy as SP_ag_
        from fulldexart.body_motion.anatomical_ranges import side_signed as ss_ag_
        from scipy.spatial.transform import Rotation as R_ag_

        (fo_ag_, hi_ag_) = SP_ag_.elbow_anatomy_axes(
            e.model, e.betas, e.betas.device if hasattr(e.betas, "device") else "cpu", e.side
        )
        (fo_ag_, hi_ag_) = (fo_ag_.detach().cpu(), hi_ag_.detach().cpu())
        ax_ag_ = fo_ag_.numpy().astype(np.float64)
        ax_ag_ = ax_ag_ / np.linalg.norm(ax_ag_)
        with torch.no_grad():
            se_ag_ = float(
                ss_ag_(
                    SP_ag_.elbow_anatomy(torch.tensor(0.3 * ax_ag_[None], dtype=torch.float32), fo_ag_, hi_ag_)[2],
                    e.side,
                )[0]
            )
        sg_ag_ = 1.0 if se_ag_ > 0 else -1.0
        for s_ in starts:
            bp_ag_ = np.stack(
                [np.asarray(per[p_ * B + s_["start"]][0]["body_pose"], np.float64).reshape(21, 3) for p_ in range(Pg)]
            )
            kn_ag_ = np.degrees(R_ag_.from_rotvec(bp_ag_[:, 3:5].reshape(-1, 3)).as_euler("XYZ"))[:, 0]
            tw_ag_ = np.degrees(AT_ag_.twist(bp_ag_[:, wj - 3], ax_ag_))
            s_["knee_back_deg"] = round(float(max(-kn_ag_.min(), 0.0)), 1)
            s_["elbow_over_deg"] = round(float(max((sg_ag_ * tw_ag_ - AT_ag_.ELBOW_TWIST_DEG[1]).max(), 0.0)), 1)
            ta_ag_ = select_data["anat"].get("t_arm")
            if ta_ag_ is not None:
                T_ag_ = AT_ag_._wrap(
                    AT_ag_.twist(bp_ag_[:, ta_ag_["ei"]], ta_ag_["a"])
                    + AT_ag_.twist(bp_ag_[:, ta_ag_["wi"]], ta_ag_["a"])
                )
                ov_ag_ = np.min(
                    [
                        np.maximum(
                            np.maximum(
                                T_ag_ + 2.0 * np.pi * k_ag_ - ta_ag_["hi"], ta_ag_["lo"] - T_ag_ - 2.0 * np.pi * k_ag_
                            ),
                            0.0,
                        )
                        for k_ag_ in (-1, 0, 1)
                    ],
                    axis=0,
                )
                s_["twist_over_deg"] = round(float(np.degrees(ov_ag_.max())), 1)
            s_["balance_max_cm"] = round(float(max((r_["balance_cm"] for r_ in s_["poses"][:Pg]))), 2)
        ok_ag_ = lambda s: (
            s["knee_back_deg"] <= float(select_data["anat"]["knee_back_deg"])
            and s["elbow_over_deg"] <= float(select_data["anat"]["elbow_over_deg"])
            and (s.get("twist_over_deg", 0.0) <= float(select_data["anat"].get("twist_over_deg", 1e9)))
            and (s["balance_max_cm"] <= float(select_data["anat"].get("balance_cm", 1e9)))
        )
        if select_data["anat"].get("gate"):
            pool_a_ = [s for s in pool if ok_ag_(s)] or [s for s in starts if ok_ag_(s)]
            pool = pool_a_ or pool
    if arm_branch_deg > 0 and Pg > 1:
        import fulldexart.body_motion.arm_twist as AT_
        import fulldexart.body_motion.arm_anatomy as SP_

        a_ab_ = (
            SP_.elbow_anatomy_axes(e.model, e.betas, e.betas.device if hasattr(e.betas, "device") else "cpu", e.side)[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        a_ab_ = a_ab_ / np.linalg.norm(a_ab_)
        ord_ab_ = order_c
        wRn_ = wR_t.detach().cpu().numpy().astype(np.float64)
        for s_ in starts:
            bp_ab_ = np.stack(
                [np.asarray(per[p_ * B + s_["start"]][0]["body_pose"], np.float64).reshape(21, 3) for p_ in ord_ab_]
            )
            T_ab_ = AT_._wrap(AT_.twist(bp_ab_[:, wj - 3], a_ab_) + AT_.twist(bp_ab_[:, wj - 1], a_ab_))
            ex_ = 0.0
            for i_, (pa_, pb_) in enumerate(zip(ord_ab_[:-1], ord_ab_[1:])):
                (Ra_, Rb_) = (wRn_[pa_ * B + s_["start"]], wRn_[pb_ * B + s_["start"]])
                turn_ = float(np.arccos(np.clip((np.trace(Ra_.T @ Rb_) - 1.0) / 2.0, -1.0, 1.0)))
                ex_ = max(ex_, abs(float(AT_._wrap(T_ab_[i_ + 1] - T_ab_[i_]))) - turn_)
            s_["arm_branch_deg"] = round(float(np.degrees(ex_)), 1)
        pool = (
            [s for s in pool if s["arm_branch_deg"] <= arm_branch_deg]
            or [s for s in starts if s["arm_branch_deg"] <= arm_branch_deg]
            or pool
        )
    if select_data is not None and select_data.get("veto") is not None:
        wv_ = lambda s: max((r_["prior_nll"] for r_ in s["poses"][:Pg]))
        pool_v_ = [s for s in pool if wv_(s) <= float(select_data["veto"])]
        pool = pool_v_ or pool
    if select_data is not None and select_data.get("gate") is not None and pool:
        import fulldexart.body_motion.stance_clearance as BG_

        pool_g_ = [s for s in pool if s.get("gate_mm", 0.0) <= BG_.GATE_MM]
        pool = pool_g_ or [min(pool, key=lambda s: s.get("gate_mm", 0.0))]
    if select_data is not None and select_data.get("name") == "census":
        pool_l_ = [s for s in pool if s.get("lean_ok")]
        pool = pool_l_ or pool
        if select_data.get("lean_tight"):
            pool_t_ = [s for s in pool if s.get("lean_core", 1e9) <= 5.989]
            pool = pool_t_ or pool
    sel_ = "objective" if select == "objective" else "score"
    key_ = (
        (lambda s: s[sel_] + float(select_prior) * s["prior_sum"])
        if sel_ == "objective" and select_prior > 0
        else lambda s: s[sel_]
    )
    if select_data is not None:
        (lam_d_, key_d_) = (float(w_prior) + float(select_prior) if sel_ == "objective" else 1.0, key_)
        key_ = lambda s: key_d_(s) + lam_d_ * s["data_minus_prior"]
    best = min(
        pool,
        key=key_
        if pool[0]["clean"] or fallback == "objective"
        else lambda s: (max(s["depth_max_cm"], s.get("sweep_depth_cm", 0.0)), key_(s)),
    )
    out = {groups[p]["name"]: per[p * B + best["start"]][0] for p in range(P_)}
    info = dict(
        chosen_start=best["start"],
        clean_starts=[s["start"] for s in starts if s["clean"]],
        margin_m=margin,
        best_iterations=best_it if keep_best else None,
        poses=[g["name"] for g in groups],
        weights=dict(
            w_wrist=w_wrist,
            w_wrist_rot=w_wrist_rot,
            w_scene=w_scene,
            w_prior=w_prior,
            w_floor=w_floor,
            w_balance=w_balance,
            w_hyper=w_hyper,
            w_init=w_init,
            w_feet=w_feet,
            steps=steps,
            lr=lr,
            w_wrist_rom=w_wrist_rom,
            w_wpeople=w_wpeople,
            w_apeople=w_apeople,
            feet_groups=feet_groups,
            w_self=w_self,
            w_hang=w_hang,
            w_lean=w_lean,
            w_centre=w_centre,
            w_reach=w_reach,
            reach_max=reach_max,
            w_step=w_step,
            step_free_cm=step_free_cm,
            keep_best=keep_best,
            feet_relative_balance=feet_relative_balance,
            w_ext=w_ext,
            ext_max=ext_max,
            w_wrist_comfort=w_wrist_comfort,
            select=select,
            select_prior=select_prior,
            w_effort=w_effort,
            w_cont=w_cont,
            fallback=fallback,
            **{"w_twist": w_twist, "twist_free_deg": twist_free_deg} if w_twist > 0 else {},
            w_roll=w_roll if has_roll else None,
            roll_step_deg=roll_step_deg if has_roll else None,
            centre={k_: np.asarray(v_).tolist() if hasattr(v_, "__len__") else v_ for (k_, v_) in centre.items()}
            if centre
            else None,
        ),
        grids=[dict(shape=list(s.shape), occupied_cells=int(s.occupied)) for s in sdfs],
        starts=starts,
    )
    if has_roll:
        info["roll_deg"] = {groups[p]["name"]: per[p * B + best["start"]][1].get("roll_deg", 0.0) for p in range(Pg)}
        info["roll_spec"] = {
            groups[p]["name"]: dict(lo=float(rolls[p]["lo"]), hi=float(rolls[p]["hi"]), idx=int(rolls[p]["idx"]))
            if rolls[p]
            else None
            for p in range(Pg)
        }
    tm["final_s"] = time.perf_counter() - t_fin
    tm["total_s"] = time.perf_counter() - t_start
    tm.update(
        captures=gst["captures"],
        replays=gst["replays"],
        eager_steps=gst["eager"],
        capture_s=gst["capture_s"],
        kpad=hpb["K"],
    )
    LAST_TIMING.clear()
    LAST_TIMING.update(tm)
    return (out, info)
