"""The learned contact law of the whole hand (the network of learn_model.py): for a hand pose and a part, the
contact pressure, friction traction and displacement of the skin near the part, and the force and torque on the hand, without
a finite element solve.

The inputs are built as in training: the posed skin within 12 mm of the skin the part reaches (nail-bonded skin left out), in
each vertex's segment frame, with a 12-nearest-neighbour graph. The optional slip is each vertex's rigid motion relative to the
part since it touched (the stick history). evaluate() works on the CPU, evaluate_t() on the GPU, evaluate_batch_t() for many
poses of one hand in one call; ContactHistory tracks the history along a motion.
"""

import copy
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from fulldexart.hand_simulation.deformable_hand.contact_graph import knn_graph

from fulldexart.hand_simulation.deformable_hand import learn_model as L
from fulldexart.hand_simulation.deformable_hand.hand_region import HandRegions

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_NODES = 80000                  # graph nodes in one network call: about 4 GB of GPU memory


class LearnedContact:
    """The contact law of one network: role 'cosimulation' or 'grasp' (<weights>/deformable_hand/
    contact_network_<role>.pt). evaluate, evaluate_t and evaluate_batch_t give per pose the force and torque on the hand, and per
    loaded skin vertex the pressure, traction, displacement and area."""

    def __init__(self, role='cosimulation', hr=None):
        ck = torch.load(L.weights_file(role), map_location=DEV, weights_only=True)
        self.net = L.GNN(ck['hidden'], ck['layers'], ck.get('n_in', L.N_IN)).to(DEV).eval()
        self.hist = bool(ck.get('hist', False))
        self.prev = bool(ck.get('prev', False))
        self.net.load_state_dict(ck['model'])
        self.crop = ck.get('crop') or L.CROP_MM
        self.hr = hr or HandRegions()
        m = self.hr.model
        n = m.n_skin
        self.n = n
        rest_n = self.hr._vertex_normals(m.skin_vertices)
        bone = m.nodes[m.node_kind == 2]
        thick, _ = cKDTree(bone).query(m.skin_vertices)
        seg = torch.as_tensor(self.hr.skin_label.astype(np.int64))
        side = torch.as_tensor(self.hr.skin_side.astype(np.int64))
        self.canon = torch.as_tensor(m.skin_vertices * 1000.0, dtype=torch.float32)
        self.static_wo_area = torch.cat(
            [
                self.canon / 50.0,
                torch.nn.functional.one_hot(seg, 16).float(),
                torch.nn.functional.one_hot(side, 5).float(),
                torch.as_tensor(rest_n, dtype=torch.float32),
                torch.as_tensor(thick * 1000.0, dtype=torch.float32)[:, None] / 5.0,
            ],
            1,
        )
        self.usable = (self.hr.skin_kind == 1) & ~self.hr.wrist_cap[:n]

    def evaluate(self, flex, obj, mu=1.0, slip=None, seed_mm=1.0, phi_min=None, phi_prev=None, prev_state=None):
        """The contact at one pose, inputs built on the CPU (flex: joint angles or a full pose)."""
        m = self.hr.model
        tic = time.perf_counter()
        rel = m.joint_rotations(flex) if isinstance(flex, dict) else np.asarray(flex[0], float)
        Rw, Tw = m.global_transforms(rel, root_t=np.zeros(3) if isinstance(flex, dict) else np.asarray(flex[1], float))
        xs = m.lbs(m.skin_rest(rel), m.node_weights[: self.n], Rw, Tw)
        d, g = obj.query(xs)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
        phi = d * 1000.0
        seeds = np.flatnonzero((phi < seed_mm) & self.usable)
        if len(seeds) == 0:
            return dict(force=np.zeros(3), torque=np.zeros(3), skin=np.zeros(0, int), nodes=0, ms=0.0)
        near = cKDTree(xs[seeds] * 1000.0).query(xs * 1000.0, distance_upper_bound=self.crop)[0]
        keep = np.flatnonzero(np.isfinite(near) & self.usable)
        P = xs[keep] * 1000.0
        k = min(12, len(keep) - 1)
        e = knn_graph(m.skin_vertices[keep] * 1000.0, k)
        inkeep = np.zeros(self.n, bool)
        inkeep[keep] = True
        f = m.skin_faces[inkeep[m.skin_faces].any(1)]
        tri = xs[f]
        ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        A = np.zeros(self.n)
        np.add.at(A, f.ravel(), np.repeat(ar / 3, 3))
        A = A[keep] * 1000000.0
        rot = Rw[self.hr.skin_label[keep]]
        to_c = lambda v: np.einsum('nji,nj->ni', rot, v)
        nob = to_c(g[keep]) * (phi[keep] < 4)[:, None]
        sl = np.zeros((len(keep), 3)) if slip is None else to_c(slip[keep])
        dev = DEV
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        ph = t(phi[keep])
        x_in = torch.cat(
            [
                self.static_wo_area[keep].to(dev),
                torch.log(t(A).clamp(min=0.001))[:, None] / 2.0,
                ph.clamp(-8, 4)[:, None] / 2.0,
                (ph < 0).float()[:, None],
                torch.exp(-ph.clamp(min=0) / 0.5)[:, None],
                t(nob),
                t(sl) / 2.0,
                torch.full((len(keep), 1), float(mu), device=dev),
            ],
            1,
        )
        if self.hist:
            pm = ph if phi_min is None else torch.minimum(t(np.asarray(phi_min)[keep]), ph)
            dp = torch.zeros_like(ph) if phi_prev is None else ph - t(np.asarray(phi_prev)[keep])
            x_in = torch.cat([x_in, pm.clamp(-8, 4)[:, None] / 2.0, dp.clamp(-2, 2)[:, None]], 1)
        if self.prev:
            ps = torch.zeros((len(keep), L.N_PREV), device=dev) if prev_state is None else t(np.asarray(prev_state)[keep])
            x_in = torch.cat([x_in, ps.clamp(-20, 20)], 1)
        ei = torch.as_tensor(e, dtype=torch.long, device=dev)
        R = t(rot)
        rel = t(P)[ei[1]] - t(P)[ei[0]]
        rel_l = torch.einsum('eji,ej->ei', R[ei[0]], rel)
        cn = self.canon[keep].to(dev)
        relc = cn[ei[1]] - cn[ei[0]]
        dphi = (ph[ei[1]] - ph[ei[0]]).clamp(-8, 8)[:, None] / 2.0
        ef = torch.cat([rel_l / 3.0, rel_l.norm(dim=1, keepdim=True) / 3.0, relc / 3.0, dphi], 1)
        t_prep = time.perf_counter() - tic
        torch.cuda.synchronize()
        tn = time.perf_counter()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            o = self.net(x_in, ei, ef, sorted_edges=True)
        torch.cuda.synchronize()
        t_net = time.perf_counter() - tn
        u, p, tau, ndir = L.decode(o.float())
        f_c = (p[:, None] * ndir + tau) * t(A)[:, None] * 0.001
        f_h = torch.einsum('nij,nj->ni', R, f_c)
        u_h = torch.einsum('nij,nj->ni', R, u) * 0.001
        F = f_h.sum(0).cpu().numpy()
        arm = xs[keep] + u_h.cpu().numpy()
        T = np.cross(arm, f_h.cpu().numpy()).sum(0)
        return dict(
            force=F,
            torque=T,
            skin=keep,
            p=p.cpu().numpy(),
            tau=tau.cpu().numpy(),
            u=u_h.cpu().numpy(),
            area=A,
            nodes=len(keep),
            edges=int(ei.shape[1]),
            prep_ms=1000.0 * t_prep,
            net_ms=1000.0 * t_net,
            per_node_force=f_h.cpu().numpy(),
            state=o.float()[:, : L.N_PREV].cpu().numpy(),
        )

    def _gpu_static(self):
        if hasattr(self, '_g'):
            return self._g
        m, dev = (self.hr.model, DEV)
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self._g = dict(
            X=t(m.skin_vertices),
            W=t(m.node_weights[: self.n]),
            J=t(m.joints),
            F=t(m.skin_faces, torch.long),
            lab=t(self.hr.skin_label, torch.long),
            usable=t(self.usable, torch.bool),
            candidates=t(np.flatnonzero(self.usable), torch.long),
            stat=self.static_wo_area.to(dev),
            canon=self.canon.to(dev),
        )
        return self._g

    def _rest_t(self, R, sub=None):
        g = self._gpu_static()
        X = g['X'] if sub is None else g['X'][sub]
        return X

    @staticmethod
    def _lbs_t(W, R, T, Xr, J):
        local = Xr[..., None, :] - J
        if R.dim() == 3:
            return torch.einsum('pj,pja->pa', W, torch.einsum('jab,pjb->pja', R, local) + T[None])
        if local.dim() == 3:
            return torch.einsum('pj,bpja->bpa', W, torch.einsum('bjac,pjc->bpja', R, local) + T[:, None])
        return torch.einsum('pj,bpja->bpa', W, torch.einsum('bjac,bpjc->bpja', R, local) + T[:, None])

    @torch.no_grad()
    def evaluate_t(self, flex, obj, mu=1.0, slip=None, seed_mm=1.0, knn_chunk=8192, phi_min=None, phi_prev=None, prev_state=None):
        """evaluate() with the inputs built on the GPU (the part needs query_t)."""
        g, dev = (self._gpu_static(), DEV)
        m = self.hr.model
        torch.cuda.synchronize()
        tic = time.perf_counter()
        if isinstance(flex, dict):
            Rw, Tw = m.global_transforms(m.joint_rotations(flex))
        else:
            Rw, Tw = m.global_transforms(np.asarray(flex[0], float), root_t=np.asarray(flex[1], float))
        R = torch.as_tensor(Rw, dtype=torch.float32, device=dev)
        T = torch.as_tensor(Tw, dtype=torch.float32, device=dev)
        xs = self._lbs_t(g['W'], R, T, self._rest_t(R), g['J'])
        d, gr = obj.query_t(xs)
        gr = gr / gr.norm(dim=1, keepdim=True).clamp(min=1e-30)
        phi = d * 1000.0
        seeds = torch.nonzero((phi < seed_mm) & g['usable']).flatten()
        if len(seeds) == 0:
            return dict(force=np.zeros(3), torque=np.zeros(3), skin=np.zeros(0, int), nodes=0, ms=0.0)
        P_all = xs * 1000.0
        P_all = P_all - P_all[seeds].mean(0)
        cand = g['candidates']
        candidates = P_all[cand]
        dmin = torch.full((len(cand),), float('inf'), device=dev)
        for i in range(0, len(seeds), 4096):
            dmin = torch.minimum(dmin, torch.cdist(candidates, P_all[seeds[i : i + 4096]]).amin(1))
        keep = cand[dmin < self.crop]
        P = P_all[keep]
        n_k = len(keep)
        k = min(12, n_k - 1)
        Q = g['canon'][keep]
        nb = torch.cat(
            [torch.cdist(Q[i : i + knn_chunk], Q).topk(k + 1, largest=False).indices for i in range(0, n_k, knn_chunk)]
        )
        src = nb[:, 1:].reshape(-1)
        dst = torch.arange(n_k, device=dev).repeat_interleave(k)
        code = torch.unique(torch.cat([dst * n_k + src, src * n_k + dst]))
        ei = torch.stack([code // n_k, code % n_k])
        inkeep = torch.zeros(self.n, dtype=torch.bool, device=dev)
        inkeep[keep] = True
        f = g['F'][inkeep[g['F']].any(1)]
        tri = xs[f]
        ar = 0.5 * torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1)
        Afull = torch.zeros(self.n, device=dev).index_add_(0, f.reshape(-1), (ar / 3).repeat_interleave(3))
        A = Afull[keep] * 1000000.0
        Rk = R[g['lab'][keep]]
        to_c = lambda v: torch.einsum('nji,nj->ni', Rk, v)
        ph = phi[keep]
        nob = to_c(gr[keep]) * (ph < 4)[:, None]
        kk = keep.cpu().numpy() if slip is not None or self.hist or (self.prev and prev_state is not None) else None
        sl = (
            torch.zeros((n_k, 3), device=dev)
            if slip is None
            else to_c(torch.as_tensor(np.asarray(slip)[kk], dtype=torch.float32, device=dev))
        )
        x_in = torch.cat(
            [
                g['stat'][keep],
                torch.log(A.clamp(min=0.001))[:, None] / 2.0,
                ph.clamp(-8, 4)[:, None] / 2.0,
                (ph < 0).float()[:, None],
                torch.exp(-ph.clamp(min=0) / 0.5)[:, None],
                nob,
                sl / 2.0,
                torch.full((n_k, 1), float(mu), device=dev),
            ],
            1,
        )
        if self.hist:
            tt = lambda a_: torch.as_tensor(np.asarray(a_)[kk], dtype=torch.float32, device=dev)
            pm = ph if phi_min is None else torch.minimum(tt(phi_min), ph)
            dp = torch.zeros_like(ph) if phi_prev is None else ph - tt(phi_prev)
            x_in = torch.cat([x_in, pm.clamp(-8, 4)[:, None] / 2.0, dp.clamp(-2, 2)[:, None]], 1)
        if self.prev:
            ps = (
                torch.zeros((n_k, L.N_PREV), device=dev)
                if prev_state is None
                else torch.as_tensor(np.asarray(prev_state)[kk], dtype=torch.float32, device=dev)
            )
            x_in = torch.cat([x_in, ps.clamp(-20, 20)], 1)
        rel = P[ei[1]] - P[ei[0]]
        rel_l = torch.einsum('eji,ej->ei', Rk[ei[0]], rel)
        relc = Q[ei[1]] - Q[ei[0]]
        dphi = (ph[ei[1]] - ph[ei[0]]).clamp(-8, 8)[:, None] / 2.0
        ef = torch.cat([rel_l / 3.0, rel_l.norm(dim=1, keepdim=True) / 3.0, relc / 3.0, dphi], 1)
        torch.cuda.synchronize()
        t_prep = time.perf_counter() - tic
        tn = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = self.net(x_in, ei, ef, sorted_edges=True)
        torch.cuda.synchronize()
        t_net = time.perf_counter() - tn
        u, p, tau, ndir = L.decode(o.float())
        f_c = (p[:, None] * ndir + tau) * A[:, None] * 0.001
        f_h = torch.einsum('nij,nj->ni', Rk, f_c)
        u_h = torch.einsum('nij,nj->ni', Rk, u) * 0.001
        arm = xs[keep] + u_h
        F, Tq = (f_h.sum(0), torch.linalg.cross(arm, f_h).sum(0))
        if kk is None:
            kk = keep.cpu().numpy()
        fn_h = torch.einsum('nij,nj->ni', Rk, p[:, None] * ndir) * A[:, None] * 0.001
        return dict(
            force=F.cpu().numpy(),
            torque=Tq.cpu().numpy(),
            skin=kk,
            p=p.cpu().numpy(),
            tau=tau.cpu().numpy(),
            u=u_h.cpu().numpy(),
            area=A.cpu().numpy(),
            nodes=n_k,
            edges=int(ei.shape[1]),
            prep_ms=1000.0 * t_prep,
            net_ms=1000.0 * t_net,
            per_node_force=f_h.cpu().numpy(),
            per_node_normal_force=fn_h.cpu().numpy(),
            state=o.float()[:, : L.N_PREV].cpu().numpy(),
        )

    @torch.no_grad()
    def graph_t(self, flex, obj, seed_mm=1.0, knn_chunk=8192, halo_mm=None, *, halo_only=False):
        """The skin crop and edges evaluate_t would use at a pose, to keep fixed across poses."""
        g, dev = (self._gpu_static(), DEV)
        m = self.hr.model
        if isinstance(flex, dict):
            Rw, Tw = m.global_transforms(m.joint_rotations(flex))
        else:
            Rw, Tw = m.global_transforms(np.asarray(flex[0], float), root_t=np.asarray(flex[1], float))
        R = torch.as_tensor(Rw, dtype=torch.float32, device=dev)
        T = torch.as_tensor(Tw, dtype=torch.float32, device=dev)
        xs = self._lbs_t(g['W'], R, T, self._rest_t(R), g['J'])
        d, _ = obj.query_t(xs)
        cand = g['candidates']
        out = self._graph_from(xs[cand] * 1000.0, d[cand] * 1000.0, cand, seed_mm, knn_chunk, halo_mm, halo_only=halo_only)
        return out

    def _graph_from(self, P, phi, idx, seed_mm=1.0, knn_chunk=8192, halo_mm=None, *, halo_only=False):
        g, dev = (self._gpu_static(), DEV)
        seeds = torch.nonzero(phi < seed_mm).flatten()
        if len(seeds) == 0:
            return None
        P = P - P[seeds].mean(0)
        dmin = torch.full((len(idx),), float('inf'), device=dev)
        for i in range(0, len(seeds), 4096):
            dmin = torch.minimum(dmin, torch.cdist(P, P[seeds[i : i + 4096]]).amin(1))
        # Per-pose graphs only need the reference crop. Avoid building
        # reference kNN edges and mesh faces that no candidate will use.
        if halo_only:
            return dict(halo=idx[dmin < self.crop + halo_mm])
        sel = dmin < self.crop
        keep = idx[sel]
        n_k = len(keep)
        k = min(12, n_k - 1)
        Qk = g['canon'][keep]
        nb = torch.cat(
            [torch.cdist(Qk[i : i + knn_chunk], Qk).topk(k + 1, largest=False).indices for i in range(0, n_k, knn_chunk)]
        )
        src = nb[:, 1:].reshape(-1)
        dst = torch.arange(n_k, device=dev).repeat_interleave(k)
        code = torch.unique(torch.cat([dst * n_k + src, src * n_k + dst]))
        ei = torch.stack([code // n_k, code % n_k])
        inkeep = torch.zeros(self.n, dtype=torch.bool, device=dev)
        inkeep[keep] = True
        f = g['F'][inkeep[g['F']].any(1)]
        verts, f_loc = torch.unique(f, return_inverse=True)
        loc = torch.full((self.n,), -1, dtype=torch.long, device=dev)
        loc[verts] = torch.arange(len(verts), device=dev)
        out = dict(keep=keep, ei=ei, sorted_edges=True, faces=f_loc.reshape(f.shape), verts=verts, keep_loc=loc[keep])
        if halo_mm is not None:
            out['halo'] = idx[dmin < self.crop + halo_mm]
        return out

    @torch.no_grad()
    def graphs_t(self, Rw, Tw, halo, prep, seed_mm=1.0, knn_chunk=8192):
        """Per pose the graph evaluate_t would use, drawn from a wider crop (halo)."""
        g, dev = (self._gpu_static(), DEV)
        R = torch.as_tensor(np.asarray(Rw), dtype=torch.float32, device=dev)
        T = torch.as_tensor(np.asarray(Tw), dtype=torch.float32, device=dev)
        xh = self._lbs_t(g['W'][halo], R, T, self._rest_t(R, halo), g['J'])
        d = prep(xh, None)[0]
        return [self._graph_from(xh[b] * 1000.0, d[b] * 1000.0, halo, seed_mm, knn_chunk) for b in range(len(Rw))]

    def _skin_graph(self, R, T, graph):
        g, dev = self._gpu_static(), DEV
        fl, vf, kl = graph['faces'], graph['verts'], graph['keep_loc']
        B = len(R)
        xv = self._lbs_t(g['W'][vf], R, T, self._rest_t(R, vf), g['J'])
        xs = xv[:, kl]
        tri = xv[:, fl]
        ar = 0.5 * torch.linalg.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0], dim=-1).norm(dim=-1)
        Av = torch.zeros((B, len(vf)), device=dev).index_add_(1, fl.reshape(-1), (ar / 3).repeat_interleave(3, dim=1))
        A = Av[:, kl] * 1000000.0
        return xs, A

    def _features_t(self, R, T, graph, prep, mu, bidx):
        keep = graph['keep']
        R = R[bidx]
        xs, A = self._skin_graph(R, T[bidx], graph)
        Rk = R[:, self._gpu_static()['lab'][keep]]
        return self._node_features(xs, A, Rk, keep, graph['ei'], prep(xs, bidx), mu)

    def _packed_features(self, R, T, chunk, prep, mu):
        # Preserve each skinning reduction and triangle order. Combine the
        # disjoint crops before querying the field and computing edge features.
        coords, areas, edges, rows, keeps = [], [], [], [], []
        offset = 0
        for b, graph in chunk:
            xs, A = self._skin_graph(R[b:b + 1], T[b:b + 1], graph)
            coords.append(xs)
            areas.append(A)
            edges.append(graph['ei'] + offset)
            keeps.append(graph['keep'])
            rows.append(torch.full_like(graph['keep'], b, dtype=torch.long))
            offset += len(graph['keep'])
        xs, A, ei = torch.cat(coords, 1), torch.cat(areas, 1), torch.cat(edges, 1)
        row, keep = torch.cat(rows), torch.cat(keeps)
        Rk = R[row, self._gpu_static()['lab'][keep]][None]
        x, ef, aux = self._node_features(xs, A, Rk, keep, ei, prep(xs, row, keep), mu)
        return x[0], ef[0], {k: v[0] for k, v in aux.items()}, ei

    def _node_features(self, xs, A, Rk, keep, ei, field, mu):
        g, dev = self._gpu_static(), DEV
        B, n_k = xs.shape[:2]
        d, gr, sl = field
        gr = gr / gr.norm(dim=-1, keepdim=True).clamp(min=1e-30)
        ph = d * 1000.0
        to_c = lambda v: torch.einsum('bnji,bnj->bni', Rk, v)
        nob = to_c(gr) * (ph < 4)[..., None]
        sl = torch.zeros((B, n_k, 3), device=dev) if sl is None else to_c(sl)
        x_in = torch.cat(
            [
                g['stat'][keep][None].expand(B, -1, -1),
                torch.log(A.clamp(min=0.001))[..., None] / 2.0,
                ph.clamp(-8, 4)[..., None] / 2.0,
                (ph < 0).float()[..., None],
                torch.exp(-ph.clamp(min=0) / 0.5)[..., None],
                nob,
                sl / 2.0,
                torch.full((B, n_k, 1), float(mu), device=dev),
            ],
            -1,
        )
        P = xs * 1000.0
        rel_l = torch.einsum('beji,bej->bei', Rk[:, ei[0]], P[:, ei[1]] - P[:, ei[0]])
        cn = g['canon'][keep]
        ef = torch.cat(
            [
                rel_l / 3.0,
                rel_l.norm(dim=-1, keepdim=True) / 3.0,
                ((cn[ei[1]] - cn[ei[0]]) / 3.0)[None].expand(B, -1, -1),
                (ph[:, ei[1]] - ph[:, ei[0]]).clamp(-8, 8)[..., None] / 2.0,
            ],
            -1,
        )
        return (x_in, ef, dict(A=A, Rk=Rk, xs=xs, ph=ph))

    @torch.no_grad()
    def evaluate_batch_t(self, Rw, Tw, graph, prep, mu=1.0, max_nodes=MAX_NODES, *, packed=False):
        """evaluate_t() for several poses of one hand, as many in one network call (a disjoint graph) as have `max_nodes` together."""
        if self.hist or self.prev:
            raise NotImplementedError('evaluate_batch_t: models with history / previous-state inputs')
        dev = DEV
        B = len(Rw)
        R = torch.as_tensor(np.asarray(Rw), dtype=torch.float32, device=dev)
        T = torch.as_tensor(np.asarray(Tw), dtype=torch.float32, device=dev)
        shared = not isinstance(graph, (list, tuple))
        indices = torch.arange(B, device=dev)
        active = [(b, graph if shared else graph[b]) for b in range(B) if shared or graph[b] is not None]
        # Preserve the shared skinning batch shape and avoid repeating graph gathers.
        if shared and B:
            shared_x, shared_ef, shared_aux = self._features_t(R, T, graph, prep, mu, indices)
        outs = {}
        i = 0
        while i < len(active):
            # For distinct graphs, also bound feature preparation by the node budget.
            start, total = i, 0
            while i < len(active):
                count = len(active[i][1]['keep'])
                if i > start and total + count > max_nodes:
                    break
                total += count
                i += 1
            chunk = active[start:i]
            if shared:
                x = shared_x[start:i].flatten(0, 1)
                ef = shared_ef[start:i].flatten(0, 1)
                aux = {k: v[start:i].flatten(0, 1) for k, v in shared_aux.items()}
                ei = graph['ei']
                if len(chunk) > 1:
                    offsets = indices[:len(chunk)] * len(graph['keep'])
                    ei = (ei[:, None, :] + offsets[None, :, None]).flatten(1)
            elif packed:
                x, ef, aux, ei = self._packed_features(R, T, chunk, prep, mu)
            else:
                features, edges, offset = [], [], 0
                for b, gr in chunk:
                    # Select the pose callback on the host without reading a CUDA index.
                    prepare = prep[b] if isinstance(prep, (list, tuple)) else prep
                    features.append(self._features_t(R, T, gr, prepare, mu, indices[b:b + 1]))
                    edges.append(gr['ei'] + offset)
                    offset += len(gr['keep'])
                x = torch.cat([f[0][0] for f in features])
                ef = torch.cat([f[1][0] for f in features])
                aux = {k: torch.cat([f[2][k][0] for f in features]) for k in features[0][2]}
                ei = torch.cat(edges, 1)
                del features, edges
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = self.net(x, ei, ef, sorted_edges=all(gr.get("sorted_edges", False) for _, gr in chunk)).float()
            del x, ei, ef
            # Decoding and rotation are pointwise across the disjoint graphs.
            u, p, tau, ndir = L.decode(o)
            Rk, A = aux['Rk'], aux['A'][:, None]
            normal = p[:, None] * ndir
            flat = torch.cat([
                p[:, None], tau, torch.einsum('nij,nj->ni', Rk, u) * 0.001, A,
                torch.einsum('nij,nj->ni', Rk, normal + tau) * A * 0.001,
                torch.einsum('nij,nj->ni', Rk, normal) * A * 0.001,
                aux['xs'], aux['ph'][:, None],
            ], 1).cpu().numpy()
            keeps = torch.cat([gr['keep'] for _, gr in chunk]).cpu().numpy()
            offset = 0
            for b, gr in chunk:
                end = offset + len(gr['keep'])
                q = flat[offset:end]
                outs[b] = dict(
                    skin=keeps[offset:end], p=q[:, 0].copy(), tau=q[:, 1:4].copy(),
                    u=q[:, 4:7].copy(), area=q[:, 7].copy(), per_node_force=q[:, 8:11].copy(),
                    per_node_normal_force=q[:, 11:14].copy(), xs=q[:, 14:17].copy(), phi=q[:, 17].copy(),
                )
                offset = end
        return [outs.get(b) for b in range(B)]


class ContactHistory:
    """The stick history of a moving contact: per skin vertex the rigid slip relative to the part since it came
    within 0.5 mm of it, and its deepest and last distance. update() advances it; commit=False gives the inputs of a candidate pose
    without advancing."""

    def __init__(self, n_skin):
        self.onset = np.full((n_skin, 3), np.nan)
        self.phi_min = None
        self.phi_prev = None
        self.state = None

    def record(self, r):
        self.state = np.zeros((len(self.onset), r['state'].shape[1]), np.float32)
        if len(r.get('skin', [])):
            self.state[r['skin']] = r['state']

    def update(self, xs_obj, obj, commit=True):
        """The history at a pose: the slip each touching vertex made since it touched, and its deepest and last
        distance. commit=False: what it would be, without advancing."""
        d, g = obj.query(xs_obj)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
        onset = self.onset if commit else self.onset.copy()
        new = (d < 0.0005) & np.isnan(onset[:, 0])
        onset[new] = xs_obj[new]
        w = np.where(np.isnan(onset), 0.0, xs_obj - np.nan_to_num(onset))
        slip = (w - (w * g).sum(1, keepdims=True) * g) * 1000.0
        phi = d * 1000.0
        prev = phi if self.phi_prev is None else self.phi_prev
        phi_min = phi.copy() if self.phi_min is None else np.minimum(self.phi_min, phi)
        out = dict(slip=slip, phi_min=phi_min.copy(), phi_prev=prev.copy(), prev_state=self.state)
        if commit:
            self.phi_min = phi_min
            self.phi_prev = phi
        return out

    def copy(self):
        return copy.deepcopy(self)
