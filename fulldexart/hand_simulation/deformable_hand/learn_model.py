"""Learned contact model: a graph network that predicts the deformation and the contact tractions of the hand tissue
model from the posed, undeformed hand and the object, in one evaluation.

The network (`GNN`, a MeshGraphNet) acts on the skin near the contact: the vertices within CROP_MM of a vertex closer
than 1 mm to the object, each joined to its 12 nearest neighbours. Per vertex it reads where the vertex lies on the hand
(rest position and normal, segment, side, tissue thickness, area), how it relates to the object (signed distance of the
undeformed vertex, the object's normal, the sliding since first contact) and mu, and predicts the displacement, the
pressure, the direction of the pressure and the friction traction (`decode`). Training samples are solutions of the hand
tissue model, one shard per contact (`learn_data`); `train` fine-tunes a network on them and `evaluate` scores the total
force on the held-out contacts. The pipeline loads its networks by role (`load_contact_network`).
"""
import glob
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from fulldexart import paths
from fulldexart.hand_simulation.deformable_hand.edge_features import project, segments, add_and_sum

TEST_EVERY = 10                   # contacts whose id is a multiple of this are held out
P_SPIKE = 5000.0                  # kPa: a nodal pressure above this is a broken state
J_VALID = 0.05                    # an element compressed below this volume ratio (or inverted) is a broken state
F_CAP = 50.0                      # N: a total force above this is a broken state
CROP_MM = 12.0                    # mm: the graph keeps the skin this close to the skin within 1 mm of the object
N_IN, N_EDGE = 39, 8              # node and edge input features
N_PREV = 7                        # outputs that make up the contact state: displacement, log pressure, friction
SEG_NAMES = ['palm', 'index_proximal', 'index_middle', 'index_distal', 'middle_proximal', 'middle_middle',
             'middle_distal', 'little_proximal', 'little_middle', 'little_distal', 'ring_proximal', 'ring_middle',
             'ring_distal', 'thumb_metacarpal', 'thumb_proximal', 'thumb_distal']
SIDES = ['palmar', 'dorsal', 'radial', 'ulnar', 'tip']


# ------------------------------------------------------------------------------------------------ weights
def weights_file(role):
    """The released network of a role: <weights>/deformable_hand/contact_network_<role>.pt."""
    return os.path.join(paths.get('weights'), 'deformable_hand', f'contact_network_{role}.pt')


def load_network(path, device):
    """A trained network from a checkpoint file, on device (training mode)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    net = GNN(ck['hidden'], ck['layers'], ck['n_in']).to(device)
    net.load_state_dict(ck['model'])
    return net


def load_contact_network(role, device):
    """The contact network of a role on device, in evaluation mode: 'grasp' (grasp export and hand path) or
    'cosimulation' (the co-simulation)."""
    return load_network(weights_file(role), device).eval()


# ------------------------------------------------------------------------------------------------ data
class Store:
    """Training shards in memory: per contact the static node features, the posed rigid skin, the segment rotations,
    the areas and the graph on the device; the per-step arrays (signed distance, object normal, sliding, targets) in
    CPU memory, moved per batch. Every contact is cut at its first broken state (a nodal pressure above P_SPIKE, an
    element below J_VALID or a total force above F_CAP), and keeps the skin within CROP_MM of the skin that comes
    within 1 mm of the object."""

    def __init__(self, files, device):
        self.device = device
        self.static, self.posed, self.canon, self.rot, self.area, self.edges = [], [], [], [], [], []
        # closing grasps (the skeleton moves per step): the posed skin's move since the first step (CPU, mm, fp16),
        # every step's segment rotations and the nodes' segments; None for contacts whose hand moves rigidly
        self.dpos, self.rseg, self.seg = [], [], []
        self.dyn, self.meta = [], []
        tic = time.perf_counter()
        n_nodes = n_edges = 0
        self.cut_steps = 0
        for i, f in enumerate(files):
            try:
                z = np.load(f)
                p = z['p']
                broken = (p.max(1) > P_SPIKE) | (np.linalg.norm(z['force'], axis=1) > F_CAP)
                broken |= z['min_j'] < J_VALID
                bad = np.flatnonzero(broken)
                K = int(bad[0]) if len(bad) else len(p)
                self.cut_steps += len(p) - K
                if K == 0:
                    continue
                phi = z['phi'][:K].astype(np.float32)
                posed = z['posed']
                dpos = z['dposed'][:K] if 'dposed' in z.files else None
                if dpos is None:
                    seeds = np.flatnonzero(phi.min(0) < 1.0)
                    if len(seeds) == 0:
                        seeds = np.array([int(np.argmin(phi.min(0)))])
                    dist, _ = cKDTree(posed[seeds]).query(posed, distance_upper_bound=CROP_MM)
                    kc = np.flatnonzero(np.isfinite(dist))
                else:                                   # the union of every step's crop on that step's skin
                    km = np.zeros(len(posed), bool)
                    for k_ in range(K):
                        Pk = posed + dpos[k_].astype(np.float32)
                        sk = np.flatnonzero(phi[k_] < 1.0)
                        if len(sk):
                            km |= np.isfinite(cKDTree(Pk[sk]).query(Pk, distance_upper_bound=CROP_MM)[0])
                    if not km.any():
                        km[int(np.argmin(phi.min(0)))] = True
                    kc = np.flatnonzero(km)
                n = len(kc)
                remap = np.full(len(posed), -1, np.int64)
                remap[kc] = np.arange(n)
                e = remap[z['edges']]
                e = e[:, (e >= 0).all(0)]
                seg = torch.as_tensor(z['seg'][kc].astype(np.int64))
                side = torch.as_tensor(z['side'][kc].astype(np.int64))
                a = torch.as_tensor(z['area'][kc])
                self.static.append(torch.cat([torch.as_tensor(z['canon'][kc]) / 50.0, nn.functional.one_hot(seg, 16).float(),
                                              nn.functional.one_hot(side, 5).float(), torch.as_tensor(z['normal'][kc]),
                                              torch.as_tensor(z['thick'][kc])[:, None] / 5.0,
                                              torch.log(a.clamp(min=1e-3))[:, None] / 2.0], 1).half().to(device))
                self.posed.append(torch.as_tensor(posed[kc]).to(device))
                self.canon.append(torch.as_tensor(z['canon'][kc]).to(device))
                self.rot.append(torch.as_tensor(z['rot'][kc]).half().to(device))
                self.area.append(a.to(device))
                self.edges.append(torch.as_tensor(e.astype(np.int32)).to(device))
                self.dpos.append(torch.as_tensor(dpos[:, kc]) if dpos is not None else None)
                self.rseg.append(torch.as_tensor(z['rseg'][:K]).float().to(device) if dpos is not None else None)
                self.seg.append(seg.to(device) if dpos is not None else None)
                # per step: phi (1), nobj (3), slip (3) | targets u (3), p (1), tau (3), normal-force direction (3)
                dyn = np.concatenate([z['phi'][:K, kc, None].astype(np.float16), z['nobj'][:K, kc], z['slip'][:K, kc],
                                      z['u'][:K, kc], p[:K, kc, None].astype(np.float16).clip(max=6e4),
                                      z['tau'][:K, kc].astype(np.float16).clip(-6e4, 6e4), z['fdir'][:K, kc]], 2)
                self.dyn.append(torch.as_tensor(dyn))
                self.meta.append(dict(cid=int(z['case']), K=K, n=n, mu=float(z['mu']), joint=int(z['joint']),
                                      side=int(z['side_c']), obj=str(z['object']),
                                      force=torch.as_tensor(z['force'][:K])))
                n_nodes += n
                n_edges += self.edges[-1].shape[1]
            except Exception as e:
                print(f'skip {f}: {e!r}', flush=True)
            if (i + 1) % 2000 == 0:
                print(f'  loaded {i + 1} / {len(files)} ({time.perf_counter() - tic:.0f} s)', flush=True)
        print(f'store: {self.cut_steps} broken states cut', flush=True)
        print(f'store: {len(self.meta)} contacts, {n_nodes} nodes, {n_edges} edges', flush=True)

    def split(self):
        tr = [i for i, m in enumerate(self.meta) if m['cid'] % TEST_EVERY != 0]
        te = [i for i, m in enumerate(self.meta) if m['cid'] % TEST_EVERY == 0]
        return tr, te


def posed_at(st, c, k):
    """Posed rigid skin (mm) and segment rotations of contact c at step k."""
    if st.dpos[c] is None:
        return st.posed[c], st.rot[c]
    return st.posed[c] + st.dpos[c][k].to(st.posed[c].device, non_blocking=True).float(), \
        st.rseg[c][k][st.seg[c]].half()


def crop(st, c, phi, k):
    """Nodes of contact c within CROP_MM of the skin closer than 1 mm to the object at step k."""
    seeds = torch.nonzero(phi < 1.0).flatten()
    if len(seeds) == 0:
        seeds = phi.argmin()[None]
    P = posed_at(st, c, k)[0]
    P = P - P[seeds].mean(0)                       # a local origin keeps the float32 distances accurate far from the origin
    d = torch.cdist(P, P[seeds]).amin(1) if len(seeds) <= 4096 else \
        torch.cat([torch.cdist(P, P[seeds[i:i + 4096]]).amin(1, keepdim=True) for i in range(0, len(seeds), 4096)], 1).amin(1)
    return torch.nonzero(d < CROP_MM).flatten()


def batch(st, items):
    """One batch of (contact, step) items: the cropped graphs joined, their inputs, targets and loss weights."""
    dev = st.device
    dyns, eis, mus, stat, posed, canon, rot, area, gid, keeps, fpk = [], [], [], [], [], [], [], [], [], [], []
    off = 0
    for c, k in items:
        d = st.dyn[c][k].to(dev, non_blocking=True).float()                                       # (n, 17)
        e = st.edges[c].long()
        n = len(d)
        P_c, R_c = posed_at(st, c, k)
        keep = crop(st, c, d[:, 0], k)
        new = torch.full((n,), -1, dtype=torch.long, device=dev)
        new[keep] = torch.arange(len(keep), device=dev)
        e = new[e]
        e = e[:, (e >= 0).all(0)]
        d = d[keep]
        dyns.append(d)
        eis.append(e + off)
        mus.append(torch.full((len(keep),), st.meta[c]['mu'], device=dev))
        stat.append(st.static[c][keep])
        posed.append(P_c[keep])
        canon.append(st.canon[c][keep])
        rot.append(R_c[keep])
        area.append(st.area[c][keep])
        gid.append(torch.full((len(keep),), len(gid), dtype=torch.long, device=dev))
        keeps.append(keep)
        fpk.append(float(st.meta[c]['force'].norm(dim=1).max()))
        off += len(keep)
    dyn, ei, mu = torch.cat(dyns), torch.cat(eis, 1), torch.cat(mus)
    P, C, Rr, A = torch.cat(posed), torch.cat(canon), torch.cat(rot).float(), torch.cat(area)
    phi = dyn[:, 0]
    x = torch.cat([torch.cat(stat).float(), phi.clamp(-8, 4)[:, None] / 2.0, (phi < 0).float()[:, None],
                   torch.exp(-phi.clamp(min=0) / 0.5)[:, None], dyn[:, 1:4] * (phi < 4).float()[:, None],
                   dyn[:, 4:7] / 2.0, mu[:, None]], 1)
    dst, src = ei[0], ei[1]
    rel = P[src] - P[dst]
    rel_l = torch.einsum('eji,ej->ei', Rr[dst], rel)
    relc = C[src] - C[dst]
    dphi = (phi[src] - phi[dst]).clamp(-8, 8)[:, None] / 2.0
    ef = torch.cat([rel_l / 3.0, rel_l.norm(dim=1, keepdim=True) / 3.0, relc / 3.0, dphi], 1)
    y = dyn[:, 7:17]                                  # u (3) mm, p (1) kPa, tau (3) kPa, normal-force direction (3)
    w = 1.0 + 9.0 * ((phi < 2.0) | (y[:, 3] > 0)).float()
    return dict(x=x, ei=ei, ef=ef, y=y, w=w, area=A, nobj=dyn[:, 1:4], rot=Rr, phi=phi, n_graphs=len(items),
                gid=torch.cat(gid), keep=keeps, fpk=torch.as_tensor(fpk, device=dev))


# ------------------------------------------------------------------------------------------------ model
def mlp(i, h, o, ln=True, depth=3):
    layers = [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o)] if depth == 3 else \
        [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o)]
    if ln:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


class GNN(nn.Module):
    """Encode, `layers` residual message-passing layers (edge and node updates), decode to 10 outputs per node."""

    def __init__(self, hidden, layers, n_in=N_IN):
        super().__init__()
        self.enc_n = mlp(n_in, hidden, hidden)
        self.enc_e = mlp(N_EDGE, hidden, hidden)
        self.edge = nn.ModuleList([mlp(3 * hidden, hidden, hidden, depth=2) for _ in range(layers)])
        self.node = nn.ModuleList([mlp(2 * hidden, hidden, hidden, depth=2) for _ in range(layers)])
        self.dec = mlp(hidden, hidden, 10, ln=False)

    def forward(self, x, ei, ef, *, sorted_edges=False):
        h = self.enc_n(x)
        e = self.enc_e(ef)
        dst, src = ei[0], ei[1]
        # Only the inference graph builders guarantee ordered destination IDs.
        starts = segments(e, dst, len(h)) if sorted_edges and not self.training else None
        for fe, fn in zip(self.edge, self.node):
            if starts is None:
                e = e + fe(torch.cat([e, h[dst], h[src]], 1))
                agg = torch.zeros(h.shape, dtype=torch.float32, device=h.device).index_add_(0, dst, e.float())
            else:
                linear, activation, output, norm = fe
                hidden = project(linear, activation, e, h, dst, src)
                projected = output(hidden)
                del hidden
                update = norm(projected)
                del projected
                e, agg = add_and_sum(e, update, starts, dst, h)
                del update
            h = h + fn(torch.cat([h, agg.to(h.dtype)], 1))
        return self.dec(h)


P0 = 10.0                         # kPa: pressure output t = log(1 + p / P0)
U0, T0 = 0.5, 3.0                 # mm, kPa: displacement and friction output units


def decode(o):
    """Network outputs -> (u mm, p kPa, tau kPa, unit direction of the normal traction), canonical frame."""
    d = o[:, 7:10]
    return (o[:, :3] * U0, P0 * torch.expm1(o[:, 3].clamp(max=12.0)).clamp(min=0.0), o[:, 4:7] * T0,
            d / d.norm(dim=1, keepdim=True).clamp(min=1e-6))


def graph_forces(p, tau, ndir, b):
    """Total force of each graph (posed hand frame, N) from per-node pressure / friction / normal direction."""
    f = torch.einsum('nij,nj->ni', b['rot'], p[:, None] * ndir + tau) * b['area'][:, None] * 1e-3
    return torch.zeros((b['n_graphs'], 3), device=f.device, dtype=f.dtype).index_add_(0, b['gid'], f)


def node_loss(o, b):
    """Per-vertex terms: displacement, log pressure, friction (Huber) and normal-traction direction, weighted."""
    y = b['y']
    lu = ((o[:, :3] - y[:, :3] / U0) ** 2).sum(1)
    lp = (o[:, 3] - torch.log1p(y[:, 3].clamp(min=0) / P0)) ** 2
    lt = nn.functional.huber_loss(o[:, 4:7], y[:, 4:7] / T0, reduction='none', delta=1.0).sum(1)
    d = o[:, 7:10]
    cos = (d * y[:, 7:10]).sum(1) / d.norm(dim=1).clamp(min=1e-6)
    ld = (1.0 - cos) * torch.log1p(y[:, 3].clamp(min=0) / P0) * (y[:, 3] > 1.0).float()
    per = lu + 4.0 * lp + lt + 4.0 * ld
    return (per * b['w']).sum() / b['w'].sum()


def loss_fn(o, b, force_w, pen_w, f0=0.05, pen_tol=0.05):
    """node_loss + force_w x the total-force error relative to the contact's largest force (F_peak^2 + f0^2) +
    pen_w x the squared depth (in U0) by which the predicted skin lies more than pen_tol mm deeper in the object than
    the target, over the loaded vertices."""
    if not (force_w or pen_w):
        return node_loss(o, b)
    y = b['y']
    u_p, p_p, t_p, d_p = decode(o)
    extra = 0.0
    if force_w:
        Fp = graph_forces(p_p, t_p, d_p, b)
        Ft = graph_forces(y[:, 3].clamp(min=0), y[:, 4:7], y[:, 7:10], b)
        lf = ((Fp - Ft) ** 2).sum(1) / (b['fpk'] ** 2 + f0 ** 2)
        extra = extra + force_w * lf.clamp(max=100.0).mean()
    if pen_w:
        loaded = y[:, 3] > 2.0
        if loaded.any():
            deeper = (((y[:, :3] - u_p) * b['nobj']).sum(1) - pen_tol).clamp(min=0.0)[loaded]
            extra = extra + pen_w * (deeper / U0).pow(2).mean()
    return node_loss(o, b) + extra


# ------------------------------------------------------------------------------------------------ train
def case_id(f):
    stem = Path(f).stem.split('_')[0]
    return int(stem[4:]) if stem.startswith('case') else 10_000_000 + int(stem[1:])


def data_files(dirs, test_only=False):
    """The shards of the given folders, sorted; test_only: the held-out ones."""
    files = sorted(f for d in dirs for f in glob.glob(str(Path(d) / '*.npz')))
    if test_only:
        files = [f for f in files if case_id(f) % TEST_EVERY == 0]
    return files


def train(data, init, ckpt_file, log_file, epochs, lr, batch_size, force_w, pen_w, device, seed=0):
    """Fine-tune the network of checkpoint `init` on the shards of the folders `data` (one-cycle AdamW, bf16 on the
    GPU); after every epoch the validation loss goes to log_file and the network to ckpt_file."""
    torch.manual_seed(seed)
    st = Store(data_files(data), device)
    tr, te = st.split()
    print(f'{len(tr)} training contacts ({sum(st.meta[i]["K"] for i in tr)} states), {len(te)} held out', flush=True)
    ck0 = torch.load(init, map_location=device, weights_only=True)
    hidden, layers = ck0['hidden'], ck0['layers']
    net = GNN(hidden, layers, N_IN).to(device)
    net.load_state_dict(ck0['model'])
    print(f'initialised from {init}', flush=True)
    print(f'model: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters', flush=True)
    model = torch.compile(net, dynamic=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    items = [(c, k) for c in tr for k in range(st.meta[c]['K'])]
    steps_per_epoch = len(items) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_per_epoch * epochs, pct_start=0.05)
    Path(ckpt_file).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # validation: held-out contacts of a rigidly moving hand and held-out closing grasps
    closing = lambda c: st.dpos[c] is not None
    val_cases = [c for c in te if not closing(c)][:300] + [c for c in te if closing(c)][:100]
    val_items = [(c, k) for c in val_cases for k in range(0, st.meta[c]['K'], 4)]
    log = []
    for ep in range(epochs):
        perm = rng.permutation(len(items))
        model.train()
        tic = time.perf_counter()
        run = 0.0
        for bi in range(steps_per_epoch):
            b = batch(st, [items[j] for j in perm[bi * batch_size:(bi + 1) * batch_size]])
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                o = model(b['x'], b['ei'], b['ef'])
            loss = loss_fn(o.float(), b, force_w, pen_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss)
            if (bi + 1) % 500 == 0:
                print(f'  epoch {ep} batch {bi + 1}/{steps_per_epoch}: loss {run / 500:.4f}, '
                      f'{(time.perf_counter() - tic) / (bi + 1) * 1e3:.0f} ms/batch', flush=True)
                run = 0.0
        vl = validate(model, st, val_items, batch_size, force_w, pen_w)
        log.append(dict(epoch=ep, val_loss=vl, seconds=time.perf_counter() - tic))
        print(f'epoch {ep}: validation loss {vl:.4f} ({time.perf_counter() - tic:.0f} s)', flush=True)
        torch.save(dict(model=net.state_dict(), hidden=hidden, layers=layers, n_in=N_IN, crop=CROP_MM,
                        data=[str(d) for d in data], force_w=force_w, pen_w=pen_w), ckpt_file)
        Path(log_file).write_text(json.dumps(log, indent=1), encoding='utf-8')
    return net


@torch.no_grad()
def validate(model, st, items, bs, force_w, pen_w):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(items), bs):
        b = batch(st, items[i:i + bs])
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=st.device.type == 'cuda'):
            o = model(b['x'], b['ei'], b['ef'])
        tot += float(loss_fn(o.float(), b, force_w, pen_w)) * len(items[i:i + bs])
        n += len(items[i:i + bs])
    model.train()
    return tot / max(n, 1)


# ------------------------------------------------------------------------------------------------ eval
def forces(p, tau, ndir, rot, area):
    """Total force on the hand (posed hand frame, N) from per-node pressure (kPa) along the normal-traction direction
    and friction traction (kPa), both canonical: rotated back with each node's segment rotation."""
    f_c = (p[:, None] * ndir + tau) * area[:, None] * 1e-3                        # canonical, N (kPa * mm2 = mN)
    return torch.einsum('nij,nj->ni', rot, f_c).sum(0)


def fit_baseline(st, tr):
    """Rigid-overlap baseline: per segment the stiffness k (kPa/mm) of p = k * overlap, least squares on the training
    contacts."""
    dev = st.device
    num, den = torch.zeros(16, device=dev), torch.zeros(16, device=dev)
    for c in tr[:3000]:
        seg = st.static[c][:, 3:19].float().argmax(1)
        for k in range(0, st.meta[c]['K'], 3):
            d = st.dyn[c][k].to(dev).float()
            ov = (-d[:, 0]).clamp(min=0)
            pk = d[:, 10]                                    # dyn columns: phi, nobj 3, slip 3, u 3, p, tau 3
            num.index_add_(0, seg, ov * pk)
            den.index_add_(0, seg, ov * ov)
    return (num / den.clamp(min=1e-12)).cpu().numpy()


@torch.no_grad()
def evaluate(net, data, split, baseline_from, out_file, device):
    """Force, contact-area, pressure and displacement errors of `net` per held-out contact of the folders `data`
    (split 'test': the held-out contacts; 'all': every contact, for a test set of its own), against the rigid-overlap
    baseline fitted on the folders `baseline_from`; rows, medians and groups (segment, side, object) to out_file."""
    model = net.eval()
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    st = Store(data_files(data, test_only=split == 'test'), device)
    tr, te = st.split()
    st_b = Store(data_files(baseline_from)[:1500], device)
    kseg = fit_baseline(st_b, st_b.split()[0])
    del st_b
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if split == 'all':
        te = list(range(len(st.meta)))
    kt = torch.as_tensor(kseg, device=device, dtype=torch.float32)
    print('baseline stiffness per segment (kPa/mm): ' + ', '.join(f'{SEG_NAMES[j]} {kseg[j]:.1f}' for j in range(16)),
          flush=True)
    rows, t_net = [], []
    for c in te:
        m = st.meta[c]
        Fpk = float(m['force'].norm(dim=1).max())
        if Fpk < 0.02:
            continue
        ers = defaultdict(list)
        for k in range(m['K']):
            b = batch(st, [(c, k)])
            sync()
            tic = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                o = model(b['x'], b['ei'], b['ef'])
            sync()
            t_net.append(time.perf_counter() - tic)
            u_p, p_p, t_p, d_p = decode(o.float())
            y = b['y']
            u_t, p_t, t_t, d_t = y[:, :3], y[:, 3], y[:, 4:7], y[:, 7:10]
            F_t = m['force'][k].to(device)
            F_p = forces(p_p, t_p, d_p, b['rot'], b['area'])
            F_o = forces(p_t, t_t, d_t, b['rot'], b['area'])                    # stored tractions (consistency check)
            F_n = forces(p_p, t_p, b['nobj'], b['rot'], b['area'])              # predicted p along the rigid-skin normal
            seg = b['x'][:, 3:19].argmax(1)                  # the crop's segments (static input one-hot)
            p_b = kt[seg] * (-b['phi']).clamp(min=0)
            F_b = forces(p_b, torch.zeros_like(t_p), b['nobj'], b['rot'], b['area'])
            A = b['area']
            thr = lambda p: p > max(1.0, 0.01 * float(p.max()))
            ers['F'].append(float((F_p - F_t).norm()) / Fpk)
            ers['F_oracle'].append(float((F_o - F_t).norm()) / Fpk)
            ers['F_nobj'].append(float((F_n - F_t).norm()) / Fpk)
            ers['F_base'].append(float((F_b - F_t).norm()) / Fpk)
            ers['area'].append((float(A[thr(p_p)].sum()), float(A[thr(p_t)].sum()), float(A[thr(p_b)].sum())))
            loaded = p_t > 1.0
            if loaded.any():
                ers['p_rel'].append(float((p_p - p_t)[loaded].norm() / p_t[loaded].norm()))
                ers['p_rel_base'].append(float((p_b - p_t)[loaded].norm() / p_t[loaded].norm()))
                ers['u_max_contact'].append(float((u_p - u_t)[loaded].norm(dim=1).max()))
                dn = ((u_p - u_t) * b['nobj']).sum(1)[loaded]       # < 0: predicted deeper inside than the FEM
                ers['pen_frac'].append(float((dn < -0.3).float().mean()))
                ers['pen_p10'].append(float(torch.quantile(dn, 0.1)) if len(dn) > 1 else float(dn.min()))
            ers['u_rmse'].append(float((u_p - u_t).norm(dim=1).pow(2).mean().sqrt()))
            ers['u_max'].append(float((u_p - u_t).norm(dim=1).max()))
        apk = max(max(x[1] for x in ers['area']), 1e-6)
        rows.append(dict(case=m['cid'], joint=m['joint'], side=m['side'], obj=m['obj'], steps=m['K'], peak_force=Fpk,
                         F_err_mean=float(np.mean(ers['F'])), F_err_max=float(np.max(ers['F'])),
                         F_base_mean=float(np.mean(ers['F_base'])), F_base_max=float(np.max(ers['F_base'])),
                         F_oracle_mean=float(np.mean(ers['F_oracle'])), F_nobj_mean=float(np.mean(ers['F_nobj'])),
                         area_err_mean=float(np.mean([abs(x[0] - x[1]) for x in ers['area']]) / apk),
                         area_base_mean=float(np.mean([abs(x[2] - x[1]) for x in ers['area']]) / apk),
                         p_rel_mean=float(np.mean(ers['p_rel'])) if ers['p_rel'] else None,
                         p_rel_base_mean=float(np.mean(ers['p_rel_base'])) if ers['p_rel_base'] else None,
                         u_max_contact=float(np.max(ers['u_max_contact'])) if ers['u_max_contact'] else None,
                         u_rmse=float(np.mean(ers['u_rmse'])), u_max=float(np.max(ers['u_max'])),
                         pen_frac=float(np.mean(ers['pen_frac'])) if ers['pen_frac'] else None,
                         pen_p10=float(np.mean(ers['pen_p10'])) if ers['pen_p10'] else None))
    med = lambda k: float(np.median([r[k] for r in rows if r[k] is not None]))
    summary = dict(cases=len(rows), F_err_mean_median=med('F_err_mean'), F_err_max_median=med('F_err_max'),
                   F_base_mean_median=med('F_base_mean'), F_oracle_mean_median=med('F_oracle_mean'),
                   F_nobj_mean_median=med('F_nobj_mean'),
                   area_err_median=med('area_err_mean'), area_base_median=med('area_base_mean'),
                   p_rel_median=med('p_rel_mean'), p_rel_base_median=med('p_rel_base_mean'),
                   u_max_contact_median_mm=med('u_max_contact'), u_rmse_median_mm=med('u_rmse'),
                   pen_frac_median=med('pen_frac'), pen_p10_median_mm=med('pen_p10'),
                   net_ms_median=1e3 * float(np.median(t_net)),
                   nodes_median=float(np.median([st.meta[c]['n'] for c in te])))
    by = {}
    for key, names in (('joint', SEG_NAMES), ('side', SIDES), ('obj', None)):
        groups = defaultdict(list)
        for r in rows:
            groups[names[r[key]] if names else r[key]].append(r)
        by[key] = {g: dict(n=len(v), F_err=float(np.median([r['F_err_mean'] for r in v])),
                           F_base=float(np.median([r['F_base_mean'] for r in v])),
                           area_err=float(np.median([r['area_err_mean'] for r in v]))) for g, v in groups.items()}
    print(json.dumps(summary, indent=1), flush=True)
    for key in by:
        print(f'by {key}:')
        for g, v in sorted(by[key].items(), key=lambda kv: -kv[1]['n']):
            print(f"   {g:18s} n {v['n']:4d}: force err {100 * v['F_err']:.1f} % (rigid-overlap baseline "
                  f"{100 * v['F_base']:.1f} %), area err {100 * v['area_err']:.1f} %")
    Path(out_file).write_text(json.dumps(dict(summary=summary, by=by, rows=rows, baseline_k=kseg.tolist()), indent=1), encoding='utf-8')
    return summary
