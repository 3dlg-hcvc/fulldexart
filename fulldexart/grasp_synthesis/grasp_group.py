"""The grasped part's rigid group of an episode (stage3/grasp_group.json): per grasped part (each placement candidate's feature
part) every part of the episode that moves rigidly with it. The grasped part is the rigid group: the grasp optimization's
other-parts term leaves the whole group out, not the feature part alone.

The group, in the episode's part ids:
  * the feature's coarse owner: itself for a coarse part; for a fine sub-part (10000 + k) the coarse part holding most of its
    faces (fine parts are carved from coarse parts: the same triangles);
  * the part that moves it: the first part with its own joint up the affordance field's carried-by chain
    (affordance_field.carriers), and that part's rigid group (affordance_field.rigid_group), the definition the
    affordance field uses, so placements and optimizations see one grasped part;
  * every fine sub-part whose coarse owner is in the group.
A feature on a part nothing moves (a static body) gets no entry: the feature part alone is left out.

    python -m fulldexart.grasp_synthesis.grasp_group <episode dir> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def fine_owners(asset):
    """fine id (10000 + k) -> the coarse part holding most of its faces."""
    from fulldexart.scene import segmented_glb
    g = segmented_glb.load(asset.segmented_glb)
    fine = getattr(g, 'fine_segmentation_map', None)
    if fine is None:
        return {}
    coarse, fine = np.asarray(g.segmentation_map, int), np.asarray(fine, int)
    out = {}
    for k in np.unique(fine):
        labels, counts = np.unique(coarse[fine == k], return_counts=True)
        out[int(k) + 10000] = int(labels[np.argmax(counts)])
    return out


def rigid_groups(ep):
    """-> ({feature part: [its rigid group]}, {feature part: how the group was found}) of an episode folder."""
    from fulldexart.grasp_synthesis import affordance_field as COR
    from fulldexart.scene import part_obstruction as O
    from fulldexart.scene.asset import ArtiverseAsset
    from fulldexart.scene.config import asset_collection
    ep = Path(ep)
    idn = json.loads((ep / 'episode_identity.json').read_text(encoding='utf-8'))
    rep = json.loads((ep / 'stage3' / 'grasp_retargeting.json').read_text(encoding='utf-8')) if (ep / 'stage3' / 'grasp_retargeting.json').exists() else {}
    place = json.loads((ep / 'stage3' / 'grasp_placement.json').read_text(encoding='utf-8')) if (ep / 'stage3' / 'grasp_placement.json').exists() else {}
    feats = sorted({int(c['feature_pid']) for r in (rep, place) for c in r.get('candidates', []) if c.get('feature_pid') is not None})
    pids = {int(x) for x in np.load(ep / 'stage3' / 'articulated_object_parts.npz', allow_pickle=True)['pids']}
    assets = asset_collection(ep)
    a = O.Asset(idn['category'], idn['asset_source'], idn['model_id'], assets=assets)
    owners = fine_owners(ArtiverseAsset(idn['category'], idn['asset_source'], idn['model_id'], assets=assets))
    parent = COR.carriers(a)

    def mover(q):
        seen = set()
        while q is not None and q not in seen:
            if O._actuated(a.own.get(q, [])):
                return q
            seen.add(q)
            q = parent.get(q)
        return None

    groups, why = {}, {}
    for f in feats:
        c = owners.get(f) if f >= 10000 else f
        m = mover(c) if c is not None else None
        if m is None:
            why[str(f)] = f'no moving part carries it (coarse owner {c})'
            continue
        coarse = set(COR.rigid_group(a, m))
        group = (coarse | {k for k, o in owners.items() if o in coarse} | {f}) & pids
        groups[str(f)] = sorted(group)
        why[str(f)] = f'coarse owner {c}, moved by {m}, rigid group {sorted(coarse)}'
    return groups, why


def write(ep):
    """Write <episode>/stage3/grasp_group.json. -> {feature part: [its rigid group]}."""
    ep = Path(ep)
    groups, why = rigid_groups(ep)
    out = dict(groups, _note=dict(definition='the rigid group of the part that moves the feature, with their fine sub-parts',
                                  per_feature=why))
    (ep / 'stage3' / 'grasp_group.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    return groups


if __name__ == '__main__':
    for e in sys.argv[1:]:
        print(Path(e).name, write(e))
