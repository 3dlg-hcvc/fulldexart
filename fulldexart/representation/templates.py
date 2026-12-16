"""Grasp templates (Sec. 3 "Representation"; supplement "Representation details").

A grasp template T = (Theta, P, Q, m, C, V, O) is a MANO hand (Theta) holding a parametric primitive (P) within a size range
(the configuration space Q), with taxonomic metadata (m) and annotations describing the semantics of the grasp: contact
regions (C), virtual finger assignments (V) and oppositions (O). The taxonomy has 52 grasp types: 32 from the GRASP
taxonomy and 20 hand configurations observed in egocentric videos, 6 of them non-prehensile; one more non-prehensile
template, the pump press, is used by the soap dispenser plan. Each template is one folder
<grasp_templates>/<name>/template.json (location: the grasp_templates entry of configs/paths.yaml) with the keys

  name                      the grasp type as the paper names it (e.g. "Duck Wrap 2-Finger")
  taxonomy        (m)       grasp_taxonomy_id: number in the GRASP taxonomy, null for the added types
                            prehensile: false for the non-prehensile configurations (push or pull without grasping)
                            coarse_type: Power | Intermediate | Precision; Push | Pull for non-prehensile configurations
                            opposition_type: Palm | Pad | Side | Mixed (prehensile grasps)
                            thumb: Abducted | Adducted;  virtual_fingers: the fingers opposing the thumb in GRASP notation
                            (e.g. 2-5); templates that hold and actuate give the hold / drive finger counts instead
                            optional typical_object and description
  hand            (Theta)   MANO pose of the right hand: betas (10), global_orient (3, axis-angle), hand_pose (45, axis-angle
                            of the 15 finger joints), transl (3), scale. The hand mesh is
                                vertices = scale * MANO(betas, global_orient, hand_pose) + transl
                            with MANO_RIGHT, no PCA and flat_hand_mean=True (`hand_mesh`). No MANO-derived geometry is
                            stored; the mesh is built from a MANO download (the mano_models entry of configs/paths.yaml).
  primitives      (P)       the primitive(s) the hand holds:
                                sphere    center, radius
                                cylinder  center, axis (unit), radius, height
                                disk      a flat cylinder: the cylinder's parameters and signed distance
                                box       a cuboid: center, rotation (3x3, rows are the box axes), half_extents (3)
                            Templates that actuate a part of an object (spray triggers, aerosol press, pump press) have two
                            primitives with part_role (base | actuated), part_labels (the object parts each one stands for)
                            and the actuated part's joint (revolute | prismatic).
  config_space    (Q)       dim_ranges: [min, max] of each size parameter (radius, height; h0, h1, h2 are the three box half
                            extents), the range within which the primitive is resized and the grasp re-optimized;
                            rotations (axis, origin, range_deg) and motion_lines (start, end, plane_normal): in-hand
                            rotations and slides of the primitive, with the virtual fingers that follow it (follower_vfs)
                            and, for two-primitive templates, the moved primitive. A missing entry means no range / motion.
  contact_regions (C)       named groups of MANO triangle indices (0..1537) that touch the primitive
  virtual_fingers (V)       name, regions (hand regions that act as one unit, ids in REGIONS) and, for templates that hold
                            and actuate, role (hold | drive)
  virtual_finger_primitive  (two-primitive templates) the primitive each virtual finger acts on
  oppositions     (O)       sets of virtual-finger indices opposed to each other (vfs); empty when none is annotated
                            (always for non-prehensile configurations). Annotations may be empty lists for a template.
  excluded_primitive_faces  triangles of the first primitive that grasp placement avoids, indexed in the primitive's mesh:
                            cylinder / disk with 40 radial segments (0-79 side, 80-119 top cap, 120-159 bottom cap), box as
                            trimesh.creation.box (12 triangles)

All positions and sizes are in the template frame, the MANO frame scaled by `scale`: one unit is 1/scale metres.
`load_template` returns a template in the layout the grasp synthesis reads (keys listed in its docstring).
"""
import json
import os

import numpy as np

from fulldexart import paths

# Hand regions of the virtual fingers: the anchor-based MANO segmentation of manotorch
# (https://github.com/lixiny/manotorch, assets/anchor/merged_vertex_assignment.txt): 15 phalanges and 2 palm regions.
REGIONS = ('thumb_proximal', 'thumb_middle', 'thumb_distal', 'index_proximal', 'index_middle', 'index_distal',
           'mid_proximal', 'mid_middle', 'mid_distal', 'ring_proximal', 'ring_middle', 'ring_distal',
           'pinky_proximal', 'pinky_middle', 'pinky_distal', 'palm_upper', 'palm_lower')
TEMPLATE_FILE = 'template.json'


def templates_root(root=None):
    """Folder of the grasp templates (`root`, else the grasp_templates entry of configs/paths.yaml)."""
    return root or paths.get('grasp_templates')


def list_templates(prehensile=None, root=None):
    """Names of all grasp templates, sorted; `prehensile` = True / False keeps only (non-)prehensile ones."""
    base = templates_root(root)
    names = sorted(n for n in os.listdir(base) if os.path.isfile(os.path.join(base, n, TEMPLATE_FILE)))
    if prehensile is None:
        return names
    return [n for n in names if read_template(n, base)['taxonomy']['prehensile'] == prehensile]


def read_template(name, root=None):
    """The template file of grasp type `name` as stored (keys in the module docstring)."""
    with open(os.path.join(templates_root(root), name, TEMPLATE_FILE), encoding='utf-8') as f:
        return json.load(f)


def load_template(name, root=None):
    """Grasp template `name` in the layout the grasp synthesis reads:

    folder          the template name
    meta            name, prehensile, power_type (= coarse_type), opposition (= opposition_type), thumb, virtual_fingers,
                    id (GRASP taxonomy number, GRASP types only), typical_object, description (when given)
    params          betas, global_orient, hand_pose, transl (float32 arrays), scale (float)
    prims           list of primitives;  config_space  dict (see the module docstring)
    contact_groups  contact regions;  virtual_fingers;  vf_primitive  {virtual finger index: primitive index}
    oppositions;    forbidden_faces  the excluded primitive faces
    """
    t = read_template(name, root)
    tax, hand = t['taxonomy'], t['hand']
    meta = {'name': t['name'], 'prehensile': tax['prehensile'], 'power_type': tax['coarse_type']}
    if tax.get('opposition_type'):
        meta['opposition'] = tax['opposition_type']
    meta.update(thumb=tax['thumb'], virtual_fingers=tax['virtual_fingers'])
    if tax.get('grasp_taxonomy_id') is not None:
        meta['id'] = tax['grasp_taxonomy_id']
    for key in ('typical_object', 'description'):
        if key in tax:
            meta[key] = tax[key]
    params = {k: np.asarray(hand[k], np.float32) for k in ('betas', 'global_orient', 'hand_pose', 'transl')}
    params['scale'] = float(hand['scale'])
    return {'folder': name, 'meta': meta, 'params': params, 'prims': t['primitives'], 'config_space': t['config_space'],
            'virtual_fingers': t['virtual_fingers'],
            'vf_primitive': dict(enumerate(t.get('virtual_finger_primitive', []))),
            'forbidden_faces': t['excluded_primitive_faces'], 'oppositions': t['oppositions'],
            'contact_groups': t['contact_regions']}


def hand_mesh(template, mano_dir=None):
    """Vertices (778, 3) and triangles (1538, 3) of a template's hand in the template frame.

    `template` is a name or a loaded template; `mano_dir` is the folder with MANO_RIGHT.pkl (default: the mano_models entry
    of configs/paths.yaml). Uses smplx: vertices = scale * MANO(betas, global_orient, hand_pose) + transl, flat hand mean.
    """
    import smplx
    import torch
    p = (load_template(template) if isinstance(template, str) else template)['params']
    model = smplx.MANO(model_path=mano_dir or paths.get('mano_models'), is_rhand=True, use_pca=False, flat_hand_mean=True)
    row = lambda k: torch.as_tensor(p[k], dtype=torch.float32).reshape(1, -1)
    with torch.no_grad():
        out = model(betas=row('betas'), global_orient=row('global_orient'), hand_pose=row('hand_pose'),
                    transl=torch.zeros(1, 3))
        vertices = float(p['scale']) * out.vertices[0] + torch.as_tensor(p['transl'], dtype=torch.float32)
    return vertices.numpy(), np.asarray(model.faces, np.int64)
