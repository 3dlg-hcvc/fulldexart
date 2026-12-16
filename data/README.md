# Data

## grasp_templates/

One folder per grasp template (53: the 52 grasp types of the taxonomy, 32 from the GRASP taxonomy and 20 hand configurations
observed in egocentric videos, 6 of them non-prehensile; and a pump press for the soap dispenser), each with a `template.json`:

- `hand`: the MANO pose parameters of a right hand (betas, global orientation, finger pose, translation, scale). No MANO
  geometry is stored; `templates.hand_mesh` builds the mesh from a MANO download (`mano_models` in `configs/paths.yaml`).
- `primitives` and `config_space`: the parametric primitive the hand holds (cuboid, sphere, cylinder) and its size ranges.
- `taxonomy`: prehensile or not, coarse type, opposition type, thumb position, GRASP taxonomy number.
- `contact_regions`, `virtual_fingers`, `oppositions`: the annotations (MANO triangle indices, hand regions, virtual-finger
  pairs).

The format is documented in `fulldexart/representation/templates.py`.

## interaction_schemas/

The interaction schemas of the FullDexArt-Synth interactions, of its held-out categories and of the ParaHome evaluation, one
file per object category (`furniture.json` serves every furniture category). The held-out categories (bottles, soap
dispensers, aerosol cans, spray bottles) run custom interaction plans: their schemas name the plan module
(`fulldexart/pipeline/plans`) and its parameters in a `plan` node. Each schema holds the admissible grasps (from
annotated keyframes, borrowed from related interactions, or assigned manually) and the interaction plan, a graph of
pipeline modules. `category_groups.json` lists the categories that share a file or mount a
component with its own schemas (a sink cabinet's faucet). The format and the evaluation of the admissible grasps are
documented in `fulldexart/representation/schemas.py`.

```python
from fulldexart.representation import schemas, templates

templates.list_templates()                       # the 53 grasp templates
template = templates.load_template('lateral')
category, schema = schemas.get_schema('oven_open_door')
schemas.admissible_grasp_templates(schema)       # grasp types admissible for opening an oven door
```

## annotations/

- `keyframes.json`: the annotated keyframes of egocentric videos: the grasp template of the hand, the frame, the object, part
  and action, and the orientation of the measured hand where it was measured. The images are in `keyframes/`.
- `label_corrections.json`: corrected joint roles of Artiverse objects (which joint of a faucet sets the flow and which the temperature).

## keyframes/

The images of the annotated keyframes with one annotation per hand (201 keyframes, 216 hands). 150 images come from EgoFun3D;
`recover_ego_exo4d.py` adds the other 51 from your own copy of Ego-Exo4D. The fields are described in `keyframes/README.md`.

## artiverse/

`split.json`: the Artiverse objects the scene stages draw from, as `<category>/<source>-<model id>`, in the train, validation and test
split of the objects.

## part_mass/

The mass of a moving part by its category and label, for the hand simulation: bands from curated masses, and masses per area for labels
with few of them.

## motion_corpus/

The train, validation and test split of the motion clips the priors are trained on: clip identifiers and group names, no motion data
(`scripts/build_motion_corpus.py`, `scripts/build_prior_training_data.py`).

## parahome/

The ParaHome evaluation inputs; each file describes its content in its `about` field.
