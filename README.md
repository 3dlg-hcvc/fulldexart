# FullDexArt: Full-Body Dexterous Manipulation of Articulated Objects

[Denys Iliash](https://diliash.github.io/)<sup>1</sup>,
[Weikun Peng](https://willipwk.github.io/)<sup>1</sup>,
[Qirui Wu](https://qiruiw.github.io/)<sup>1</sup>,
[Sicheng He](https://hesicheng.net/)<sup>2</sup>,
[Unnat Jain](https://unnat.github.io/)<sup>2</sup>,
[Rao Fu](https://freddierao.github.io/)<sup>3</sup>,
[Manolis Savva](https://msavva.github.io/)<sup>1</sup>,
[Angel X. Chang](https://angelxuanchang.github.io/)<sup>1,4</sup>

<sup>1</sup>Simon Fraser University &nbsp; <sup>2</sup>University of California, Irvine &nbsp; <sup>3</sup>University of California, Berkeley &nbsp; <sup>4</sup>Canada-CIFAR AI Chair, Amii

[Project page](https://3dlg-hcvc.github.io/fulldexart/) · [Paper](https://arxiv.org/abs/2612.19799) · [Video](https://youtu.be/kqc4YMcqE8A) · [FullDexArt-Synth dataset](https://huggingface.co/datasets/3dlg-hcvc/fulldexart-synth) · [Checkpoints](https://huggingface.co/datasets/3dlg-hcvc/fulldexart-checkpoints)

[![A person walks up to a chest of drawers and pulls a drawer open: third-person view on the left, first-person view on the right](https://raw.githubusercontent.com/3dlg-hcvc/fulldexart/main/.github/teaser.gif)](https://youtu.be/kqc4YMcqE8A)

FullDexArt generates full-body interactions with articulated objects in furnished scenes. Given a scene, an articulated object and
an action on one of its parts (e.g. "open oven door"), it outputs a SMPL-X body trajectory that walks to the object, reaches,
grasps, manipulates the part and releases it, together with the motion of the part and the contacts and forces of the hand.

The pipeline has three stages:

1. **Grasp synthesis** (`fulldexart/grasp_synthesis`): an articulation-aware grasp affordance field on the part, a wrist comfort
   model that scores wrist poses relative to the body stance, grasp placement and scoring, and grasp optimization.
2. **Body motion synthesis** (`fulldexart/body_motion`): interaction planning (hand path and stance), a pose prior, key body poses
   and a motion prior (plan model and decoder) that generates the walk, reach, manipulation and release.
3. **Deformable hand simulation** (`fulldexart/hand_simulation`): a volumetric finite-element hand built under the MANO surface,
   with a learned contact model, simulated together with the part so that the part motion is driven by the hand's forces.

Grasps are described by **grasp templates** (the 52 grasp types of the taxonomy and a pump press for the soap dispenser; each a
MANO hand holding a parametric primitive, with contact regions, virtual fingers and oppositions) and each interaction type by an
**interaction schema** (the admissible grasps and the interaction plan). Push grasps are placed relative to a prehensile grasp on
the same part, so an interaction needs at least one prehensile template among its admissible grasps.

## Repository layout

```
configs/                 pipeline, evaluation and path configuration
data/grasp_templates/    grasp templates (hand pose parameters, primitive, annotations)
data/interaction_schemas/ interaction schemas, one file per object category
data/keyframes/          annotated keyframes of egocentric videos with the grasp of each hand
data/parahome/           ParaHome evaluation clips (identifiers) and their interaction schemas
data/                    object split, part masses, reviewed object labels and the motion corpus split (see data/README.md)
fulldexart/              the pipeline (representation, scene, grasp_synthesis, body_motion, hand_simulation, pipeline, evaluation)
scripts/                 entry points
```

## Setup

The code runs on Linux with a CUDA GPU (Python 3.10, PyTorch with CUDA). Install the dependencies with
`pip install -r requirements.txt`, then set the locations of the external assets, model weights and data in `configs/paths.yaml`
(or the environment variables listed there). The deformable hand simulation runs as a process of its own, in a second environment
with `fulldexart/hand_simulation/requirements.txt`; `hand_python` in `configs/paths.yaml` names its interpreter. Two things are built
once from your downloads: the hand model from MANO, and the posture data that the key body poses start from (how people stand when they
reach and open things) from AMASS, CIRCLE, OMOMO and ParaHome:

```
python scripts/build_hand_model.py
python scripts/build_motion_corpus.py manifest --sources amass circle omomo parahome
python scripts/build_motion_corpus.py convert --sources amass circle omomo parahome
python scripts/build_posture_data.py
```

### External assets (not redistributed here)

| Asset | Used for | Get it from |
|---|---|---|
| SMPL-X body model (and its MANO vertex correspondence file) | body motion | https://smpl-x.is.tue.mpg.de |
| MANO hand model | grasp templates, deformable hand | https://mano.is.tue.mpg.de |
| HSSD scenes | furnished scenes (`hssd_scenes`), the labels of their models (`hssd`) and their rooms (`hssd_sstk`) | [hssd-scenes](https://huggingface.co/datasets/hssd/hssd-scenes), [hssd-hab](https://huggingface.co/datasets/hssd/hssd-hab), [hssd-sstk](https://huggingface.co/datasets/hssd/hssd-sstk) |
| Artiverse objects | articulated objects | https://huggingface.co/datasets/3dlg-hcvc/artiverse |
| manotorch | one file, the hand region of each MANO vertex (`assets/anchor/merged_vertex_assignment.txt`) | https://github.com/lixiny/manotorch |
| SuperFlex (optional) | bottle interactions on further bottles: the superquadrics that seed the holding grasp (the released bottles come with the checkpoints) | https://github.com/GabrielTavernini/superflex |
| ParaHome | evaluation, posture data | https://jlogkim.github.io/parahome/ |
| SuperDex | simulation-based evaluation | https://github.com/facebookresearch/project_superdex |
| AMASS, CIRCLE, GRAB, OMOMO, BONES-SEED | training the pose prior, motion prior and wrist comfort model; AMASS, CIRCLE and OMOMO also for the posture data | [AMASS](https://amass.is.tue.mpg.de), [CIRCLE](https://github.com/Stanford-TML/circle_dataset), [GRAB](https://grab.is.tue.mpg.de), [OMOMO](https://github.com/lijiaman/omomo_release), [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) |
| SOMA-X | reading the BONES-SEED bodies (prior training) | https://github.com/NVlabs/SOMA-X |
| Kimodo | benchmark split lists of the training corpus | https://github.com/nv-tlabs/kimodo |

The grasp templates store MANO pose parameters only; the hand meshes are rebuilt from your MANO download.

### Released separately

| Item | Link |
|---|---|
| Checkpoints: wrist comfort model, pose prior, motion prior, contact networks of the deformable hand; with the superquadric decompositions of the bottles of the released interactions | https://huggingface.co/datasets/3dlg-hcvc/fulldexart-checkpoints |
| FullDexArt-Synth, the synthetic interaction dataset | https://huggingface.co/datasets/3dlg-hcvc/fulldexart-synth |

## Usage

Settings live in `configs/pipeline/*.yaml`; every script that runs the pipeline takes overrides as `section.key=value`.

Steps that do not depend on each other (the grasp templates of an episode, its two hands, several clips) run side by side on every
visible GPU, as many at once as the free main memory, the free GPU memory and the CPU cores allow. `runtime.at_once=<number>` sets
their number, `CUDA_VISIBLE_DEVICES` the GPUs.

Run the pipeline on an interaction episode (a folder with the scene, the object and the compiled interaction):

```
python scripts/run_episode.py <episode folder>
python scripts/run_episode.py <episode folder> grasp_synthesis.hand_selection=plan     # the hand the interaction plan names
```

Rebuild the scene of a FullDexArt-Synth episode from its description, as one GLB file or as an episode folder for the pipeline:

```
python scripts/rebuild_synth_scene.py --scene <episode>/scene.json --out scene.glb
python scripts/rebuild_synth_scene.py --scene <episode>/scene.json --episodes <folder>
```

Run the ParaHome evaluation (inputs: the start and end states of the part and the interaction schema; no dense trajectory). It needs
digital twins of the evaluated objects (`parahome_digital_twins` in `configs/paths.yaml`), which are not available yet:

```
python scripts/prepare_parahome.py --out <folder>                  # clips, pipeline inputs and ground truth
python scripts/run_parahome.py --work <folder>                     # predictions in <folder>/predictions
python scripts/evaluate_parahome.py --predictions <folder>/predictions --method-name FullDexArt --case own_forces --out <folder>
python scripts/evaluate_parahome.py --predictions <folder>/ground_truth --method-name GT --case pressing --out <folder>
```

Predictions are one `<clip id>.npz` per clip in the format described in `fulldexart/evaluation/parahome/predictions.py`.
Kinematic methods are replayed with `--case pressing` (fingers near the part press on it), methods that output forces with
`--case own_forces`. The simulation is deterministic on a given machine; across hardware and thread counts, rare clips near the
success threshold can change outcome.

Replay generated trajectories in simulation (the first run of each episode and the run it keeps) and print the share that succeeds:

```
python scripts/evaluate_replayability.py <episodes>
```

Train the learned models (configurations in `configs/training`):

```
python scripts/build_motion_corpus.py manifest|identities|convert|splits|qc     # SMPL-X motion corpus from the public datasets
python scripts/build_prior_training_data.py                                     # training arrays of the priors
python scripts/train_wrist_comfort.py --out <folder>
python scripts/train_pose_prior.py --out <folder>
python scripts/train_motion_decoder.py --out <folder>
python scripts/train_plan_model.py --level plan_coarse --out <folder>           # then plan_fine, body_coarse, body_fine
python scripts/train_contact_network.py --role cosimulation --data <folder> --out <folder>
```

## Citation

```bibtex
@article{iliash2026fulldexart,
  title   = {FullDexArt: Full-Body Dexterous Manipulation of Articulated Objects},
  author  = {Iliash, Denys and Peng, Weikun and Wu, Qirui and He, Sicheng and Jain, Unnat and Fu, Rao and Savva, Manolis and Chang, Angel X.},
  journal = {arXiv preprint arXiv:2612.19799},
  year    = {2026}
}
```

## License

The code and the data in this repository are released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0, see `LICENSE`). External assets and models keep their own licenses (see the table above). The checkpoints follow the licenses of the data they were trained on.
