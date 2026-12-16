# Annotated keyframes

201 keyframes of egocentric videos, annotated with the grasp each hand makes on an articulated object. They cover 32 grasp types,
16 object categories and 34 distinct parts.

- `images/`: the 150 keyframes from EgoFun3D, 1408 x 1408. Faces that show in reflections are blurred.
- `keyframes.json`: the annotations of all 201 keyframes, with one entry per annotated hand (216 entries).
- `recover_ego_exo4d.py`: adds the other 51 images from your own copy of Ego-Exo4D.

| Field | |
|---|---|
| `ids` | the ids of the entry in `data/annotations/keyframes.json` |
| `image` | the image of the keyframe |
| `source` | EgoFun3D or Ego-Exo4D |
| `hand`, `hands_involved` | the annotated hand, and how many hands take part in the interaction |
| `grasp_template` | the grasp type, a folder of `data/grasp_templates` |
| `object_category`, `part`, `action` | the object, the part the hand acts on, and the action (null where not annotated) |
| `interaction` | the interaction schema in `data/interaction_schemas` that the keyframe demonstrates, or null |
| `description` | what the person does (EgoFun3D only) |
| `hand_frame` | 3 x 3 orientation of the hand relative to gravity and the viewing direction: its columns are the lateral axis, the palm normal and the finger direction of a right hand; null where the hand was not measured |
| `ego_exo4d` | for a keyframe of Ego-Exo4D: its take, the video in the folder of the take and the frame (counted from 0, 30 fps); otherwise null |

## Images of Ego-Exo4D

The license of [Ego-Exo4D](https://ego-exo4d-data.org) does not allow us to share its images. Once you have
[access](https://docs.ego-exo4d-data.org/getting-started/) and `ffmpeg`:

```
python data/keyframes/recover_ego_exo4d.py --uids                     # prints the command that downloads the 27 takes
python data/keyframes/recover_ego_exo4d.py <Ego-Exo4D folder>/takes   # writes the 51 images to images/
```

## License

CC BY-NC 4.0, as the rest of the repository. If you use the keyframes, please also cite [EgoFun3D](https://arxiv.org/abs/2604.11038)
and [Ego-Exo4D](https://arxiv.org/abs/2311.18259).
