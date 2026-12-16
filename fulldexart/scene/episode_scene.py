"""An episode as the searches for a grasp and a hand see it: the object and the places to stand around it, in the solver frame."""

import json
from pathlib import Path

import numpy as np


class EpisodeScene:
    """`episode`: its folder. `case`: its solver inputs (solver_case._episode_case_bundle; hand_follows_fit tells whether the
    grasp decides the hand). `parts`: {part id: (vertices, faces)}, `actuated`: the part that moves. `atlas`: the stance atlas,
    `seed_by_id`: its places by name, `body_vertices`, `body_joints`, `body_faces`: the bodies there. `S`: the module that converts
    between the scene and the solver frame."""

    def __init__(self, episode):
        from fulldexart.body_motion import solver_case
        from fulldexart.body_motion import stance_atlas as S
        from fulldexart.scene.stance_places import load_atlas
        from fulldexart.scene.episode_object import load_object
        from fulldexart.scene.episode_frame import points_to_solver

        (self.episode, self.S) = (Path(episode), S)
        (_, self.case, _) = solver_case._episode_case_bundle(self.episode)
        self.case["hand_follows_fit"] = S.hand_follows_fit(self.episode)
        (self.atlas, bodies) = load_atlas(self.episode)
        self.seed_by_id = {seed["candidate_id"]: seed for seed in self.atlas["seeds"]}
        (self.body_vertices, self.body_joints) = (bodies["smplx_vertices"], bodies["smplx_joints"])
        self.body_faces = np.asarray(bodies["smplx_faces"], np.int64)
        self.actuated = int(json.loads((self.episode / "scenario.json").read_text(encoding="utf-8"))["actuated_pid"])
        self.parts = {
            int(pid): (points_to_solver(self.episode, v), np.asarray(f, np.int64))
            for (pid, (v, f)) in load_object(self.episode / "stage3")["part_world"].items()
            if int(pid) < 10000 and len(f)
        }
