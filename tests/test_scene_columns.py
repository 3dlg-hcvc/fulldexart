import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fulldexart.scene import scene_occupancy as scene


class SceneColumnsTests(unittest.TestCase):
    def test_only_moving_parts_depend_on_door_angle(self):
        mesh = (np.array([[0., .2, 0.], [.1, .2, 0.], [0., .2, .1]]), np.array([[0, 1, 2]]))
        obj = dict(part_world={1: mesh, 2: mesh})
        with tempfile.TemporaryDirectory() as folder, patch.dict(scene._KEPT, clear=True), \
                patch('fulldexart.scene.episode_object.load_object', return_value=obj), \
                patch('fulldexart.scene.episode_frame.points_to_solver', side_effect=lambda e, v: v):
            stage = Path(folder) / 'stage3'
            stage.mkdir()
            (stage / 'articulation_state.json').write_text(json.dumps(dict(affected_pids=[2])))

            def columns(x, fill=None):
                transform = np.eye(4)
                transform[0, 3] = x
                return scene.episode_solids(folder, np.zeros(3), np.ones(3), parts_only=True,
                                            part_T=transform, leg_fill=fill)

            fixed, door = columns(0.)
            fixed2, door2 = columns(.5)
            self.assertIs(fixed, fixed2)
            self.assertAlmostEqual(door2.lo[0] - door.lo[0], .5)
            filled, _ = columns(.5, (.4, 0.))
            self.assertTrue((filled.ymin[filled.occ] == 0.).all())
            self.assertTrue((fixed.ymin[fixed.occ] > .1).all())

    def test_overlapping_columns_only_update_their_own_region(self):
        vertices = np.array([[0., .2, 0.], [.1, .2, 0.], [0., .2, .1]])
        solids = [scene.Columns(vertices + offset, np.array([[0, 1, 2]]), "triangle")
                  for offset in (0., .04, 2.)]
        axis = np.arange(-5, 20) * .02
        out = np.zeros((len(axis),) * 3, bool)
        expected = np.zeros_like(out)
        for solid in solids:
            solid.add_to_grid(out, axis, axis[::-1], axis)
            x, z = (np.floor((v - solid.lo[i]) / solid.pitch).astype(int)
                    for i, v in [(0, axis), (2, axis[::-1])])
            for i, a in enumerate(x):
                for j, b in enumerate(z):
                    if 0 <= a < solid.occ.shape[0] and 0 <= b < solid.occ.shape[1] and solid.occ[a, b]:
                        expected[i, j] |= (axis >= solid.ymin[a, b]) & (axis <= solid.ymax[a, b])
            np.testing.assert_array_equal(out, expected)
