"""The worker queue can prioritize expensive pairs without changing scoring order."""
import unittest

from fulldexart.grasp_synthesis.episode_round import _placement_order


class EpisodeOrderTests(unittest.TestCase):
    def test_gpu_distribution(self):
        from unittest.mock import patch
        from fulldexart import parallel

        def devices(n, mode='auto'):
            with (patch.object(parallel, 'visible_gpus', return_value=[('a', 48), ('b', 16), ('c', 2)]),
                  patch.object(parallel, 'fitting_jobs', return_value=n),
                  parallel.Pool(mode, ram_gb=8, gpu_gb=6.5) as pool):
                places = [pool._places.get_nowait() for _ in range(pool.at_once)]
                self.assertTrue(all(float(p[parallel.GPU_SHARE]) >= 6.5 for p in places))
                return [p['CUDA_VISIBLE_DEVICES'] for p in places]

        self.assertEqual(devices(2), ['a', 'b'])
        self.assertEqual(devices(10), ['a', 'b', 'a', 'b', 'a', 'a', 'a', 'a'])
        self.assertEqual(devices(2, mode=2), ['a', 'a'])

    def test_worker_quota(self):
        from pathlib import Path
        from unittest.mock import patch
        from fulldexart import parallel

        files = {'/proc/self/cgroup': '0::/example/job',
                 '/sys/fs/cgroup/example/job/cpu.max': 'max 100000',
                 '/sys/fs/cgroup/example/cpu.max': '450000 100000'}
        def read(path):
            if str(path) not in files:
                raise FileNotFoundError
            return files[str(path)]

        with (patch.object(Path, 'read_text', read),
              patch.object(parallel.os, 'sched_getaffinity', return_value=set(range(10))),
              patch.object(parallel, 'free_ram_gb', return_value=256)):
            self.assertEqual(parallel.fitting_jobs(8, cores=2), 2)
            files.clear()
            self.assertEqual(parallel.fitting_jobs(8, cores=2), 5)

    def test_order(self):
        jobs = [('left', 'e::small_diameter::left'), ('left', 'e::fixed_hook::left'),
                ('left', 'e::light_tool::left'), ('right', 'e::fixed_hook::right'),
                ('right', 'e::light_tool::right')]
        original = jobs.copy()
        self.assertEqual(_placement_order(jobs), [jobs[i] for i in (2, 4, 1, 3, 0)])
        self.assertEqual(original, jobs)
        self.assertEqual(_placement_order([]), [])


class ScoreReuseTests(unittest.TestCase):
    def test_first_pass_skips_only_gated_pairs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from fulldexart.grasp_synthesis.synthesis_round import Round

        cfg = Mock()
        cfg.grasp_synthesis.placement.top_k = 4
        seat = dict(kind='seated', family=1, roll=30, penetration_max_mm=4.,
                    pads_gap_mean_mm=1., hand=dict(hand_pose=[0.]))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, depth, jobs in [('blocked', 4., 0), ('clear', 0., 2)]:
                seats = {'ep::fixed_hook::left': {'all': [dict(seat, penetration_max_mm=depth)]}}
                run = Round(root, root / 'runs', 'cpu', cfg, seats=seats, scoring=False)
                run.gate = Mock(return_value=({}, None))
                run.stage = Mock()
                run.episode_round(tag, 'ep', [('fixed_hook', 'left')])
                self.assertEqual(run.stage.call_count, jobs)
                reports = list((root / 'ep/stage3').glob(f'*_{tag}_*/*.infeasible.json'))
                self.assertEqual(len(reports), 2 - jobs)

    def test_complete_partial_and_gated(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from fulldexart.grasp_synthesis.optimization_stage import candidate_id, finish_if_complete

        key = 'ep::fixed_hook::left'
        seat = dict(kind='seated', roll=30, penetration_max_mm=0., pads_gap_mean_mm=1.,
                    hand=dict(hand_pose=[0.]), adapt=dict(hand_pose=[1.]))
        rows = [dict(seat, family=i, chord_energy=i) for i in (2, 1)]
        rec = {'all': rows}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            seats = out / 'seats.json'
            seats.write_text(json.dumps({key: rec}))

            def complete(top):
                return finish_if_complete(seats, key, rec, out, 'hand_first', top, out / 'fit.log')

            def trace(row):
                d = out / candidate_id('fixed_hook', 'left', row)
                d.mkdir()
                (d / 'joint_grasp_trace.json').touch()

            trace(rows[0])
            self.assertFalse(complete(1))  # Only the lower-ranked trace exists.
            trace(rows[1])
            self.assertTrue(complete(2))
            adapted = json.loads((out / 'seats.adapted.json').read_text())
            self.assertEqual(adapted[key]['all'][0]['hand']['hand_pose'], [1.])
            for row in rows:
                row['penetration_max_mm'] = 4.
            seats.write_text(json.dumps({key: rec}))
            self.assertTrue(complete(2))
            failed = json.loads((out / 'fixed_hook__left.infeasible.json').read_text())
            self.assertEqual(failed['gate_failures']['penetration_or_collision'], 2)
