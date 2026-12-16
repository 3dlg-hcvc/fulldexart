"""The context a plan runs in: one interaction episode, the configuration, the device and seed, the input mode, and
ctx.step(name, **options), which runs one pipeline step and returns its result (a dict with 'status' and the step's outputs).

Plans name the body motion runs by short names: 'p0' the plan pass (its samples seed the key poses of the body passes), 'a' the
first body pass, '' the second, 'd' the second pass driven by the deformable hand simulation, 'r' / 'rd' the body pass and its
simulation that end where the simulated part stops. The layout maps them, the simulation inputs of each run and the
per-candidate outputs to folder names. Step results carry paths; plans pass them on to later steps as given.

The context also keeps what later steps of the same plan need without the plan passing it: the grasp candidate id and its
deformable hand inputs (from 'publish') and the hand path each body run is generated on (from 'body_pass').
"""
import importlib
from pathlib import Path

from . import steps as S

RUNS = {'p0': 'body_motion_plan', 'a': 'body_motion_first', '': 'body_motion', 'd': 'body_motion_simulated',
        'r': 'body_motion_stopped', 'rd': 'body_motion_stopped_simulated'}
SIMULATION_INPUTS = {'a': 'simulation_inputs_first', '': 'simulation_inputs', 'r': 'simulation_inputs_stopped'}
NAMES = {'roll_spec': 'hand_path_roll_spec', 'roll': 'hand_path_rolled', 'press': 'hand_path_pressed',
         'carry': 'hand_path_carried', 'stop': 'part_stop', 'deformable_hand_inputs': 'deformable_hand_inputs'}
INPUT_MODES = {
    'states': dict(layout_fixed='free', start_mode='nostart'),   # the start pose is given and the scene layout is fixed
    'scene': {},                                                  # the body walks in from its start pose in the scene
}


class Layout:
    """Output folder names of one plan run; `suffix` names a further option set run on the same episode."""

    def __init__(self, suffix=''):
        self.suffix = suffix

    def run(self, run):
        return RUNS[run] + self.suffix

    def simulation_inputs(self, run):
        return SIMULATION_INPUTS[run] + self.suffix

    def name(self, key):
        return NAMES.get(key, key) + self.suffix


class EpisodeContext:
    """The context of one interaction episode (episode_dir) under configuration cfg (fulldexart.config.load()).

    mode: 'states' (the start pose is given, ParaHome) or 'scene' (the body starts in the scene). The episode loop sets the
    non-prehensile candidates and the attempts file that the switch after the arm check reads."""

    def __init__(self, episode_dir, cfg, *, mode, device=None, seed=None, layout=None):
        if mode not in INPUT_MODES:
            raise ValueError(f"input mode {mode!r}: one of {sorted(INPUT_MODES)}")
        self.episode_dir = Path(episode_dir)
        self.cfg = cfg
        self.mode = mode
        self.device = device or cfg.runtime.device
        self.seed = cfg.runtime.seed if seed is None else seed
        self.layout = layout or Layout()
        self.steps = []                   # one entry per step: name, options, status
        self.cid = None                   # the grasp candidate of the running plan (from 'publish')
        self.deformable_hand_inputs = None
        self.hand_path_of = {}            # body run folder -> the hand path it is generated on
        self.push_candidates = []
        self.attempts_file = None

    def derive(self, episode_dir=None, suffix=''):
        """A context with the same configuration, device, seed and input mode and fresh per-plan state, on another episode
        and / or with run folders named with `suffix` (a plan's further body passes, a second episode of the same plan)."""
        ctx = type(self)(episode_dir or self.episode_dir, self.cfg, mode=self.mode, device=self.device, seed=self.seed,
                         layout=Layout(self.layout.suffix + suffix))
        ctx.steps = self.steps
        return ctx

    def step(self, name, **options):
        """Run pipeline step `name` (steps.STEPS) with these options over its defaults; returns its result."""
        res = S.STEPS[name](self, **options)
        self.steps.append(dict(step=name, options={k: _plain(v) for k, v in options.items()}, status=res.get('status', 'ok')))
        return res

    def call(self, module, function, *args, **kwargs):
        """Call a component's entry by its module name."""
        return getattr(importlib.import_module(module), function)(*args, **kwargs)

    def input_mode_options(self):
        """The body motion options of the input mode (body passes and the simulated passes; the plan pass has none)."""
        return dict(INPUT_MODES[self.mode])

    def runtime_options(self):
        """Device, seed and kernel determinism of the body motion generation."""
        return dict(device=self.device, seed=self.seed, deterministic=self.cfg.runtime.deterministic)

    def candidate_outputs(self, cid=None):
        """The per-candidate output folder of the episode (hand paths, simulation inputs, the part stop)."""
        return self.episode_dir / 'stage3' / 'continuous_grasp' / (cid or self.cid)


def _plain(v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v
