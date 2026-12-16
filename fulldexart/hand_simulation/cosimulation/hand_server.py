"""The deformable hand simulation (hand-part co-simulation) of one interaction, as a server stepped frame by frame.

The simulation runs in its own process in the hand runtime (paths entry `hand_python`); the body motion generation steps it
frame by frame and the arm follows the simulated hand. One JSON request per line on stdin, one JSON answer per line on stdout
(the simulation's logs go to stderr):

    python -m fulldexart.hand_simulation.cosimulation.hand_server --bundle <simulation inputs> [options]

The first line written is {"ready": true, "contact_segment": [m0, m1], "is_rhand": ..., "root": ...}, with "approach_segment"
[fa, m0] and "release_segment" [m1, m1 + release_frames] when the call has them; or {"error": "<type>: <message>"} when the
simulation cannot start (a missing input, see bundle.check_inputs), and the process ends. Requests:
    {"frame": f, ...}        step frame f (frames in order from the first simulated frame); optional 4 x 4 world poses:
                             palm_T_world (the caller's palm), forearm_T_world, palm_ref_T_world (the palm at the contact's
                             first frame) and the lists palm_ahead_T_world / palm_path_T_world; the answer is the frame's
                             record (stepper.FollowStepper.step; arrays as nested lists)
    {"cmd": "plan_approach", "palms_T_world": [...], "palm_ref_T_world": ..., "budget_s": 60}
                             the approach planned from the body's palms over the approach frames; answers palms_T_world (the
                             planned palms), chosen (the start candidate, its violation) and seconds
    {"cmd": "save", "out": <dir>}   report.json and follow.npz of the frames stepped so far
    {"cmd": "quit"}
A failed request answers {"error": "<type>: <message>"}; the simulation's state is then undefined (start a new process).

start() runs the server from the main environment and returns a HandServer (request / save / stop).
"""

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from fulldexart import config, paths
from fulldexart.parallel import limit_gpu_memory

BEHAVIOURS = (
    'press_load',
    'start_depenetration',
    'normal_first_release',
    'approach_clearance',
    'release_reach',
    'part_free',
    'release_at_rest',
    'angle_from_previous',
    'press_need',
    'release_body_turn',
)


GPU_GB = 6                   # what the simulation process takes of the GPU's memory at most


# ------------------------------------------------------------------------------------------------ main environment side
class HandServer:
    """The simulation process of one interaction: `ready` holds its first line; request() sends one request and returns its
    answer."""

    def __init__(self, argv, env, log=None):
        limit_gpu_memory(leave_gb=GPU_GB)               # the simulation runs on the same GPU
        self._log = open(log, 'w', encoding='utf-8') if log else subprocess.DEVNULL
        self._proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, env=env, cwd=paths.REPO, encoding='utf-8'
        )
        line = self._proc.stdout.readline()
        if not line:
            self.stop()
            raise RuntimeError(
                f'the hand simulation exited before it was ready (exit code {self._proc.returncode})'
                + (f'; log: {log}' if log else '')
            )
        self.ready = json.loads(line)
        if 'error' in self.ready:
            self.stop()
            raise RuntimeError(f"the hand simulation did not start: {self.ready['error']}" + (f' (log: {log})' if log else ''))

    def request(self, obj):
        """one request -> its answer (a failed request answers {'error': ...})."""
        try:
            self._proc.stdin.write(json.dumps(obj) + '\n')
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            return {'error': f'{type(exc).__name__}: {exc}'}
        if not line:
            return {'error': f'the hand simulation exited (exit code {self._proc.poll()})'}
        return json.loads(line)

    def save(self, out):
        """writes the simulation record of the frames stepped so far to `out`; returns the path of its report.json."""
        ans = self.request({'cmd': 'save', 'out': str(out)})
        if 'error' in ans:
            raise RuntimeError(ans['error'])
        return Path(out) / 'report.json'

    def stop(self, timeout=120):
        """ends the process; returns its exit code."""
        if self._proc.poll() is None:
            self.request({'cmd': 'quit'})
            try:
                self._proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        limit_gpu_memory()
        if self._log is not subprocess.DEVNULL:
            self._log.close()
        return self._proc.returncode


POSTURE_TABLE = os.path.join(paths.REPO, 'configs', 'hand_simulation', 'posture_reference.yaml')


def posture_reference(bundle_dir, table_file=POSTURE_TABLE):
    """The finger posture reference of an interaction: the table's entry for its task kind (the second field of the episode
    name), else 'default'."""
    with open(table_file, encoding='utf-8') as fh:
        table = yaml.safe_load(fh)
    name = str(json.loads((Path(bundle_dir) / 'seat.json').read_text(encoding='utf-8')).get('episode') or '')
    parts = name.split('__')
    return table.get(parts[1], table['default']) if len(parts) > 1 else table['default']


def start(bundle_dir, cfg=None, log=None, threads=4, **options):
    """Starts the deformable hand simulation on its inputs `bundle_dir` (bundle_inputs.run). The ten behaviours come
    from cfg's hand_simulation section (fulldexart.config.load() when cfg is None), the posture reference from
    configs/hand_simulation/posture_reference.yaml; `options` are the server's command-line options by name (e.g.
    mode='kinematic', compliant=False, release_frames=24, hold_path=...) and take precedence; an option left out keeps its
    default. `threads`: CPU threads of the solver (the results depend on them). Returns the HandServer."""
    hs = (config.load() if cfg is None else cfg).hand_simulation
    opts = {k: bool(hs[k]) for k in BEHAVIOURS}
    opts['posture_reference'] = posture_reference(bundle_dir)
    opts.update(options)
    argv = [
        paths.get('hand_python'),
        '-u',
        '-m',
        'fulldexart.hand_simulation.cosimulation.hand_server',
        '--bundle',
        str(bundle_dir),
    ]
    for k, v in opts.items():
        flag = '--' + k.replace('_', '-')
        if isinstance(v, bool):
            argv.append(flag if v else '--no-' + k.replace('_', '-'))
        elif v is not None:
            argv += [flag, str(v)]
    env = dict(os.environ, PYTHONPATH=paths.REPO, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    return HandServer(argv, env, log)


# ------------------------------------------------------------------------------------------------ server side
def to_json(x):
    if isinstance(x, dict):
        return {k: to_json(v) for k, v in x.items() if k != 'skin'}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _hold_in(T, f, m0, P, F, Pr, Pa, Pp):
    """A request's world poses in the held body's frame (T: that body's pose per frame)."""
    inv = lambda g: np.linalg.inv(T[min(max(int(g), 0), len(T) - 1)])  # noqa: E731
    return (
        None if P is None else inv(f) @ P,
        None if F is None else inv(f) @ F,
        None if Pr is None else inv(m0) @ Pr,
        None if Pa is None else [inv(f + 1 + i) @ x for i, x in enumerate(Pa)],
        None if Pp is None else [inv(m0 + i) @ x for i, x in enumerate(Pp)],
    )


def _hold_out(T, f, ans, PV=None):
    """A frame's answer from the held body's frame back to the world."""
    M = T[min(max(int(f), 0), len(T) - 1)]
    R, t = (M[:3, :3], M[:3, 3])
    out = dict(ans)
    for k in ('mano_vertices_settled_rigid', 'mano_vertices_deformed', 'wrist_point'):
        if out.get(k) is not None:
            out[k] = np.asarray(out[k], float) @ R.T + t
    for k in ('contact_force', 'contact_torque'):
        if out.get(k) is not None:
            out[k] = np.asarray(out[k], float) @ R.T
    if out.get('palm_T_world_realized') is not None:
        out['palm_T_world_realized'] = M @ np.asarray(out['palm_T_world_realized'], float)
    out['hold_T_world'] = M
    if PV is not None:
        out['theta_q_deg'] = out.get('theta_deg')
        out['theta_deg'] = 1000.0 * float(PV[min(max(int(f), 0), len(PV) - 1)])
    return out


def _hold_save(T, out_dir, PV=None):
    """The saved record in the world frame (follow.npz; the held-body-frame record is kept as follow_hold.npz)."""
    p = Path(out_dir) / 'follow.npz'
    z = dict(np.load(p, allow_pickle=True))
    np.savez(Path(out_dir) / 'follow_hold.npz', **z)
    Tf = T[np.clip(np.asarray(z['frames'], int), 0, len(T) - 1)]
    R, t = (Tf[:, :3, :3], Tf[:, :3, 3])
    for k in ('mano_vertices_settled_rigid', 'mano_vertices_deformed'):
        if k in z:
            z[k] = (np.einsum('fij,fnj->fni', R, np.asarray(z[k], float)) + t[:, None]).astype(np.float32)
    if 'wrist_point' in z:
        z['wrist_point'] = np.einsum('fij,fj->fi', R, np.asarray(z['wrist_point'], float)) + t
    for k in ('contact_force', 'contact_torque'):
        if k in z:
            z[k] = np.einsum('fij,fj->fi', R, np.asarray(z[k], float))
    if 'palm_T_world_realized' in z:
        z['palm_T_world_realized'] = Tf @ np.asarray(z['palm_T_world_realized'], float)
    z['hold_T_world'] = Tf
    if PV is not None:
        fr = np.clip(np.asarray(z['frames'], int), 0, len(PV) - 1)
        for k in ('theta_deg', 'theta_presc_deg'):
            if k in z:
                z[k.replace('theta', 'theta_q')] = z[k]
                z[k] = 1000.0 * np.asarray(PV, float)[fr]
    np.savez(p, **z)


def parser():
    B = argparse.BooleanOptionalAction
    ap = argparse.ArgumentParser(description='The deformable hand simulation of one interaction, stepped over stdin / stdout.')
    ap.add_argument('--bundle', required=True, help='the simulation inputs (follow_bundle)')
    ap.add_argument(
        '--hold-path',
        default=None,
        help="npz with T (F, 4, 4): the held body's pose per frame relative to its start "
        "(carry (F,), path_value (F,)); the simulation runs in that body's frame, requests and answers in the world",
    )
    ap.add_argument(
        '--mode',
        default='coupled',
        choices=['kinematic', 'coupled'],
        help='coupled: the part moves under the hand forces; kinematic: the part follows its given motion',
    )
    ap.add_argument('--compliant', action=B, default=True, help='the wrist follows the arm model (wrist force feed-forward)')
    ap.add_argument(
        '--arm-wrist-range',
        action=B,
        default=True,
        help="the arm model includes the wrist's comfortable range and its range of motion",
    )
    ap.add_argument('--approach-frames', type=int, default=16, help='frames of the simulated approach before the contact')
    ap.add_argument('--release-frames', type=int, default=56, help='frames of the simulated release after the contact')
    ap.add_argument(
        '--release-plan',
        default='escape',
        choices=['joint', 'escape'],
        help='escape: the planned release; joint: the fingers open about their joints',
    )
    ap.add_argument(
        '--contact-start',
        default='seat',
        choices=['seat', 'path'],
        help="the hand at the contact's first frame: the seated grasp, or the grasp path's hand there",
    )
    for name in BEHAVIOURS:
        ap.add_argument(
            '--' + name.replace('_', '-'), action=B, default=True, help='behaviour (configs/pipeline/hand_simulation.yaml)'
        )
    ap.add_argument('--posture-reference', default='grasp', choices=['grasp', 'ratchet'], help='finger posture reference')
    ap.add_argument('--press', action=B, default=True, help='the pressing digits press toward their contact force')
    ap.add_argument('--release-relax-deg', type=float, default=20.5, help='finger relaxation over the release (deg)')
    ap.add_argument('--unload', action=B, default=False, help='the grip unloads before the release')
    ap.add_argument('--unload-margin-mm', type=float, default=1.0, help='clearance the unloading digits keep (mm)')
    ap.add_argument('--unload-rate-deg', type=float, default=2.5, help='joint opening per unloading frame (deg)')
    ap.add_argument('--unload-min-frames', type=int, default=3, help='unloading frames at least')
    ap.add_argument('--unload-max-frames', type=int, default=8, help='unloading frames at most')
    ap.add_argument('--unload-knuckle-paths', action=B, default=True, help='unloading also opens the knuckle joints')
    ap.add_argument('--release-check', action=B, default=False, help="the planned release is checked against the force caps")
    ap.add_argument('--approach-check', action=B, default=False, help="the planned approach is checked against the force caps")
    ap.add_argument('--approach-rate-limit', action=B, default=False, help="the planned approach's speed is limited")
    ap.add_argument('--release-joint-check', action=B, default=False, help='every simulated release frame is checked')
    ap.add_argument('--approach-start', default=None, help='approach_start.json: the approach starts from this hand state')
    ap.add_argument('--approach-max-frames', type=int, default=None, help='frames the approach window may grow to')
    return ap


def make_stepper(a):
    """The simulation of the parsed options `a`, and the held body's motion (the arrays of --hold-path), or None."""
    from fulldexart.hand_simulation.cosimulation.stepper import FollowStepper

    st = FollowStepper(
        a.bundle,
        mode=a.mode,
        compliant=a.compliant,
        release_frames=a.release_frames,
        approach_frames=a.approach_frames,
        release_plan=a.release_plan,
        m0_place=a.contact_start,
        **{k: getattr(a, k) for k in BEHAVIOURS},
        unload=a.unload,
        unload_margin_mm=a.unload_margin_mm,
        unload_rate_deg=a.unload_rate_deg,
        unload_min_frames=a.unload_min_frames,
        unload_max_frames=a.unload_max_frames,
        unload_knuckle_paths=a.unload_knuckle_paths,
        posture_reference=a.posture_reference,
        release_check=a.release_check,
        approach_check=a.approach_check,
        approach_rate_limit=a.approach_rate_limit,
        release_joint_check=a.release_joint_check,
        approach_start=a.approach_start,
        approach_max_frames=a.approach_max_frames,
        press=a.press,
        release_relax_deg=a.release_relax_deg,
        arm_wrist_range=a.arm_wrist_range,
    )
    return st, None if not a.hold_path else np.load(a.hold_path)


def main():
    a = parser().parse_args()
    out = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        st, HZ = make_stepper(a)
    except Exception as e:  # noqa: BLE001 - the error is the first answer
        traceback.print_exc()
        out.write(json.dumps(dict(error=f'{type(e).__name__}: {e}')) + '\n')
        out.flush()
        sys.exit(1)
    ready = dict(ready=True, contact_segment=[st.m0, st.m1], is_rhand=st.is_r, root=st.root_name)
    if a.release_frames > 0:
        ready['release_segment'] = [st.m1, st.m1 + st.release_frames]
    if a.approach_frames > 0 and st.fa < st.m0:
        ready['approach_segment'] = [st.fa, st.m0]
    out.write(json.dumps(ready) + '\n')
    out.flush()
    HT = None if HZ is None else np.array(HZ['T'], float)
    CARRY = None if HZ is None or 'carry' not in HZ.files else np.asarray(HZ['carry'], bool)
    PV = None if HZ is None or 'path_value' not in HZ.files else np.asarray(HZ['path_value'], float)
    HT0 = None if HT is None else HT.copy()
    F_LAST = None if CARRY is None or not CARRY.any() else int(np.flatnonzero(CARRY)[-1])
    P_h0 = [None]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get('cmd') == 'quit':
                out.write(json.dumps(dict(ok=True)) + '\n')
                out.flush()
                break
            if req.get('cmd') == 'save':
                st.save(req['out'])
                if HT is not None:
                    _hold_save(HT, req['out'], PV)
                ans = dict(ok=True, out=req['out'])
            elif req.get('cmd') == 'plan_approach':
                res = st.plan_approach(
                    [np.asarray(x, float) for x in req['palms_T_world']],
                    np.asarray(req['palm_ref_T_world'], float),
                    budget_s=float(req.get('budget_s', 60.0)),
                )
                ans = dict(
                    palms_T_world=np.asarray(res['palms_T_world'], float).tolist(), chosen=res['chosen'], seconds=res['seconds']
                )
            else:
                P, F = req.get('palm_T_world'), req.get('forearm_T_world')
                Pr, Pa, Pp = req.get('palm_ref_T_world'), req.get('palm_ahead_T_world'), req.get('palm_path_T_world')
                f_ = int(req['frame'])
                a_ = (
                    None if P is None else np.asarray(P, float),
                    None if F is None else np.asarray(F, float),
                    None if Pr is None else np.asarray(Pr, float),
                    None if Pa is None else [np.asarray(x, float) for x in Pa],
                    None if Pp is None else [np.asarray(x, float) for x in Pp],
                )
                if HT is not None and CARRY is not None and a_[0] is not None:
                    # while the body carries the part, the held frame follows the caller's palm; over the last 12 carried
                    # frames it blends back to the held body's own path
                    i_ = min(f_, len(HT) - 1)
                    if P_h0[0] is None and f_ >= st.m0:
                        P_h0[0] = np.linalg.inv(HT[i_]) @ a_[0]
                    if P_h0[0] is not None and CARRY[min(f_, len(CARRY) - 1)]:
                        M_ = a_[0] @ np.linalg.inv(P_h0[0])
                        w_ = float(np.clip((f_ - (F_LAST - 12)) / 12, 0.0, 1.0)) if F_LAST is not None else 0.0
                        if w_ > 0.0:
                            Rr_ = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([M_[:3, :3], HT0[i_][:3, :3]])))(w_).as_matrix()
                            tt_ = (1.0 - w_) * M_[:3, 3] + w_ * HT0[i_][:3, 3]
                            M_ = np.eye(4)
                            M_[:3, :3] = Rr_
                            M_[:3, 3] = tt_
                        HT[i_] = M_
                if HT is not None:
                    a_ = _hold_in(HT, f_, st.m0, *a_)
                ans = st.step(f_, *a_)
                ans = to_json(ans if HT is None else _hold_out(HT, f_, ans, PV))
        except Exception as e:  # noqa: BLE001 - the error is the request's answer
            traceback.print_exc()
            ans = dict(error=f'{type(e).__name__}: {e}')
        out.write(json.dumps(ans) + '\n')
        out.flush()


if __name__ == '__main__':
    main()
