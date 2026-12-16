"""The pipeline steps a plan runs through ctx.step(name, **options).

Each step maps its options (the step entry's own option names; I/O options are run names and paths from earlier results) to one
component's entry, calls it through ctx.call and returns the entry's result: a dict with 'status' ('ok' unless listed) and the
step's outputs. Body motion entries name run folders by their name inside the stance plan run (stance_dir).

  step             component entry                                       result
  attached_parts   scene attached_parts.run                              -
  export           grasp_synthesis deformable_inputs.export; a non-prehensile deformable_hand_inputs
                   candidate: plans push_export.export_push
  publish          grasp_synthesis publish_candidate_grasps.add          -
  fit              grasp_synthesis synthesis_round.fit                   round, variant, fits {(template, hand): folder}
  push_placement   grasp_synthesis push_placement.place                  round, variant, evaluation, candidates_dir
  stance           body_motion stance_planning.run                    stance_json
  stance_face      body_motion stance_planning.run                    status ok / no_access, stance_json
  stub             body_motion stance_run.run                               stance_dir (the stance plan run)
  path             body_motion hand_path.run                 grasp_path
  carry            body_motion carried_part.run                             status ok / no_hold / refused, articulation_state,
                                                                         grasp_path
  roll             body_motion grip_roll.run                             status ok / no_roll, grasp_path
  press_path       body_motion press_path.run                            grasp_path
  plan_pass        body_motion motion_generation.run (plan role)             run_dir (None when the body motion stops: status, info)
  body_pass        body_motion motion_generation.run (body role)             run_dir (None when the body motion stops: status, info)
  reuse_pass       copy_run (below)                                      run_dir
  bundle           hand_simulation bundle_inputs.run                     bundle_dir
  cosim            simulate (below)                                      run_dir, report (None when the body motion stops)
  stop             stop.replan_stop                                      stop, articulation_override
  arm_check        arm_check.check                                       trigger, per range worsening
  select_push      grasp_synthesis selection select.select_push         candidate
"""
import shutil
from pathlib import Path

from fulldexart.grasp_synthesis.selection import attempts as A

RUNNER = 'fulldexart.pipeline.runner'
STANCE = 'fulldexart.body_motion.stance_planning'
BODY = 'fulldexart.body_motion.motion_generation'
TARGET_N = 4.0          # N: force target of each finger group when the deformable hand settles the grasp on the part


def run_name(stance_dir, run_dir):
    """A body motion run as the body motion entries name it: its folder name inside the stance plan run."""
    p = Path(run_dir)
    return p.name if p.parent == Path(stance_dir) else str(p)


def _runs(stance_dir, options):
    """Body motion options with the run folders of earlier results as run names."""
    out = dict(options)
    for k in ('program_carry_from', 'reuse_output'):
        if out.get(k) is not None:
            out[k] = run_name(stance_dir, out[k])
    return out


def attached_parts(ctx):
    """Parts fixed to the actuated part move with it (they join the articulation's affected parts)."""
    return ctx.call('fulldexart.scene.attached_parts', 'run', episode_dir=ctx.episode_dir)


def export(ctx, fit, grasp, side, source=None, variant=None, push=False, cid=None, mode='learned', target_n=TARGET_N):
    """The deformable hand inputs of a grasp candidate (fit: its folder): the optimized grasp settled on the part by the
    deformable hand with the learned contact model; a non-prehensile candidate as one rigid one-sided press."""
    out = ctx.episode_dir / 'stage3' / ctx.layout.name('deformable_hand_inputs')
    cid = cid or Path(fit).name
    if push:
        return ctx.call('fulldexart.pipeline.plans.push_export', 'export_push', episode_dir=ctx.episode_dir, cid=cid,
                        placement_dir=fit, export_dir=out, device=ctx.device)
    return ctx.call('fulldexart.grasp_synthesis.deformable_inputs', 'export', episode_dir=ctx.episode_dir, cid=cid, fit=fit, grasp=grasp,
                    side=side, round=source, variant=variant, out=out, mode=mode, target_n=target_n, device=ctx.device)


def publish(ctx, cid, round, variant, fem_inputs):
    """The candidate's entry in the episode's grasp candidates (its optimized grasp and deformable hand inputs). What an
    interrupted run of the candidate left behind is removed: later steps keep the files they find."""
    from fulldexart.body_motion import stance_run
    ctx.cid, ctx.deformable_hand_inputs = cid, fem_inputs
    for d in (ctx.episode_dir / 'stage3' / 'stance_comfort' / cid, ctx.candidate_outputs(cid), stance_run.runs_dir(ctx.episode_dir, cid)):
        shutil.rmtree(d, ignore_errors=True)
    return ctx.call('fulldexart.grasp_synthesis.publish_candidate_grasps', 'add', episode_dir=ctx.episode_dir, cid=cid, round=round,
                    variant=variant, fem_inputs=fem_inputs)


def fit(ctx, pairs, episode=None, **options):
    """Grasp optimization of (template, side) pairs on the episode (or on `episode`, e.g. a copy of it)."""
    return ctx.call('fulldexart.grasp_synthesis.synthesis_round', 'fit', episode or ctx.episode_dir, pairs, cfg=ctx.cfg,
                    device=ctx.device, **options)


def push_placement(ctx, pairs, **options):
    """Placements of non-prehensile templates (presses) and their scoring with the body in the scene."""
    return ctx.call('fulldexart.grasp_synthesis.push_placement', 'place', episode_dir=ctx.episode_dir, pairs=pairs, cfg=ctx.cfg,
                    device=ctx.device, **options)


def stance(ctx, cid):
    """Stance planning on the grasp: the comfort map of stances around the object."""
    ctx.cid = cid
    return ctx.call(STANCE, 'run', episode_dir=ctx.episode_dir, cid=cid)


def stance_face(ctx, cid, out_name, **options):
    """The stance plan among stances that face the object and its front (options: face_max_deg, front_max_deg, part_face_stances,
    access, second_hand); status no_access when a wall lies between the body and the hand from every stance."""
    ctx.cid = cid
    return ctx.call(STANCE, 'run', episode_dir=ctx.episode_dir, cid=cid, out_name=out_name, **options)


def stub(ctx, cid, variant, stance_json):
    """The stance plan run (stance_dir) of the chosen stance."""
    return ctx.call('fulldexart.body_motion.stance_run', 'run', episode_dir=ctx.episode_dir, cid=cid, variant=variant, stance_json=stance_json)


def path(ctx, cid, stance_dir, tag, stance_plan, **options):
    """The hand path: the grasp carried along the part's motion (the hand moves with the part)."""
    return ctx.call('fulldexart.body_motion.hand_path', 'run', episode_dir=ctx.episode_dir, cid=cid, stance_dir=stance_dir, tag=tag,
                    stance_plan=stance_plan, **options)


def carry(ctx, cid, hand_path, seed, reverse=False, out='carry'):
    """The carry of a part lifted off its joint: unseat, a collision-free carry to a put-down spot on the object's support, set
    down (reverse: the same carry backwards, a part put back). status no_hold when the grasp cannot hold the part's weight,
    refused when no carry exists."""
    return ctx.call('fulldexart.body_motion.carried_part', 'run', episode_dir=ctx.episode_dir, cid=cid, path=hand_path,
                    out=ctx.candidate_outputs(cid) / ctx.layout.name(out), seed=seed, reverse=reverse)


def roll(ctx, cid, bundle, hand_path, out, spec_only=False):
    """The grip rolled about the handle where the first body pass's wrist leaves its range (bundle: that pass's simulation
    inputs; spec_only: the roll's specification on the unrolled path); status no_roll when there is no rolled path."""
    return ctx.call('fulldexart.body_motion.grip_roll', 'run', episode_dir=ctx.episode_dir, cid=cid, body_bundle=bundle, base=hand_path,
                    out=ctx.candidate_outputs(cid) / ctx.layout.name(out), spec_only=spec_only)


def press_path(ctx, bundle, hand_path, out='press'):
    """The press path of a one-sided contact, from the first body pass's hand (bundle: that pass's simulation inputs)."""
    return ctx.call('fulldexart.body_motion.press_path', 'run', bundle=bundle, base=hand_path,
                    out=ctx.candidate_outputs() / ctx.layout.name(out))


def plan_pass(ctx, stance_dir, hand_path, run='p0', **options):
    """The plan pass of the body motion (no key poses); its samples seed the key poses of the body passes."""
    return ctx.call(BODY, 'run', role='plan', stance_dir=stance_dir, hand_path=hand_path, out_run=ctx.layout.run(run), cfg=ctx.cfg,
                    **{**ctx.runtime_options(), **options})


def body_pass(ctx, stance_dir, hand_path, grasp_keyframe_from, run, **options):
    """One body motion pass on a hand path (options: the body motion options of the plan)."""
    kw = {**ctx.runtime_options(), **ctx.input_mode_options(), **_runs(stance_dir, options)}
    res = ctx.call(BODY, 'run', role='body', stance_dir=stance_dir, hand_path=hand_path, out_run=ctx.layout.run(run),
                   grasp_keyframe_from=run_name(stance_dir, grasp_keyframe_from), cfg=ctx.cfg, **kw)
    if res.get('run_dir') is not None:
        ctx.hand_path_of[str(res['run_dir'])] = str(hand_path)
    return res


def reuse_pass(ctx, body_run, run, hand_path):
    """The second body pass when its hand path carries the first pass's grasp, deformation and translation (the grip does not
    roll): the same draw of the same procedure, so the first pass's run is the second's."""
    res = ctx.call(f'{RUNNER}.steps', 'copy_run', src=body_run, dst=Path(body_run).parent / ctx.layout.run(run))
    ctx.hand_path_of[str(res['run_dir'])] = str(hand_path)
    return res


def copy_run(src, dst):
    dst = Path(dst)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp, symlinks=True)
    tmp.rename(dst)
    return dict(status='ok', run_dir=str(dst))


def bundle(ctx, body_run, run, spring_from=None, plan_frames=None):
    """The deformable hand simulation's inputs of a body run (spring_from: for the run that ends where the part stops, the first
    simulation's inputs, whose counterbalance the part model keeps; plan_frames: frames of the release plan's field). Horizontal
    hinges heavier than hand_simulation.counterbalance_min_kg get a gravity counterbalance."""
    kw = dict(episode=ctx.episode_dir, cid=ctx.cid, body_run=body_run, hand_path=ctx.hand_path_of[str(body_run)],
              fem_inputs=Path(ctx.deformable_hand_inputs) / f'{ctx.episode_dir.name}__{ctx.cid}.npz',
              out=ctx.candidate_outputs() / ctx.layout.simulation_inputs(run),
              counterbalance_min_kg=ctx.cfg.hand_simulation.counterbalance_min_kg)
    if spring_from is not None:
        kw['spring_from'] = spring_from
    if plan_frames is not None:
        kw['plan_frames'] = plan_frames
    return ctx.call('fulldexart.hand_simulation.bundle_inputs', 'run', **kw)


def cosim(ctx, stance_dir, hand_path, grasp_keyframe_from, run, server, **options):
    """The body pass driven by the deformable hand simulation: run 'd' of body run '', 'rd' of 'r'. server: the simulation's
    options (bundle: its inputs); options: the body motion options of the plan."""
    server = dict(server)
    sim_inputs = server.pop('bundle')
    client = {**ctx.runtime_options(), **ctx.input_mode_options(), **_runs(stance_dir, options)}
    client.setdefault('reuse_output', ctx.layout.run(run[:-1]))
    client.update(stance_dir=stance_dir, hand_path=hand_path, out_run=ctx.layout.run(run), grasp_keyframe_from=run_name(stance_dir, grasp_keyframe_from))
    return ctx.call(f'{RUNNER}.steps', 'simulate', bundle=sim_inputs, server=server, client=client,
                    threads=ctx.cfg.pipeline.runner.hand_threads, cfg=ctx.cfg)


def simulate(bundle, server, client, threads, cfg=None):
    """The deformable hand simulation of one body pass: the simulation runs in its own process (`threads` CPU threads: its
    results depend on them; its configuration defaults come from cfg's hand_simulation section, `server` the run's own
    options); the body motion generation steps it frame by frame (the arm follows the simulated hand; its settings come from
    cfg's body_motion section and the simulation inputs `bundle`) and saves its record into the run's hand_sim folder."""
    from fulldexart.body_motion import motion_generation
    from fulldexart.hand_simulation.cosimulation import hand_server
    handle = hand_server.start(bundle, cfg=cfg, threads=threads, **server)
    try:
        res = motion_generation.run_client(handle, bundle=bundle, cfg=cfg, **client)
    finally:
        handle.stop()
    run_dir = res.get('run_dir')
    return dict(res, report=None if run_dir is None else str(Path(run_dir) / 'hand_sim' / 'report.json'))


def stop(ctx, report, articulation=None):
    """Where the simulated part stops being manipulated, and the part motion cut there (articulation_override)."""
    art = articulation or ctx.episode_dir / 'stage3' / 'articulation_state.json'
    return ctx.call(f'{RUNNER}.stop', 'replan_stop', report=report, articulation=art,
                    out=ctx.candidate_outputs() / ctx.layout.name('stop'))


def arm_check(ctx, body_run):
    """Does the body run's manipulation make the active arm implausible (arm_check.py)?"""
    return ctx.call(f'{RUNNER}.arm_check', 'check', run_dir=body_run)


def select_push(ctx):
    """The best valid non-prehensile candidate of the episode among those not failed in simulation."""
    failed = A.failed(A.load(ctx.attempts_file)) if ctx.attempts_file else {}
    live = [f for f in ctx.push_candidates if (f.get('source'), f.get('variant'), f.get('candidate')) not in failed]
    return ctx.call('fulldexart.grasp_synthesis.selection.select', 'select_push', E=ctx.episode_dir, push_candidates=live,
                    settings=ctx.cfg.selection, device=ctx.device)


STEPS = dict(attached_parts=attached_parts, export=export, publish=publish, fit=fit, push_placement=push_placement, stance=stance,
             stance_face=stance_face, stub=stub, path=path, carry=carry, roll=roll, press_path=press_path, plan_pass=plan_pass,
             body_pass=body_pass, reuse_pass=reuse_pass, bundle=bundle, cosim=cosim, stop=stop, arm_check=arm_check,
             select_push=select_push)
