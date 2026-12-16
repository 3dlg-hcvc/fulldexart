"""The task a custom plan runs on an interaction episode, and the facts an episode of these plans binds when it is compiled.

A plan's parameters come from the schema's plan node (the grasp template its grasp synthesis places, whether the object is carried,
the role of the other hand); the rest from the compiled episode: the object, the acting hand, the part it moves and that part's bound
joint. The object's front (the side turned toward the person) is recorded with the object's placement in the scene.

Binding. Grasp placement and the hand simulation handle revolute and prismatic joints, so the episode binds the moved part's joint as
one of them: a pump on a cylindrical joint is bound as its slide (the press along the axis; the turn is not part of the task). A
bottle opening is two single-hand episodes of the schema: the pick (the bottle body on an added vertical prismatic lift joint, the
holding hand) and the closure (the cap or cork on its own joint, the other hand): a screw cap is unscrewed, a cork pulled.
"""
import copy
import json
from pathlib import Path

import numpy as np

LIFT_M = 0.12            # m: the pick episode's lift joint, the bottle clear of the counter before it is brought toward the body
CLOSURE_TASK = {'screw': 'unscrew', 'prismatic': 'uncork'}
CLOSURE_LABELS = ('cap', 'cork', 'lid')
BODY_LABEL = 'body'


def episode_task(episode_dir, node):
    """The task of a split-grasp plan on a compiled episode -> {category, source, model, hand, part, joint, pool, template, carried,
    second_hand}."""
    ep = Path(episode_dir)
    scen = json.loads((ep / 'scenario.json').read_text(encoding='utf-8'))
    split = scen.get('split_task') or {}
    return dict(category=scen['object_class'], source=scen['asset_source'], model=scen['model_id'], hand=scen['hand_dominant'],
                part=scen['interaction_semantic_part'], joint=split.get('joint'), pool=list(split.get('pool') or []),
                template=node['grasp'], carried=bool(node.get('carried')), second_hand=node.get('receiving_hand'))


def sprays_sideways(episode_dir):
    """Whether the held object has an outlet on one side: a spray bottle always, an aerosol can when its nozzle points sideways. The front
    of such an object (the side turned toward the person, episode_identity.json) is opposite its outlet; a round can has no side of its
    own and its front is the default +Z."""
    i = json.loads((Path(episode_dir) / 'episode_identity.json').read_text(encoding='utf-8'))
    front = i['object_front'].get('vector_local') or (0., 0., 1.)
    return i['category'] == 'spray_bottle' or not np.allclose(front, (0., 0., 1.), atol=1e-6)


def bound_joint(labels, arts, part):
    """The moved part's joint as the episode binds it (labels {pid: label}, arts the asset's articulations). A cylindrical joint is
    bound as its slide; a screw as its turn, the lift its thread makes kept as trans_range_min / trans_range_max."""
    pid = next(k for k, v in labels.items() if v == part)
    idx, a = next((i, x) for i, x in enumerate(arts)
                  if int(x['pid']) == int(pid) and x['type'] in ('revolute', 'prismatic', 'cylindrical', 'screw'))
    if a['type'] == 'cylindrical':
        j = dict(type='prismatic', asset_type='cylindrical', range_min=float(a.get('transRangeMin') or 0.),
                 range_max=float(a.get('transRangeMax') or 0.))
    elif a['type'] == 'screw':
        rot = (float(a.get('rotRangeMin', a.get('rangeMin')) or 0.), float(a.get('rotRangeMax', a.get('rangeMax'))))
        j = dict(type='revolute', asset_type='screw', range_min=float(a.get('rangeMin') or 0.), range_max=float(a.get('rangeMax') or 0.),
                 trans_range_min=float(a.get('transRangeMin') or 0.), trans_range_max=float(a['transRangeMax']),
                 rot_range_min=rot[0], rot_range_max=rot[1])
    else:
        j = dict(type=a['type'], range_min=float(a.get('rangeMin') or 0.), range_max=float(a.get('rangeMax') or 0.))
    j.update(index=idx, id=f'{pid}:{idx}', pid=int(pid), axis=[float(x) for x in (a.get('axis') or [0, -1, 0])],
             origin=[float(x) for x in (a.get('origin') or [0, 0, 0])], source_coordinate=None, motion_states=a.get('motionStates') or {})
    return j


def split_task(schema, node, labels, arts, task):
    """The split-grasp task block an episode of a pick_and_actuate / press_and_receive schema records (scenario 'split_task'; task:
    the episode's interaction, its name's interaction field), the joint bound at its rest (range_min) -> {task, carried, second_hand,
    pool, joint}."""
    by = {n['id']: n for n in schema['program']['nodes']}
    target = next(n for n in by.values() if n['kind'] == 'target')
    joint = bound_joint(labels, arts, target['part'])
    pool = [g['grasp_template'] for n in by.values() if n['kind'] == 'manual_grasps' for g in n.get('grasps', [])]
    return dict(task=task, carried=bool(node.get('carried')), second_hand=node.get('receiving_hand'), pool=pool,
                joint=dict(joint, value=joint['range_min']))


def bottle_task(node, task, joint, partner_episode, masses):
    """The task block an episode of a bimanual_open schema records (scenario 'bottle_task'): its task ('pick' or the closure task),
    the other episode of the pair, the hand roles of the plan node, its joint bound at its rest (the pick: lift_joint; the closure:
    bound_joint) and the part masses (kg, by pid)."""
    return dict(task=task, partner_episode=partner_episode, hand_roles=dict(holding=node['holding_hand'], closure=node['closure_hand']),
                joint=dict(joint, value=joint['range_min']), masses_kg={str(k): float(v) for k, v in masses.items()})


def compile_episodes(schema, node, asset_dir, episode_name):
    """The plan-specific part of the episodes a plan schema compiles to on one asset. asset_dir is the asset's folder (its part
    labels, verified articulations and part masses), episode_name the folder name the episode compile gives the row
    (<category>__<interaction>__<model>__<variant>). -> {episode folder name: {schema, part, joint, hand, scenario}}: the schema the
    episode binds, the label of the part it moves and the joint the episode binds for that part (at its rest), the acting hand
    (None: the schema's own resolution) and the fields its scenario records. A pick_and_actuate / press_and_receive row is one episode
    under its own name (scenario split_task); a bimanual_open row is two, the pick and the closure task in the name's interaction
    field (scenario bottle_task, each naming the other)."""
    from fulldexart.scene.interaction_heuristics import semantic_parts
    d = Path(asset_dir)
    labels = {int(k): v for k, v in semantic_parts(d, d.name)[0].items()}
    arts = json.loads((d / f'{d.name}.verified.articulations.json').read_text(encoding='utf-8')).get('articulations') or []
    field = episode_name.split('__')
    if node['module'] != 'bimanual_open':
        part = next(n['part'] for n in schema['program']['nodes'] if n['kind'] == 'target')
        return {episode_name: dict(schema=schema, part=part, joint=bound_joint(labels, arts, part), hand=None,
                                   scenario=dict(split_task=split_task(schema, node, labels, arts, field[1])))}
    closure = [a for a in arts if labels.get(int(a['pid'])) in CLOSURE_LABELS]
    if len(closure) != 1:
        raise ValueError(f'{d.name}: a bottle opening needs one closure joint (a part labelled {"/".join(CLOSURE_LABELS)}), '
                         f'found {len(closure)}')
    label, close = labels[int(closure[0]['pid'])], CLOSURE_TASK[closure[0]['type']]
    bodies = [k for k, v in labels.items() if v == BODY_LABEL]
    if len(bodies) != 1:
        raise ValueError(f'{d.name}: a bottle opening needs one part labelled "{BODY_LABEL}", found {len(bodies)}')
    masses = json.loads((d / 'mass.json').read_text(encoding='utf-8'))
    names = {t: '__'.join([field[0], t] + field[2:]) for t in ('pick', close)}
    episodes = dict(pick=dict(part=BODY_LABEL, joint=lift_joint(len(arts), bodies[0]), hand=node['holding_hand'], label=None, other=close),
                    **{close: dict(part=label, joint=bound_joint(labels, arts, label), hand=node['closure_hand'], label=label,
                                   other='pick')})
    return {names[t]: dict(schema=bottle_episode_schema(schema, node, t, e['label']), part=e['part'], joint=e['joint'], hand=e['hand'],
                           scenario=dict(bottle_task=bottle_task(node, t, e['joint'], names[e['other']], masses)))
            for t, e in episodes.items()}


def episode_schemas(task_id, asset_dir, episode_name):
    """The interaction schema each episode folder of an interaction episode records (its interaction_episode.json): {episode folder
    name: schema}. A schema with a plan gives its compiled episodes' schemas (a bimanual opening: the pick and the closure, both
    keeping the plan node); a schema without one gives itself."""
    from fulldexart.pipeline import plans
    from fulldexart.representation.schemas import get_schema
    schema = get_schema(task_id)[1]
    node = plans.plan_node(schema)
    if node is None:
        return {episode_name: schema}
    return {name: e['schema'] for name, e in compile_episodes(schema, node, asset_dir, episode_name).items()}


def lift_joint(n_articulations, body):
    """The pick episode's added lift joint on the bottle body (part id body: the part labelled BODY_LABEL; the closure rides on it):
    vertical (the asset is Y up), from the counter to LIFT_M above it; its index follows the asset's own articulations."""
    return dict(index=n_articulations, id=f'{body}:{n_articulations}', pid=int(body), type='prismatic', axis=[0.0, 1.0, 0.0], origin=[0.0, 0.0, 0.0],
                range_min=0.0, range_max=float(LIFT_M), source_coordinate=None, motion_states={})


def _action_target(p, action_id):
    """The target node an action acts on: its own target, its target input, or the target of the joint it moves."""
    by = {n['id']: n for n in p['nodes']}
    if by[action_id].get('target'):
        return by[action_id]['target']
    src = {e.get('to_port'): e['from'] for e in p['edges'] if e['to'] == action_id}
    if 'target' in src:
        return src['target']
    joint = by[src['joint']]
    return joint.get('target') or next(e['from'] for e in p['edges'] if e['to'] == joint['id'] and e.get('to_port') == 'target')


def _scope(schema, action_id):
    """The schema reduced to one action and the nodes it depends on (every input but the order edges)."""
    s = copy.deepcopy(schema)
    p = s['program']
    keep, pending = {action_id}, [action_id]
    if p.get('applicability'):
        keep.add(p['applicability'])
        pending.append(p['applicability'])
    while pending:
        t = pending.pop()
        for e in p['edges']:
            if e['to'] == t and e.get('to_port') != 'after' and e['from'] not in keep:
                keep.add(e['from'])
                pending.append(e['from'])
    p['nodes'] = [n for n in p['nodes'] if n['id'] in keep]
    p['edges'] = [e for e in p['edges'] if e['from'] in keep and e['to'] in keep]
    return s


def _edge(a, b, out, inp):
    return {'from': a, 'to': b, 'from_port': out, 'to_port': inp}


def bottle_episode_schema(schema, node, task, closure_label=None):
    """One single-hand episode of a bimanual_open schema: task 'pick' (the holding hand lifts the body) or the closure task ('unscrew' /
    'uncork': the closure hand on the asset's closure part, labelled closure_label, cap or cork). Both keep the plan node: the pair is
    run by the plan from its pick episode."""
    actions = [n for n in schema['program']['nodes'] if n['kind'] == 'action']
    if task == 'pick':
        act_id = next(n['id'] for n in actions if n['action'] == 'pick_up' and n.get('hand') == 'non_dominant')
        hand = node['holding_hand']
    else:
        act_id = next(n['id'] for n in actions if n['action'] == 'articulate')
        hand = node['closure_hand']
    s = _scope(schema, act_id)
    p = s['program']
    by = {n['id']: n for n in p['nodes']}
    act = by[act_id]
    target = _action_target(p, act_id)
    if task == 'pick':
        # the pick is an articulation of the added lift joint (100 %), the bottle standing on the counter at 0 %
        for k in ('destination', 'optimization'):
            act.pop(k, None)
        act.update(action='articulate', unit='percent', quantity={'kind': 'exact', 'value': 100})
        p['edges'] = [e for e in p['edges'] if not (e['to'] == act_id and e.get('to_port') == 'target')]
        p['nodes'] += [dict(id='body_lift', kind='joint', label='Lift joint (vertical prismatic on the body)', target=target, joint='auto'),
                       dict(id='on_counter', kind='state', label='Bottle standing on the counter (0 % of the lift)', mode='initial',
                            unit='percent', quantity={'kind': 'exact', 'value': 0})]
        p['edges'] += [_edge(target, 'body_lift', 'target', 'target'), _edge('body_lift', act_id, 'joint', 'joint'),
                       _edge('body_lift', 'on_counter', 'joint', 'joint'), _edge('on_counter', act_id, 'condition', 'condition')]
    else:
        by[target]['part'] = closure_label
        if task == 'uncork':
            # the closure grasps are classified by the cap's articulation (pull or screw); a cork's pull keeps the closure pool whole
            cls = {n['id'] for n in p['nodes'] if n['kind'] == 'heuristic' and n.get('heuristic') == 'cap_articulation'}
            p['nodes'] = [n for n in p['nodes'] if n['id'] not in cls]
            p['edges'] = [e for e in p['edges'] if e['from'] not in cls and e['to'] not in cls]
            s['fallback_part'] = closure_label
    s['part_of_interest'] = by[target]['part']
    act['hand'] = hand
    p['nodes'].append(dict(id='endpoint', kind='checkpoint', label='Save scene and human endpoint'))
    p['edges'].append(_edge(act_id, 'endpoint', 'then', 'after'))
    p['nodes'].append(copy.deepcopy(node))
    return s
