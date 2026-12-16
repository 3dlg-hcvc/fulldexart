"""Interaction schemas (Sec. 3 "Representation"; supplement "Interaction schema details").

An interaction schema specifies, for one interaction type (e.g. 'open oven door'), the grasps admissible for it and the
high-level interaction plan. It is a graph of pipeline modules that a single interpreter runs on a given object. Schemas
are stored per object category in <interaction_schemas>/<category>.json (location: the interaction_schemas entry of
configs/paths.yaml), a list of schemas with the keys

  id, action, name, description  the interaction and its semantic action (open, close, press, turn, remove, ...)
  part_of_interest               the part the interaction moves (Artiverse label)
  annotation_parts               the parts on which the hand is observed in annotated keyframes (e.g. door and handle)
  fallback_part, missing_subpart_fallback
                                 the part grasped instead when the object lacks the grasped sub-part (e.g. a handle); in
                                 a schema whose grasp spans two parts (pick_and_actuate), fallback_part is the part the
                                 hand holds while it moves the part of interest (a spray bottle's container)
  grasp_config, annotation_schema  (optional) grasp options; definitions of the labels used in the schema's annotations
  program                        version, wiring_version, applicability (the node that gates the schema), nodes, edges
                                 (from, to and the from_port / to_port they connect)

Node kinds of a program:
  target              the part acted on (category, part); with relation (obstructing) the parts in its way
  heuristic           geometric / kinematic classifier of a target (e.g. knob_shape): require mode gates the schema,
                      classify mode selects admissible grasps and grasp optimization per class
  applicability       combines conditions (operator all | any)
  joint, state        the joint that moves and its initial state (quantity: exact | range | ranges; unit deg | percent)
  action              articulate | pick_up | place_down | hold | release | wait, with semantic_action, the hand policy and
                      the amount of motion (a range is sampled uniformly per interaction and clamped to the joint limits);
                      a pick_up names its destination (the carry goal, e.g. bottle_hold, cap_clear) and optimization:
                      strategy initial_pose_then_carry (the grasp pose is solved on the object at rest, then only the
                      carry's end is optimized) with destination_jitter_m (per-axis bounds in m of a uniform jitter of
                      the goal)
  hand_rule           the hand that acts: part_side (per stance, the hand on the side of the body where the moving part
                      lies) or opening_side (the hand on the side a hinged door opens toward)
  annotated_grasps    grasps observed in annotated egocentric keyframes; each entry of source_observations is one
                      annotated keyframe: keyframe (an anonymous index, shared by the schemas that cite the same keyframe
                      annotation), the part the hand was on, the hand and the heuristic labels of that part
  manual_grasps       grasps assigned manually, optionally for given heuristic_labels only
  borrowed_grasps     grasps taken from related schemas (query: category, schema_id, part, source_node); a query naming a
                      schema that is not present contributes no grasps
  merge_grasps, filter_grasps
                      union of grasp pools; the grasps whose heuristic_labels match the filter's fixed_labels (e.g.
                      hand_function: holding) and the classification of the targets wired to it (pass_labels: classes
                      that keep the whole pool)
  grasp_optimization  grasp optimization per classification (routes: default | region_aligned_lever | reject) or policy
  placement           grasp placement policy (articulation_contact)
  checkpoint          saves the scene and the human at the end of the plan
  plan                a custom interaction plan: the module in fulldexart/pipeline/plans that replaces the default plan
                      of approaching, reaching, grasping, manipulating the part and releasing it, with its parameters
Grasp entries name a grasp template (grasp_template, see templates.py) and may carry heuristic_labels, grasp_config and
grasp_adaptation (how far the placed grasp may slide, rotate or bend its fingers). category_groups.json maps object
categories to the schema files that cover them: the furniture group shares one file, and a component (a faucet) also
serves the categories that mount it (a sink cabinet's switch and spout).
"""
import copy
import json
import os

from fulldexart import paths

GROUPS_FILE = 'category_groups.json'
SOURCE_KINDS = {'annotated_grasps', 'manual_grasps', 'borrowed_grasps'}
POOL_KINDS = SOURCE_KINDS | {'merge_grasps', 'filter_grasps'}
STORAGE_KINDS = {'annotated_grasps', 'manual_grasps'}
_NOT_IDENTITY = ('source_observations', 'pool_provenance', 'annotation_only', 'observation_policy')


def schemas_root(root=None):
    """Folder of the interaction schemas (`root`, else the interaction_schemas entry of configs/paths.yaml)."""
    return root or paths.get('interaction_schemas')


def list_categories(root=None):
    """Categories (and category groups) with a schema file, sorted."""
    base = schemas_root(root)
    return sorted(n[:-5] for n in os.listdir(base) if n.endswith('.json') and n != GROUPS_FILE)


def load_schemas(category, root=None):
    """The schemas of one category (or category group) file."""
    with open(os.path.join(schemas_root(root), category + '.json'), encoding='utf-8') as f:
        return json.load(f)


def all_schemas(root=None):
    """[(category, schema)] over every schema file."""
    return [(c, s) for c in list_categories(root) for s in load_schemas(c, root)]


def get_schema(schema_id, root=None):
    """(category, schema) of the schema with id `schema_id`."""
    for category, schema in all_schemas(root):
        if schema['id'] == schema_id:
            return category, schema
    raise KeyError(schema_id)


def schema_files_for(object_category, root=None):
    """The schema files that cover objects of `object_category`: its own, then the groups and components it belongs to."""
    with open(os.path.join(schemas_root(root), GROUPS_FILE), encoding='utf-8') as f:
        groups = json.load(f)
    shared = [name for kind in ('groups', 'components') for name, g in groups[kind].items()
              if name != object_category and object_category in g['members']]
    return [c for c in [object_category] + shared if c in list_categories(root)]


def _matches(labels, required):
    return all(v not in (None, '', 'unknown', 'other') and labels.get(k) == v for k, v in required.items())


def _deduplicate(candidates):
    """One entry per distinct grasp; keyframes and provenance of duplicates are merged."""
    merged = {}
    for raw in candidates:
        g = copy.deepcopy(raw)
        key = json.dumps({k: v for k, v in g.items() if k not in _NOT_IDENTITY}, sort_keys=True)
        if key not in merged:
            merged[key] = g
            continue
        for field in ('source_observations', 'pool_provenance'):
            for value in g.get(field, []):
                if value not in merged[key].setdefault(field, []):
                    merged[key][field].append(value)
    return list(merged.values())


def _filter(candidates, required):
    """Grasps with a keyframe of matching labels, or assigned for matching labels."""
    out = []
    for raw in candidates:
        g = copy.deepcopy(raw)
        obs = [o for o in g.get('source_observations', []) if _matches(o.get('heuristic_labels', {}), required)]
        if not obs and not (g.get('authored') and _matches(g.get('heuristic_labels', {}), required)):
            continue
        g['source_observations'], g['observation_policy'] = obs, 'explicit'
        out.append(g)
    return out


def _unsupported(g):
    """An annotated grasp counts as observed only while at least one of its keyframes remains."""
    return not g.get('source_observations') and (
        g.get('annotation_only') or (g.get('observation_policy') == 'explicit' and not g.get('authored')))


def grasp_pool(schema, classifications=None, pool_id=None, schemas=None):
    """Evaluate the grasp pools of a schema's program.

    classifications: {target node id: {heuristic: label}} of the object at hand (missing labels match nothing).
    pool_id: the pool node to evaluate; default: the union of the pools no other pool consumes.
    schemas: [(category, schema)] that borrowed_grasps query (default: all schema files).
    Returns grasp entries (grasp_template, source_observations, pool_provenance, ...), one per distinct grasp.
    """
    classes = classifications or {}
    program = schema['program']
    by = {n['id']: n for n in program['nodes']}
    cache, visiting, records = {}, set(), schemas

    def own(n):
        out = []
        for raw in n.get('grasps', []):
            if n['kind'] == 'annotated_grasps' and _unsupported(raw):
                continue
            g = copy.deepcopy(raw)
            if n['kind'] == 'manual_grasps':
                g['authored'] = True
            g.setdefault('source_observations', [])
            g['pool_provenance'] = [{'node': n['id'], 'kind': 'manual' if n['kind'] == 'manual_grasps' else 'annotated',
                                     'schema_id': schema['id']}]
            out.append(g)
        return out

    def borrowed(key, query):
        nonlocal records
        if records is None:
            records = all_schemas()
        out = []
        for category, other in records:
            if (query.get('category') and query['category'] != category
                    or query.get('schema_id') and query['schema_id'] != other['id']
                    or query.get('action') and query['action'] != other.get('action')):
                continue
            for store in other['program']['nodes']:
                if store['kind'] not in STORAGE_KINDS or not store.get('enabled', True):
                    continue
                if query.get('source_node') and store['id'] != query['source_node']:
                    continue
                for raw in store.get('grasps', []):
                    g = copy.deepcopy(raw)
                    obs = g.get('source_observations', [])
                    if query.get('part'):
                        # keyframes record where the hand was (a door's handle); the source schema's annotation_parts
                        # say which of those count as its part of interest
                        accepted = {query['part']} | (set(other.get('annotation_parts') or [])
                                                      if other.get('part_of_interest') == query['part'] else set())
                        obs = [o for o in obs if o.get('part', other.get('part_of_interest')) in accepted]
                        if not obs and other.get('part_of_interest') != query['part']:
                            continue
                    g['source_observations'] = obs
                    if store['kind'] == 'manual_grasps':
                        g['authored'] = True
                    if _unsupported(g):
                        continue
                    if query.get('heuristic_labels'):
                        kept = _filter([g], query['heuristic_labels'])
                        if not kept:
                            continue
                        g = kept[0]
                    g['pool_provenance'] = [{'node': key, 'kind': 'borrowed', 'category': category, 'schema_id': other['id'],
                                             'source_node': store['id'], 'source': query}]
                    out.append(g)
        return out

    def classified(n, incoming):
        required = dict(n.get('fixed_labels', {}))
        for edge in incoming:
            if edge.get('to_port') != 'classification':
                continue
            provider = by[edge['from']]
            if provider['kind'] != 'heuristic':
                raise ValueError(f"{n['id']}: the classification input must be a heuristic")
            target = provider.get('target') or next(
                (e['from'] for e in program['edges'] if e['to'] == provider['id'] and e.get('to_port') == 'target'), None)
            value = classes.get(target, {}).get(provider['heuristic']) if provider.get('enabled', True) else None
            if provider['heuristic'] in required and required[provider['heuristic']] != value:
                raise ValueError(f"{n['id']}: conflicting classification criteria")
            required[provider['heuristic']] = value
        if not required:
            raise ValueError(f"{n['id']}: the filter has no criteria")
        keep_all = n.get('pass_labels') or {}
        return {h: v for h, v in required.items() if v not in keep_all.get(h, [])}

    def run(key):
        if key in cache:
            return copy.deepcopy(cache[key])
        if key in visiting:
            raise ValueError('the pool graph contains a cycle')
        n = by[key]
        if n['kind'] not in POOL_KINDS:
            raise ValueError(f'{key} is not a grasp pool')
        visiting.add(key)
        incoming = [e for e in program['edges'] if e['to'] == key]
        sources = [e['from'] for e in incoming if by[e['from']]['kind'] in POOL_KINDS]
        if not n.get('enabled', True):
            result = []
        elif n['kind'] in STORAGE_KINDS:
            result = own(n)
        elif n['kind'] == 'borrowed_grasps':
            result = borrowed(key, n.get('query', {}))
        elif n['kind'] == 'merge_grasps':
            result = [g for s in sources for g in run(s)]
        else:
            if len(sources) != 1:
                raise ValueError(f'{key}: a filter takes exactly one pool')
            required = classified(n, incoming)
            result = _filter(run(sources[0]), required) if required else run(sources[0])
        result = _deduplicate(result)
        cache[key] = result
        visiting.discard(key)
        return copy.deepcopy(result)

    if pool_id:
        return run(pool_id)
    roots = [n['id'] for n in program['nodes'] if n['kind'] in POOL_KINDS and not any(
        e['from'] == n['id'] and by[e['to']]['kind'] in POOL_KINDS for e in program['edges'])]
    return _deduplicate([g for key in roots for g in run(key)])


def admissible_grasps(schema, classifications=None, action=None, schemas=None):
    """The admissible grasps of a schema's action (the pool wired into its action node) for an object classified as
    `classifications` ({target node id: {heuristic: label}}). `action` picks the action node by id or semantic action
    (default: the first enabled action with a pool). Returns grasp entries as `grasp_pool`."""
    program = schema['program']
    by = {n['id']: n for n in program['nodes']}
    for n in program['nodes']:
        if n['kind'] != 'action' or not n.get('enabled', True):
            continue
        if action and action not in (n['id'], n.get('semantic_action', schema.get('action'))):
            continue
        pools = [e['from'] for e in program['edges'] if e['to'] == n['id'] and by[e['from']]['kind'] in POOL_KINDS]
        if pools:
            return grasp_pool(schema, classifications, pool_id=pools[0], schemas=schemas)
    return []


def admissible_grasp_templates(schema, classifications=None, action=None, schemas=None):
    """Sorted names of the grasp templates admissible for a schema's action."""
    return sorted({g['grasp_template'] for g in admissible_grasps(schema, classifications, action, schemas)})
