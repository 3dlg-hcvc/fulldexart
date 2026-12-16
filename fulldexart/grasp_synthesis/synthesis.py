"""Grasp synthesis of an interaction episode: the entry the pipeline runner calls.

`synthesize_episode` runs, per hand, the grasp synthesis round of every prehensile grasp template of the episode's pool
(placement, optimization, placement scoring; closings on the closed twin) and the push placements of its non-prehensile
templates. With grasp_synthesis.hand_selection = both, each hand has a round of its own and the grasp selection chooses between
them by the body; with plan, the round covers the hand the episode's hand plan names (both hands when its rule has no
preference and the wrist-cost rule keeps both).
"""
from pathlib import Path


def synthesize_episode(episode_dir, cfg, *, device=None, runs=None, threads=3, par_fit=2):
    """Grasp synthesis of one prepared interaction episode (its scene stages done; FileNotFoundError when the stance atlas or
    the stance ranking is missing). -> the episode record: per round its hands, pairs optimized / failing the gate, the
    closed-state plan, the push placements, and where the results are (result_dirs: the round folders <runs>/<round> and
    the closed twin's rounds; the validation rules are applied to a round by validation_rules.validate_episode)."""
    from fulldexart.grasp_synthesis import episode_round as DF
    from fulldexart.grasp_synthesis.synthesis_round import rounds_root
    ep = Path(episode_dir)
    runs = Path(runs) if runs is not None else rounds_root()
    device = device or cfg.runtime.device
    mode = cfg.grasp_synthesis.hand_selection
    if mode == 'both':
        rounds, hand = dict(left=['left'], right=['right']), {}
    elif mode == 'plan':
        sides, hand = DF.plan_sides(ep, device=device)
        rounds = dict(plan=sides)
    else:
        raise ValueError(f'grasp_synthesis.hand_selection: unknown value {mode!r}')
    records = DF.synthesize(ep, rounds, runs, cfg, device=device, threads=threads, par_fit=par_fit)
    record = dict(episode=ep.name, hand_selection=mode, runs=str(runs), rounds={t: dict(r, **hand) for t, r in records.items()})
    record['result_dirs'] = sorted({str(runs / t) for t in rounds} |
                                   {str(runs / f'{t}_cp') for t in rounds if (runs / f'{t}_cp').is_dir()})
    return record
