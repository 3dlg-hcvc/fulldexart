"""The placement energy: the score that ranks grasp placements (lower is better) and the placement gates.

A placement's energy is its grasp chord's energy (the part's geometry and physics) plus the hand's terms: the wrist prior as
surprisal under the wrist comfort model, penetration, clearance from the other parts, the painted pads' gap, the template's
size range, the hand-first collisions with the other parts and the grasped part inside the hand, the hand's adherence to its
chord, the contact area, and the palm projection (the share of the template's palm that lands on the part). The gates come
first: penetration or collision, the opposition not across the part, the pins not facing it, a non-target penetration.

The other parts (gate): 'hand_first' judges a placement measured hand first by its hand-first collisions alone; 'field' also
keeps the object's distance-field clearance from the other parts as a gate and a cost.
"""
import math

import numpy as np

AREA_MIN = 0.05                     # contact area: at most a 20x amplification of the quality
ADHERE_FREE_MM = 2.                 # adherence: the hand may leave its chord by this much for free
GATES = ('hand_first', 'field')     # how the other parts are judged (the module docstring)


def wrist_surprisal(comfort_pct):
    """The wrist prior as surprisal, -log(1 - pct / 100): the probability of a wrist pose at least this unusual at the stance,
    in the units of the energy's -log coverage and -log contact terms."""
    if comfort_pct is None:
        return 0.
    return -math.log(max(1. - float(comfort_pct) / 100., 1e-4))


def projection_term(row):
    """The palm projection: w x -log(coverage) for rows that carry `projection`."""
    from fulldexart.grasp_synthesis import palm_projection as PP
    p = row.get('projection') or {}
    if not p or not p.get('w'):
        return 0.
    return PP.energy(p.get('coverage', 0.), p['w'])


def _clearance(row, gate='hand_first'):
    """Clearance from the other parts (mm); under 'hand_first' a placement measured hand first is judged by its hand-first
    collisions instead."""
    return row.get('non_target_clearance_min_mm', 99.) if not (gate == 'hand_first' and row.get('hf')) else 99.


def seat_energy_terms(row, chord_e, gate='hand_first'):
    """The energy term by term ('chord' is the part's geometry and physics, everything else the hand) and its gates."""
    from fulldexart.grasp_synthesis import placement_comfort as SF
    opp = row.get('opposition') or {}
    clear = _clearance(row, gate)
    pen = row['penetration_max_mm']
    pads = row['pads_gap_mean_mm']
    t = dict(chord=float(chord_e), wrist=wrist_surprisal(row.get('comfort_pct')), penetration=0.05 * max(0., pen - 0.75),
             clearance=0.1 * max(0., -clear), pads=0.02 * pads, size=float(SF.size_range_violation(row)))
    hf_other = float(row.get('hf_other_mm') or 0.)
    if row.get('hf'):
        t['collision_other'] = 0.1 * max(0., hf_other - 0.75)
        t['collision_part'] = float(row.get('part_in_hand_w', 0.05)) * max(0., float(row.get('hf_part_mm') or 0.) - 1.5)
    if row.get('adhere_w'):
        t['adherence'] = float(row['adhere_w']) * max(0., float(row.get('adhere_mm') or 0.) - ADHERE_FREE_MM)
    if row.get('contact_mode') == 'mult':
        t['contact'] = -float(np.log(max(float(row.get('contact_area', 1.)), AREA_MIN)))
    gates = dict(penetration_or_collision=bool(pen > 2. or hf_other > 2.), opposition_not_across=bool(opp.get('between', 0) != opp.get('n', 0)),
                 pins_not_facing=bool(row.get('pins_facing', 1.) < 0.5), non_target_clearance=bool(clear < -SF.NON_TARGET_TOL_MM))
    terms = {k: round(float(v), 4) for k, v in t.items()}
    pt = projection_term(row)
    if pt:
        terms = dict(terms, projection=round(pt, 4))
    return terms, gates


def seat_energy(row, chord_e, gate='hand_first'):
    """(gate flags..., energy): sorts placements gates first, then by energy."""
    from fulldexart.grasp_synthesis import placement_comfort as SF
    opp = row.get('opposition') or {}
    opp_ok = opp.get('between', 0) == opp.get('n', 0)
    clear = _clearance(row, gate)
    pen = row['penetration_max_mm']
    pads = row['pads_gap_mean_mm']
    e = (chord_e + wrist_surprisal(row.get('comfort_pct')) + 0.05 * max(0., pen - 0.75) + 0.1 * max(0., -clear)
         + 0.02 * pads + SF.size_range_violation(row))
    hf_other = float(row.get('hf_other_mm') or 0.)
    if row.get('hf'):
        e += 0.1 * max(0., hf_other - 0.75) + float(row.get('part_in_hand_w', 0.05)) * max(0., float(row.get('hf_part_mm') or 0.) - 1.5)
    if row.get('adhere_w'):
        e += float(row['adhere_w']) * max(0., float(row.get('adhere_mm') or 0.) - ADHERE_FREE_MM)
    if row.get('contact_mode') == 'mult':                   # the quality exp(-aggregate) times the contact area, as an energy
        e = e - float(np.log(max(float(row.get('contact_area', 1.)), AREA_MIN)))
    k = (pen > 2. or hf_other > 2., not opp_ok, row.get('pins_facing', 1.) < 0.5, clear < -SF.NON_TARGET_TOL_MM, round(e, 4))
    t = projection_term(row)
    return k if not t else tuple(k[:-1]) + (round(k[-1] + t, 4),)


def gates_failed(row, gate='hand_first'):
    """True when the placement fails any placement gate."""
    return any(seat_energy(row, row.get('chord_energy', 0.), gate)[:-1])
