"""Grasp opposition: the groups of the hand that press against each other in a grasp.

A grasp candidate's id starts with its grasp template's name, followed by '__'. The templates listed in OPPOSING have a fixed
opposition. Any other grasp opposes the thumb, together with the palm when the palm is engaged, to the other engaged groups; a
grasp without the thumb presses all its engaged groups as one side (a hook).
"""

GROUPS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm')

OPPOSING = {
    'lateral': [['thumb'], ['index']],
    'power_tripod': [['thumb'], ['index', 'middle']],
    'palmar_pinch': [['thumb'], ['index']],
    'duck_wrap_4_finger': [['thumb'], ['index', 'middle', 'ring', 'little']],
    'duck_wrap_3_finger': [['thumb'], ['index', 'middle', 'ring', 'little']],
    'small_diameter': [['thumb', 'palm'], ['index', 'middle', 'ring', 'little']],
    'fixed_hook': [['index', 'middle', 'ring', 'little']],
}


def opposing_for(candidate, engaged):
    """The opposing sides of grasp candidate `candidate` whose engaged groups are `engaged` (names, in order): a list of sides,
    each a list of group names, or None when no group is engaged."""
    sides = OPPOSING.get(candidate.split('__')[0])
    if sides is not None:
        return sides
    eng = [g for g in (engaged or ()) if g in GROUPS]
    if 'thumb' in eng:
        a = ['thumb'] + (['palm'] if 'palm' in eng else [])
        b = [g for g in eng if g not in a]
        return [a, b] if b else [a]
    return [eng] if eng else None
