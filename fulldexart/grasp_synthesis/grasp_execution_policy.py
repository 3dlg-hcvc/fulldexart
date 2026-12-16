"""How a grasp template is executed: the prehensile templates are placed and optimized; a template that says
prehensile: false (a press or a push) is only placed rigidly, by the push placement."""
from pathlib import Path

from fulldexart.representation import templates


def require_prehensile_fitting(grasp):
    if (grasp.get('meta') or {}).get('prehensile') is False:
        raise ValueError('Non-prehensile grasps permit rigid placement only; grasp fitting and primitive molding are disabled')


EXECUTION_MODES = ('prehensile', 'nonprehensile')


def grasp_execution(grasp_template):
    """'nonprehensile' when the grasp template says prehensile: false (rigid placement only), else 'prehensile'."""
    path = Path(templates.templates_root()) / grasp_template / templates.TEMPLATE_FILE
    taxonomy = templates.read_template(grasp_template)['taxonomy'] if path.exists() else {}
    return 'nonprehensile' if taxonomy.get('prehensile') is False else 'prehensile'


def filter_execution(pool, mode):
    """The grasps of a pool executed in `mode` ('prehensile' or 'nonprehensile')."""
    if mode not in EXECUTION_MODES:
        raise ValueError(f'grasp_execution must be one of {EXECUTION_MODES}, not {mode!r}')
    return [g for g in pool if grasp_execution(g['grasp_template']) == mode]

