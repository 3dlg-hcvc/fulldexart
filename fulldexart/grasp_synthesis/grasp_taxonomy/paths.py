"""Locations of the grasp templates and the interaction schemas (the grasp_templates and interaction_schemas entries of
configs/paths.yaml).

  GRASP_ROOT/<template>/template.json     one grasp template (representation/templates.py)
  INT_ROOT/<category>.json                the interaction schemas of one object category (representation/schemas.py)
"""
from fulldexart.representation import schemas, templates

GRASP_ROOT = templates.templates_root()
INT_ROOT = schemas.schemas_root()
