"""The hand-part co-simulation.

  hand_server       the server process and its client side (start, request, save, stop)
  stepper           FollowStepper: the frame step and its phases
  approach          the approach (approach_planner: the trajectory optimisation; approach_start: where it starts)
  contact_solve     a manipulation frame: part position, compliant wrist, grip targets
  release           the release (release_planner, separation, reach, unloading)
  press, carried_part, free_part   one-sided presses, parts the hand carries, the part's own dynamics
  checks            checks of planned approaches and releases
  part, part_model  the part's joint and resistance; the part model written into the bundle
  arm, fields, bundle, hand_fit    the arm, distance fields, bundle reading, placing the hand
"""
