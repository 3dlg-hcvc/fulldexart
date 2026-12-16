"""The deformable hand simulation: a deformable hand and an articulated part simulated together along the body's motion.

  bundle_inputs   the simulation's inputs of an interaction (with full_grid, fixed_grid, placement_grid_check, opposition, wrist_range)
  cosimulation    the hand-part co-simulation, run as a server (cosimulation.hand_server) stepped frame by frame
  deformable_hand the hand: tissue model and finite elements, the learned contact network and its training data
"""
