"""The deformable hand: the tissue model on the MANO skeleton, its finite elements, and the learned contact network.

  hand_model, anatomy, mano_surface, volumes   building the hand tissue model from MANO (scripts/build_hand_model.py)
  posing, hand_region     posing the hand; contact regions of its tissue
  fem, fem_kernels        the finite element solver and its element kernels
  settle                  closing the hand on a part until its contact forces reach their targets
  learned_contact, learn_model   the contact network and its training (scripts/train_contact_network.py)
  obstacles, retarget, grasp_solve, pose_track   signed distances, MANO poses, multi-contact solves, warm starts
  hand_data, learn_data, press_data, pinch_pull_data, oakink_grasp, grab_prep, grab_grasp, articulated_grasp
                          the network's training contacts
"""
