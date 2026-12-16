"""Interaction episodes: an articulated object in a room, an interaction schema bound to one of its parts, and what the grasp synthesis
and the body motion need before a grasp is chosen.

Objects
  config                     the object collections and the folders of an episode
  asset, asset_split         an object's joints and size; the objects of each split
  part_tree, segmented_glb   which part hangs on which; the mesh with its parts
  part_mass                  masses of the moving parts
  part_obstruction           which parts must be opened before another can move
  attached_parts             parts that move along although the hierarchy does not say so
  interaction_heuristics     the catalog of movable parts and their labels, with faucet_handle_shape, furniture_handle_type, part_shape and
                             interaction_categories

Episodes
  compile_episode  binds a schema to a part of an object and writes the episode (compile_episode, compile_scene_episode)
  interaction_program        follows the schema's program, with interaction_applicability, interaction_quantities, interaction_relations,
                             interaction_fitting_strategies, interaction_hands and part_states
  episode_frame              the y-up frame the episode is solved in
  episode_object             the object of an episode, placed in the scene and over its motion

Stages (prepare runs them in order)
  grasp_placement           placement of every admissible grasp template, oriented as in its annotated_keyframes
  body_seed     a neutral body in front of the placed grasp, with grasp and compiled_interaction_targets
  stance_places  the free places to stand around the object, with circle_radius, episode_scene_filter, hssd_rooms, hssd_scene
  stance_search       their order and the hands to try

Geometry of the scene and the object
  object_collision           the object as a distance field
  moving_part_barrier        the object, still and moving, as barriers of the body
  scene_environment_collision, scene_occupancy, room_access, room_geometry   the room: as a distance field, as solids, for access, its outline
  task_hand_contact, floor_contact   where the placed hand touches the part; the soles on the floor

The grasp of an episode, for the grasp synthesis
  joint_grasp_optimizer      the placed template as the starting point of the optimization, with articulation_seating, regrip and
                             part_mesh_repair
  native_smplx_hand          the hand of the SMPL-X body itself, with native_hand_factorization, body_model and pose_refinement
  pad_contact, non_target_contact, finger_surface_collision, hand_joint_bounds, superquadric_material, manipulation_contact_objectives
                             contact of the pads, clearance from other parts, finger collision, joint ranges, projections and drive
  hand_comfort_gate          comfort of the wrist for a standing body
  episode_scene              the object and the places to stand, for the searches
  publish_verified_grasps    copies of an optimized grasp
"""
