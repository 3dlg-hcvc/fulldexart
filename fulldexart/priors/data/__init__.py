"""Training data of the priors: the unified SMPL-X motion corpus built from public motion-capture datasets.

Every take of AMASS, CIRCLE, GRAB, OMOMO, ParaHome and SEED becomes one SMPL-X clip (30 Hz, Z up, metres, floor at
z = 0), listed in a manifest with a subject-disjoint train / val / test split and a per-frame motion quality check.
Entry point: scripts/build_motion_corpus.py.
"""
