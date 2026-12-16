"""Build the deformable hand model (skin, bones, nails and tissue tetrahedra of the hand tissue model) from MANO.

    python scripts/build_hand_model.py [--mano DIR] [--out DIR]

Reads DIR/MANO_RIGHT.pkl of a MANO download (default: the mano_models entry of configs/paths.yaml) and writes
OUT/hand_model.npz (default: the hand_model entry), which the hand simulation reads. The model is derived from MANO and is
not distributed with this repository. The build takes a few minutes on a CPU.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart import paths  # noqa: E402
from fulldexart.hand_simulation.deformable_hand import hand_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mano", default=None, help="folder with MANO_RIGHT.pkl (default: mano_models of configs/paths.yaml)")
    ap.add_argument("--out", default=None, help="output folder (default: hand_model of configs/paths.yaml)")
    a = ap.parse_args()
    mano = os.path.join(a.mano or paths.get("mano_models"), "MANO_RIGHT.pkl")
    out = a.out or paths.get("hand_model")
    summary = hand_model.build(out, mano)
    print(json.dumps(summary, indent=1))
    print(f"wrote {os.path.join(out, 'hand_model.npz')}")


if __name__ == "__main__":
    main()
