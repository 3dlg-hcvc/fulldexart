"""Train the learned contact model of the deformable hand on solutions of the hand tissue model.

    python scripts/train_contact_network.py --role cosimulation --data DIR --out OUT [--init FILE] [--device cuda:0]
    python scripts/train_contact_network.py --role cosimulation --data DIR --out OUT --evaluate-only

configs/training/contact_network_<role>.yaml gives the stage: the shard folders under DIR (one per contact regime, written
by fulldexart.hand_simulation.deformable_hand.learn_data), the network it starts from (init: the released initialisation
<weights>/deformable_hand/contact_network_init.pt; grasp: the released grasp network), the optimiser settings and the
held-out sets. The network is written to OUT/contact_network_<role>.pt (the pipeline reads it from
<weights>/deformable_hand/), the validation losses to OUT/train_log.json and the held-out errors to OUT/eval_<set>.json.
--evaluate-only scores the released network of the role on the held-out sets.
"""
import argparse
import os
import sys

import torch
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fulldexart import config  # noqa: E402
from fulldexart.hand_simulation.deformable_hand import learn_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--role", required=True, choices=["grasp", "cosimulation"],
                    help="network to train (configs/training/contact_network_<role>.yaml)")
    ap.add_argument("--data", required=True, help="folder with the shard folders the configuration names")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--init", default=None, help="checkpoint to start from (default: the configuration's init network)")
    ap.add_argument("--device", default=None, help="torch device (default: runtime.device of configs/pipeline)")
    ap.add_argument("--evaluate-only", action="store_true", help="score the released network of the role")
    a = ap.parse_args()
    runtime = config.load().runtime
    device = torch.device(a.device or runtime.device)
    with open(os.path.join(REPO, "configs", "training", f"contact_network_{a.role}.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    folders = lambda names: [os.path.join(a.data, n) for n in names]
    os.makedirs(a.out, exist_ok=True)
    if a.evaluate_only:
        net = learn_model.load_contact_network(a.role, device)
    else:
        init = a.init or learn_model.weights_file(cfg["init"])
        net = learn_model.train(folders(cfg["data"]), init, os.path.join(a.out, f"contact_network_{a.role}.pt"),
                                os.path.join(a.out, "train_log.json"), cfg["epochs"], cfg["lr"], cfg["batch"],
                                cfg["force_w"], cfg["pen_w"], device, seed=runtime.seed)
    for name, split in cfg["evaluate"].items():
        learn_model.evaluate(net, folders([name]), split, folders([cfg["baseline_from"]]),
                             os.path.join(a.out, f"eval_{name}.json"), device)


if __name__ == "__main__":
    main()
