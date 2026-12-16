"""The scene stages of an episode: everything the grasp synthesis and the body motion need before a grasp is chosen.

  placement      every admissible grasp template placed on the object (grasp_placement)
  body_seed      a neutral body in front of the placed grasp, and the motion of the part (body_seed)
  stance_atlas   the free places to stand around the object (stance_places)
  stance_search  these places in the order of their promise, and the hands to try (stance_search)

Each stage runs in its own process and writes its output to stage3/logs/<stage>.log of the episode.

    python -m fulldexart.scene.prepare EPISODE [--device cuda:0] [--template-orientation] [--at-once auto]"""

import argparse
import subprocess
import sys
from pathlib import Path

STAGES = dict(
    placement="grasp_placement",
    body_seed="body_seed",
    stance_atlas="stance_places",
    stance_search="stance_search",
)


def run(episode_dir, *, device="cuda:0", use_recording=True, at_once="auto") -> dict:
    """Run the stages of an episode in order -> dict(status='ok'), or dict(status='failed', stage, log) after the first one that fails, for
    the caller to decide. `use_recording`: the placement orients the hand as in the annotated keyframe, else as in the template. `at_once`:
    how many templates it places at the same time (runtime.at_once)."""
    logs = Path(episode_dir) / "stage3/logs"
    logs.mkdir(parents=True, exist_ok=True)
    for stage, module in STAGES.items():
        command = [sys.executable, "-u", "-m", f"fulldexart.scene.{module}", str(episode_dir), "--device", device]
        if stage == "placement":
            command += ["--at-once", str(at_once)] + ([] if use_recording else ["--template-orientation"])
        with open(logs / f"{stage}.log", "w", encoding="utf-8") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            print(f"{Path(episode_dir).name}: the {stage} stage failed (exit {code}), see {log.name}", flush=True)
            return dict(status="failed", stage=stage, log=log.name)
    return dict(status="ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the scene stages of an episode.")
    parser.add_argument("episode", help="episode folder")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--template-orientation",
        action="store_true",
        help="the hand orientation of the templates, not of their annotated keyframes",
    )
    parser.add_argument("--at-once", default="auto", help="templates placed at the same time: auto or a number (runtime.at_once)")
    args = parser.parse_args()
    if run(args.episode, device=args.device, use_recording=not args.template_orientation, at_once=args.at_once)["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
