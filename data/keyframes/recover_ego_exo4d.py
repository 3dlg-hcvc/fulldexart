"""Extract the Ego-Exo4D frames of keyframes.json from your own copy of the dataset into images/ (needs ffmpeg).

    python data/keyframes/recover_ego_exo4d.py <Ego-Exo4D folder>/takes
    python data/keyframes/recover_ego_exo4d.py --uids                      # the takes to download, as a command of the Ego-Exo4D downloader
"""
import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FPS = 30


def frames():
    """{image file: the take, video and frame it comes from} of every Ego-Exo4D keyframe"""
    entries = json.loads((HERE / "keyframes.json").read_text(encoding="utf-8"))["keyframes"]
    return {e["image"]: e["ego_exo4d"] for e in entries if e["ego_exo4d"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("takes", nargs="?", type=Path, help="the takes/ folder of Ego-Exo4D")
    ap.add_argument("--uids", action="store_true", help="print the download command for the takes")
    args = ap.parse_args()
    todo = frames()
    if args.uids:
        uids = sorted({f["take_uid"] for f in todo.values()})
        print("egoexo -o <folder> --parts takes --views ego --uids", *uids)
        return
    if args.takes is None:
        ap.error("give the takes/ folder, or --uids")
    missing = []
    for image, f in sorted(todo.items()):
        video = args.takes / f["take"] / f["video"]
        if not video.exists():
            missing.append(str(video))
            continue
        (HERE / image).parent.mkdir(exist_ok=True)
        seek = f"{f['frame'] / FPS:.4f}"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", seek, "-i", str(video), "-frames:v", "1", "-q:v", "2", str(HERE / image)], check=True)
    print(f"{len(todo) - len(missing)} of {len(todo)} frames extracted")
    for video in sorted(set(missing)):
        print("missing:", video)


if __name__ == "__main__":
    main()
