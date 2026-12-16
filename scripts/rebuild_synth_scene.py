"""Rebuild the 3D scene of a FullDexArt-Synth episode from its scene description, the HSSD scene files and the Artiverse objects.

    python scripts/rebuild_synth_scene.py --scene EPISODE/scene.json --out scene.glb
    python scripts/rebuild_synth_scene.py --scene EPISODE/scene.json --episodes FOLDER

--out writes the scene at the start of the episode as one GLB file, in the frame of the episode's motion (--frame for another).
--episodes writes an interaction episode into FOLDER for scripts/run_episode.py: the scene files, and the interaction compiled on the
placed object. The interaction and the part come from the episode.json beside the scene description, or from --task and --part; the
start and the amount of the motion are drawn with --seed. A bottle opening gives two episode folders.

Set `hssd_scenes` and `artiverse` in configs/paths.yaml; --episodes also reads `hssd`.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fulldexart.scene import synth_scene  # noqa: E402


def write_episodes(scene, root, task, part, variant, seed):
    """Write the episode folder(s) of an interaction on the object of a scene -> the folders."""
    from fulldexart.pipeline.plans import plan_node
    from fulldexart.pipeline.plans.task import compile_episodes
    from fulldexart.representation.schemas import get_schema
    from fulldexart.scene import config
    from fulldexart.scene.compile_episode import compile_scene_episode, interaction_short, model_short

    o = scene['object']
    node = plan_node(get_schema(task)[1])
    names = [f"{o['category']}__{interaction_short(o['category'], task)}"]
    if node is not None:
        assets = config.asset_dir('artiverse', o['category'], o['source'], o['model_id'])
        episodes = compile_episodes(get_schema(task)[1], node, assets, names[0])
        names = list(episodes)
        if len(names) == 2:  # a bottle opening: its part is the closure, the second episode's
            part = episodes[names[1]]['joint']['pid']
    folders = [Path(root) / f"{n}__{model_short(o['model_id'])}p{part}__{variant}" for n in names]
    for folder, record in zip(folders, ('episode_filter', 'partner_episode_filter')):
        synth_scene.write_episode(scene, folder, record)
    return compile_scene_episode(folders[0], part, task, seed=seed, asset_edits=o.get('asset_edits'), part_parents=o.get('part_parents'))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--scene', type=Path, required=True, help="the episode's scene.json")
    ap.add_argument('--out', type=Path, help='GLB file to write the scene to')
    ap.add_argument('--frame', choices=('episode', 'hssd', 'render_world'), default='episode', help='frame of --out (default: episode)')
    ap.add_argument('--episodes', type=Path, help='folder to write the interaction episode into')
    ap.add_argument('--task', help='interaction schema id (default: the one of the episode.json beside the scene description)')
    ap.add_argument('--part', type=int, help='id of the part the interaction moves (default: as --task)')
    ap.add_argument('--seed', type=int, default=0, help='seed of the start and the amount of the motion')
    a = ap.parse_args()
    if not (a.out or a.episodes):
        ap.error('nothing to write: give --out or --episodes')
    scene = synth_scene.load(a.scene)
    if a.out:
        synth_scene.export_glb(synth_scene.build_scene(scene, a.frame), a.out)
        print(a.out)
    if a.episodes:
        (task, part) = (a.task, a.part)
        if task is None or part is None:
            beside = a.scene.with_name('episode.json')
            if not beside.exists():
                ap.error(f'no {beside.name} beside the scene description: give --task and --part')
            episode = json.loads(beside.read_text(encoding='utf-8'))
            task = task or episode['task']
            part = episode['object']['manipulated_part']['pid'] if part is None else part
        for folder in write_episodes(scene, a.episodes, task, part, a.scene.resolve().parent.name, a.seed):
            print(folder)


if __name__ == '__main__':
    main()
