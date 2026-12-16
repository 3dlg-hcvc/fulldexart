"""The moving part of an articulated episode: its centre of mass (the vertex mean of the actuated parts in the world)."""
import json

import numpy as np


def moving_part_com(episode, src):
    """Centre of mass (vertex mean) of the actuated part (articulation_state.json affected_pids, world), or None; and the
    actuated part ids."""
    from fulldexart.scene import episode_object as EO
    try:
        state = json.loads((episode / 'stage3/articulation_state.json').read_text(encoding='utf-8'))
        pids = [int(p) for p in (state.get('affected_pids') or [])]
        if not pids:
            return None, []
        data = EO.load_object(episode / 'stage3')
        pw = data.get('part_world') or data.get('per_pid') or {}
        chunks = []
        for pid in pids:
            item = pw.get(pid) if isinstance(pw, dict) else None
            if item is None:
                continue
            v = item[0] if isinstance(item, (tuple, list)) else item
            chunks.append(np.asarray(v, float).reshape(-1, 3))
        if not chunks:
            return None, pids
        return np.concatenate(chunks).mean(0), pids
    except Exception as exc:  # noqa: BLE001
        print('   moving part COM unavailable:', type(exc).__name__, str(exc)[:120], flush=True)
        return None, []
