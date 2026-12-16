"""Text descriptions aligned with the motion-prior arrays (<prior_training_data>/text/), for the language conditioning.

Per source:
  seed      the capture sentences as given (mirrored takes carry left/right-swapped text)
  parahome  the per-action segments of the dataset's text_annotation.json (frame ranges at 30 fps), and "A, then B" for
            adjacent actions (gap <= 1 s)
  grab      intent and object as a sentence ("drink mug" -> "a person drinks from the mug")
  omomo     "manipulate <object>" -> "a person moves the <object>"
  circle    "reaching / transition in <room>_<target>_..." -> "a person reaches toward the <target> in the <room>" /
            "a person walks to the next spot in the <room>"
  amass     no text
Every text also gets its left/right-swapped twin (for the mirror augmentation in training).
Writes texts.json (list; index = text id), mirror.npy (text id -> id of the swapped text), stats.json and per split
<split>.npz: clip_text (per clip of the motion split, -1 = none), and for segment-annotated clips seg_run, seg_start,
seg_end (run-local frames, end exclusive), seg_text, seg_chain (bool: "A, then B") and seg_mid (chains: the transition
frame).
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from fulldexart.priors.models.format import load_clip

from . import corpus
from .motion import MIN_RUN
from .pose import SPLITS

MIN_SEG = 0.5                         # shortest segment kept inside a run (s)

GRAB_VERB = {
    "browse": "browses through the {o}", "brush": "brushes with the {o}", "call": "makes a call with the {o}",
    "chop": "chops with the {o}", "clean": "cleans the {o}", "cook": "cooks with the {o}", "drink": "drinks from the {o}",
    "eat": "eats the {o}", "fly": "flies the {o} around", "inspect": "inspects the {o}", "lift": "lifts the {o}",
    "offhand": "hands the {o} to someone", "open": "opens the {o}", "pass": "passes the {o} from one hand to the other",
    "peel": "peels the {o}", "play": "plays with the {o}", "pour": "pours from the {o}", "screw": "screws in the {o}",
    "see": "looks through the {o}", "set": "sets the {o}", "shake": "shakes the {o}", "squeeze": "squeezes the {o}",
    "stamp": "stamps with the {o}", "staple": "staples with the {o}", "switchON": "switches on the {o}",
    "takepicture": "takes a picture with the {o}", "toast": "raises the {o} for a toast", "use": "uses the {o}",
    "wear": "puts on the {o}",
}
OBJ = {
    "alarmclock": "alarm clock", "cubelarge": "large cube", "cubemedium": "medium cube", "cubesmall": "small cube",
    "cylinderlarge": "large cylinder", "cylindermedium": "medium cylinder", "cylindersmall": "small cylinder",
    "doorknob": "door knob", "eyeglasses": "glasses", "fryingpan": "frying pan", "gamecontroller": "game controller",
    "lightbulb": "light bulb", "piggybank": "piggy bank", "pyramidlarge": "large pyramid", "pyramidmedium": "medium pyramid",
    "pyramidsmall": "small pyramid", "spherelarge": "large ball", "spheremedium": "medium ball", "spheresmall": "small ball",
    "stanfordbunny": "toy bunny", "toruslarge": "large ring", "torusmedium": "medium ring", "torussmall": "small ring",
    "waterbottle": "water bottle", "wineglass": "wine glass", "clothesstand": "clothes stand", "floorlamp": "floor lamp",
    "largebox": "large box", "largetable": "large table", "plasticbox": "plastic box", "smallbox": "small box",
    "smalltable": "small table", "trashcan": "trash can", "whitechair": "white chair", "woodchair": "wooden chair",
    "vacuum": "vacuum cleaner", "towels": "towels", "trash": "trash bin", "cubbies": "cubbies",
}
ROOM = {"bathroom": "bathroom", "bedroom": "bedroom", "closet": "closet", "kitchen": "kitchen", "living": "living room",
        "office": "office", "dining": "dining room", "hallway": "hallway", "laundry": "laundry room",
        "laundryroom": "laundry room", "livingroom": "living room", "diningroom": "dining room"}


def obj(o):
    return OBJ.get(o, o)


def mirror_text(t):
    """`t` with left / right (and clockwise / counterclockwise) swapped."""
    swap = {"left": "right", "right": "left", "leftward": "rightward", "rightward": "leftward", "leftwards": "rightwards",
            "rightwards": "leftwards", "clockwise": "counterclockwise", "counterclockwise": "clockwise",
            "anticlockwise": "clockwise", "counter-clockwise": "clockwise"}
    def rep(m):
        w = m.group(0)
        r = swap[w.lower()]
        return r.capitalize() if w[0].isupper() else r
    return re.sub(r"\b(counter-clockwise|counterclockwise|anticlockwise|clockwise|leftwards|rightwards|leftward|rightward|left|right)\b",
                  rep, t, flags=re.IGNORECASE)


def clip_sentence(source, text):
    """the sentence of a clip from its manifest text (None for sources without clip-level text)."""
    t = str(text).strip()
    if source == "seed":
        return t
    if source == "grab":
        verb, *o = t.split()
        o = obj(" ".join(o))
        if verb == "shake" and o == "hand":
            return "a person shakes hands with someone"
        return "a person " + GRAB_VERB.get(verb, verb + " the {o}").format(o=o)
    if source == "omomo":
        return f"a person moves the {obj(t.split()[-1])}"
    if source == "circle":
        act, scene = t.split(" in ", 1)
        act = act.split()[-1]
        parts = scene.split("_")
        room = ROOM.get(re.sub(r"\d+$", "", parts[0]), re.sub(r"\d+$", "", parts[0]))
        target = obj(parts[1]) if len(parts) > 1 else ""
        if act == "reaching":
            return f"a person reaches toward the {target} in the {room}" if target else f"a person reaches out in the {room}"
        return f"a person walks to the next spot in the {room}"
    return None


def parahome_segments(seq_dir, clip_id, runs, starts, ends, tid):
    """A ParaHome clip's annotated actions inside its runs: (run, start, end (run-local frames, exclusive), text id,
    chain, mid) for every action of at least MIN_SEG seconds, plus "A, then B" for adjacent actions (gap <= 1 s; mid = the
    transition frame). tid maps a sentence to its text id; -1 skips it."""
    f = os.path.join(seq_dir, clip_id.removesuffix("_M"), "text_annotation.json")
    if not os.path.exists(f):
        return []
    with open(f, encoding="utf-8") as fh:
        ann = sorted((tuple(map(int, k.split())), re.sub(r"\bSTH\b", "something", v.strip())) for k, v in json.load(fh).items())
    out = []
    for r, s0, e0 in zip(runs, starts, ends):
        kept = []
        for (fa, fb), txt in ann:                                                   # clip frame ranges (30 fps source)
            lo, hi = max(fa, s0), min(fb, e0)
            if hi - lo >= int(MIN_SEG * 30):
                kept.append((lo - s0, hi - s0, txt))
        for k, (lo, hi, txt) in enumerate(kept):
            t = tid(txt)
            if t >= 0:
                out.append((int(r), lo, hi, t, False, -1))
            if k + 1 < len(kept) and kept[k + 1][0] - hi <= 30:                     # adjacent (gap <= 1 s): "A, then B"
                nxt = kept[k + 1]
                t = tid(f"{txt}, then {nxt[2][0].lower() + nxt[2][1:]}")
                if t >= 0:
                    out.append((int(r), lo, nxt[1], t, True, (hi + nxt[0]) // 2))   # mid: the transition between the actions
    return out


def run_bounds(clip, qc):
    """start / end clip frames of a clip's runs, as motion.clip_runs forms them."""
    d = load_clip(clip)
    T = len(d["transl"])
    keep = d["valid"].astype(bool)
    if os.path.exists(qc):
        with np.load(qc) as z:
            if len(z["keep_motion"]) == T:
                keep &= z["keep_motion"]
    e = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
    starts, ends = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
    ok = (ends - starts) >= int(round(MIN_RUN * 30))
    return starts[ok], ends[ok]


def build(out, motion_dir, root, parahome):
    """the text arrays of the motion-prior arrays in `motion_dir` (corpus at `root`, ParaHome dataset at `parahome`)."""
    os.makedirs(out, exist_ok=True)
    seq_dir = os.path.join(parahome, "seq")
    clips = corpus.manifest(root, ["uid", "source", "clip_id", "text"]).set_index("uid")
    texts, index = [], {}

    def tid(t):
        if t not in index:
            index[t] = len(texts); texts.append(t)
        return index[t]

    stats = {}
    for split in SPLITS:
        z = np.load(os.path.join(motion_dir, f"{split}.npz"))
        uids = [str(u) for u in z["uids"]]
        clip_text = np.full(len(uids), -1, np.int64)
        seg = {"run": [], "start": [], "end": [], "text": [], "chain": [], "mid": []}
        run_clip, run_len = z["run_clip"], z["run_len"]
        for ci, u in enumerate(uids):
            src, cid = u.split(":", 1)
            if src == "parahome":
                starts, ends = run_bounds(corpus.clip_file(root, src, cid), corpus.qc_file(root, src, cid))
                runs = np.nonzero(run_clip == ci)[0]
                if len(runs) != len(starts) or not np.array_equal(run_len[runs], ends - starts):
                    print(f"warning: run layout of {u} does not match the arrays; skipped", flush=True)
                    continue
                for r, lo, hi, t, ch, mid in parahome_segments(seq_dir, cid, runs, starts, ends, tid):
                    for k, v in zip(("run", "start", "end", "text", "chain", "mid"), (r, lo, hi, t, ch, mid)):
                        seg[k].append(v)
                continue
            if u not in clips.index or pd.isna(clips.loc[u, "text"]):
                continue
            sent = clip_sentence(src, clips.loc[u, "text"])
            if sent:
                clip_text[ci] = tid(sent)
        np.savez(os.path.join(out, f"{split}.npz"), clip_text=clip_text, seg_run=np.array(seg["run"], np.int64),
                 seg_start=np.array(seg["start"], np.int64), seg_end=np.array(seg["end"], np.int64),
                 seg_text=np.array(seg["text"], np.int64), seg_chain=np.array(seg["chain"], bool),
                 seg_mid=np.array(seg["mid"], np.int64))
        stats[split] = {"clips": len(uids), "clips_with_text": int((clip_text >= 0).sum()), "segments": int(sum(not c for c in seg["chain"])),
                        "chains": int(sum(seg["chain"]))}
        print(split, stats[split], flush=True)
    i = 0
    while i < len(texts):                                                          # close the set under mirroring
        tid(mirror_text(texts[i])); i += 1
    mirror = np.array([index[mirror_text(t)] for t in texts], np.int64)
    with open(os.path.join(out, "texts.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(texts, indent=0))
    np.save(os.path.join(out, "mirror.npy"), mirror)
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"texts": len(texts), **stats}, indent=1))
    print(f"{len(texts)} distinct texts (with their mirrored twins) -> {out}", flush=True)
