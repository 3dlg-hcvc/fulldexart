"""Sentence embeddings of the text descriptions with Kimodo's text encoder, so the language conditioning of the motion
prior sees the same text features as Kimodo: LLM2Vec (Llama 3 8B Instruct, MNTP, with its supervised adapter), one pooled
4096-d vector per text. Reads <text>/texts.json, writes <text>/emb_llm2vec.npy (float16, N x 4096). Needs one GPU and the
Kimodo package; the encoder weights come from the HuggingFace hub.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

BASE = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
ADAPTER = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"


def embed(text_dir):
    """emb_llm2vec.npy of the texts in `text_dir`."""
    from kimodo.model.llm2vec import LLM2VecEncoder
    with open(os.path.join(text_dir, "texts.json"), encoding="utf-8") as f:
        texts = json.load(f)
    enc = LLM2VecEncoder(base_model_name_or_path=BASE, peft_model_name_or_path=ADAPTER, dtype="bfloat16", llm_dim=4096,
                         device="cuda")
    out = np.zeros((len(texts), 4096), np.float16)
    t0 = time.time()
    for s in range(0, len(texts), 64):
        e, _ = enc(texts[s:s + 64])                                   # the encoder embeds one text at a time (repeatable)
        out[s:s + 64] = e[:, 0].float().cpu().numpy().astype(np.float16)
        if s % 1024 == 0:
            print(f"{s + 64}/{len(texts)} texts, {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(text_dir, "emb_llm2vec.npy"), out)
    n = out.astype(np.float32)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    i = [k for k, t in enumerate(texts) if "jog" in t][:1] + [k for k, t in enumerate(texts) if "sit" in t][:1]
    if len(i) == 2:
        print("cosine jog/sit:", float(n[i[0]] @ n[i[1]]), "| jog/nearest other jog:",
              max(float(n[i[0]] @ n[k]) for k, t in enumerate(texts) if "jog" in t and k != i[0]), flush=True)
    print(f"wrote {os.path.join(text_dir, 'emb_llm2vec.npy')} {out.shape}", flush=True)
