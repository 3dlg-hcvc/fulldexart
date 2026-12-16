import os

# GPU memory in segments that grow: blocks whose size changes from call to call (the contact network's) would pile up unused
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
