"""Jobs side by side: as many at once as the free main memory, the free GPU memory and the CPU cores allow (runtime.at_once).

A job runs in a process of its own on one of the visible GPUs. How many run at once does not change their results: no job reads what
another one writes, and a job that runs out of GPU memory stops (`stop_without_memory`) and is run again after the others.
"""
import os
import queue
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLANNED = 0.85                 # the share of the free memory that is given to the jobs
OUT_OF_MEMORY = 75             # the exit code of a process that ran out of GPU memory
GPU_SHARE = 'FULLDEXART_GPU_GB'        # environment variable of a job: its part of the GPU's memory (GB)


def free_ram_gb():
    """The free main memory in GB: the machine's, or what the memory limits set for this process (a cluster job's) leave of it."""
    info = dict(line.split(':') for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines())
    free = int(info['MemAvailable'].split()[0]) * 1024
    for line in Path('/proc/self/cgroup').read_text(encoding='utf-8').splitlines():
        _, kinds, group = line.split(':', 2)
        if not kinds:
            root, limit, used = '/sys/fs/cgroup', 'memory.max', 'anon'
        elif 'memory' in kinds.split(','):
            root, limit, used = '/sys/fs/cgroup/memory', 'memory.limit_in_bytes', 'total_rss'
        else:
            continue
        folder = Path(root + group)
        for f in (folder, *folder.parents):
            try:
                most = int((f / limit).read_text(encoding='utf-8'))            # 'max': no limit here
                stat = dict(x.split() for x in (f / 'memory.stat').read_text(encoding='utf-8').splitlines())
                free = min(free, most - int(stat[used]))
            except (OSError, ValueError, KeyError):
                continue
    return free / 2 ** 30


def visible_gpus(device='cuda:0'):
    """The GPUs for the jobs -> [(CUDA_VISIBLE_DEVICES value, free memory in GB)]: every visible one, or the one that `device`
    names when that is not the first."""
    import torch
    torch.cuda.empty_cache()                               # what this process keeps for later is free for the jobs
    named = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    gpus = [(named[k] if named else str(k), torch.cuda.mem_get_info(k)[0] / 2 ** 30) for k in range(torch.cuda.device_count())]
    if not gpus:
        raise RuntimeError('no GPU is visible to this process')
    first = torch.device(device).index or 0
    return gpus[first:first + 1] if first else gpus


def cpu_capacity():
    """Logical CPUs available to automatic workers, including inherited cgroup v2 caps."""
    cpus = len(os.sched_getaffinity(0))
    root = Path('/sys/fs/cgroup')
    try:
        groups = Path('/proc/self/cgroup').read_text().splitlines()
    except OSError:
        return cpus
    for line in groups:
        if not line.startswith('0::'):
            continue
        folder = root / line[3:].lstrip('/')
        if '..' in folder.parts:
            folder = root
        while True:
            try:
                quota, period = (folder / 'cpu.max').read_text().split()
                if quota != 'max' and int(period) > 0:
                    cpus = min(cpus, max(1, int(quota) // int(period)))
            except (OSError, ValueError):
                pass
            if folder == root:
                break
            folder = folder.parent
    return cpus


def fitting_jobs(ram_gb, cores=1):
    """How many jobs fit into the free main memory and on the CPU cores: at least one."""
    return max(1, min(int(PLANNED * free_ram_gb() / ram_gb), cpu_capacity() // cores))


def out_of_memory(code):
    """Whether a process with this exit code ran out of GPU memory, or was killed for its main memory."""
    return code in (OUT_OF_MEMORY, -signal.SIGKILL)


class Pool:
    """Runs jobs side by side; `ram_gb`, `gpu_gb` and `cores` are what one job takes at most. at_once: 'auto' or a number."""

    def __init__(self, at_once='auto', device='cuda:0', *, ram_gb, gpu_gb, cores=1):
        gpus = visible_gpus(device)
        room = [PLANNED * free / gpu_gb for _name, free in gpus]
        automatic = at_once == 'auto'
        if automatic:
            at_once = min(sum(int(x) for x in room), fitting_jobs(ram_gb, cores))
        self.at_once = max(1, int(at_once))
        taken = []
        counts = [0] * len(gpus)
        for _ in range(self.at_once):
            # Free memory limits concurrency but does not measure GPU speed.
            # Spread automatic jobs across devices that can fit another job.
            available = [k for k in range(len(gpus)) if counts[k] < int(room[k])]
            if automatic and available:
                k = min(available, key=lambda i: (counts[i], -room[i]))
            else:
                k = max(range(len(gpus)), key=lambda i: room[i] - counts[i])
            taken.append(k)
            counts[k] += 1
        self._places = queue.Queue()
        for k in taken:
            name, free = gpus[k]
            self._places.put({'CUDA_VISIBLE_DEVICES': name, GPU_SHARE: str(PLANNED * free / counts[k])})
        self._threads = ThreadPoolExecutor(self.at_once)

    def map(self, job, items):
        """job(item, env) for every item -> the results in order. env: the environment that puts the job's process on its GPU, which
        is cuda:0 there."""
        def run(item):
            place = self._places.get()
            try:
                return job(item, dict(os.environ, **place))
            finally:
                self._places.put(place)
        return list(self._threads.map(run, items))

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        self._threads.shutdown(cancel_futures=error is not None)


def stop_without_memory():
    """Ends this process as soon as it runs out of GPU memory: a step that catches the error would go on without its result."""
    import torch

    def stop(_device, needed, _limit, free):
        print(f'out of GPU memory: {needed / 2 ** 30:.2f} GB more were needed, {free / 2 ** 30:.2f} GB are free', file=sys.stderr, flush=True)
        os._exit(OUT_OF_MEMORY)
    torch._C._cuda_attach_out_of_memory_observer(stop)


def limit_gpu_memory(leave_gb=0.):
    """Keeps this process within its part of the GPU's memory (a job's share, else what is free), less `leave_gb` for a process that it
    starts: PyTorch gives back what it holds for later use before it takes more."""
    import torch
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    part = float(os.environ.get(GPU_SHARE) or (free + torch.cuda.memory_reserved()) / 2 ** 30)
    torch.cuda.set_per_process_memory_fraction(min(1., max(1., part - leave_gb) * 2 ** 30 / total))
