"""Scoped Pro5000 GPU3 lease for the user-authorized Trunk continuation.

Reuse the existing cooperative SH CPU / EX GPU locking and idle admission.
This does not relax the older geometry task's GPU5/7 permission checks.
"""
from contextlib import contextmanager, ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


GPU_UUID = 'GPU-d4cec2ba-5995-0bef-cbb2-228c9ebb3521'
TASK_ROOT = Path('/data/exp/users/wuzheyu/outputs/evaluations/trunk_information_development_20261108_1000')
RUNTIME = Path('/data/exp/users/wuzheyu/outputs/evaluations/fm_capacity40_159800_until0830_20261028_211306/runtime.json')


def observe_idle():
    row = subprocess.check_output(['nvidia-smi', '-i', '3',
        '--query-gpu=index,uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip()
    index, uuid, memory, utilization = [v.strip() for v in row.split(',')]
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'], text=True)
    if index != '3' or uuid != GPU_UUID:
        raise RuntimeError('PRO_GPU3_IDENTITY_CHANGED:'+row)
    # A few MiB of driver overhead is not a live compute allocation.
    if int(memory) > 16 or int(utilization) != 0 or uuid in apps:
        raise RuntimeError('PRO_GPU3_NOT_IDLE_NO_PREEMPTION:'+row)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise RuntimeError('BIND_EXACT_PRO_GPU3_UUID')
    return row


@contextmanager
def lease(root, cpu_count=2, gpus=(3,)):
    if tuple(gpus) != (3,) or not root.resolve().is_relative_to(TASK_ROOT):
        raise ValueError('ONLY_THIS_TRUNK_TASK_PRO_GPU3_AUTHORIZED')
    import psutil
    before = observe_idle()
    rt = json.loads(RUNTIME.read_text())
    with ExitStack() as stack:
        gpu_fd = None
        for path, mode in [(Path(rt['shared_CPU_lock']), fcntl.LOCK_SH),
                           (root/'writer.lock', fcntl.LOCK_EX),
                           (Path(rt['GPU_lock_root'])/'gpu3.lock', fcntl.LOCK_EX)]:
            fd = stack.enter_context(path.open('a'))
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            if path.name == 'gpu3.lock':
                gpu_fd = fd
        after = observe_idle()
        if before != after:
            raise RuntimeError('PRO_GPU3_CHANGED_DURING_ADMISSION')
        affinity = os.sched_getaffinity(0)
        reserved = set()
        for proc in psutil.process_iter(['pid', 'cmdline', 'cpu_affinity'], ad_value=None):
            cpus = proc.info.get('cpu_affinity') or []
            if proc.pid != os.getpid() and proc.info.get('cmdline') and 0 < len(cpus) <= 32:
                reserved.update(cpus)
        load = psutil.cpu_percent(interval=.5, percpu=True)
        free = sorted((c for c in affinity if c not in reserved and load[c] <= 10),
                      key=lambda c: (load[c], c))
        if len(free) < cpu_count or psutil.virtual_memory().available < 128*2**30:
            raise RuntimeError('PRO_TRUNK_CPU_OR_RAM_HEADROOM')
        cpus = free[:cpu_count]
        os.sched_setaffinity(0, set(cpus))
        stack.callback(os.sched_setaffinity, 0, affinity)
        yield dict(pid=os.getpid(), started_unix=time.time(), CPUs=cpus,
            GPUs=[dict(gpu=3, before=before, after=after)], GPU_fds=[gpu_fd.fileno()],
            allowed_physical_gpu_indices=[3], CUDA_VISIBLE_DEVICES=GPU_UUID,
            cuda_to_physical_mapping=[dict(cuda_index=0, physical_index=3, uuid=GPU_UUID)])
