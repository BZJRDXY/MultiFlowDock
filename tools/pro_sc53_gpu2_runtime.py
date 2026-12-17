"""Task-scoped Pro5000 GPU2 admission; never queries/uses GPU6 for work."""
from contextlib import contextmanager, ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import time

GPU_UUID = 'GPU-b1fa758f-cee6-8496-ef22-9e437f105e5b'
TASK_ROOT = Path('/data/exp/users/wuzheyu/outputs/evaluations/trunk_sc53_fit100_20261111_2315')
CPU_LOCK = Path('/data/exp/users/wuzheyu/outputs/joint_diagnosis_cpu16.lock')
GPU_LOCK = Path('/data/exp/users/wuzheyu/datasets/cache/RunsNPoses_experimental_apo_20261004/gpu_build_locks/gpu2.lock')


def observe_idle():
    row = subprocess.check_output(['nvidia-smi','-i','2',
        '--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
    index,uuid,memory,utilization = [x.strip() for x in row.split(',')]
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    if index != '2' or uuid != GPU_UUID or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise RuntimeError('SC53_GPU2_IDENTITY_OR_BINDING:'+row)
    if float(memory) > 128 or float(utilization) != 0 or uuid in apps:
        raise RuntimeError('SC53_GPU2_NOT_IDLE_NO_PREEMPTION:'+row)
    return row


@contextmanager
def lease(output, cpu_count=16):
    import psutil
    output=Path(output).resolve()
    if not output.is_relative_to(TASK_ROOT):
        raise ValueError('SC53_OUTPUT_OUTSIDE_AUTHORIZED_RUN')
    before=observe_idle()
    with ExitStack() as stack:
        for path,mode in ((CPU_LOCK,fcntl.LOCK_SH),(GPU_LOCK,fcntl.LOCK_EX),(output/'writer.lock',fcntl.LOCK_EX)):
            fd=stack.enter_context(path.open('a'))
            fcntl.flock(fd,mode|fcntl.LOCK_NB)
        after=observe_idle()
        reserved=set()
        for p in psutil.process_iter(['pid','cmdline','cpu_affinity'],ad_value=None):
            cpus=p.info.get('cpu_affinity') or []
            if p.pid != os.getpid() and p.info.get('cmdline') and 0<len(cpus)<=32:
                reserved.update(cpus)
        affinity=os.sched_getaffinity(0)
        load=psutil.cpu_percent(interval=.3,percpu=True)
        free=sorted((i for i in affinity if i not in reserved and load[i]<=20),key=lambda i:(load[i],i))
        requested=cpu_count
        cpu_count=min(cpu_count,len(free))
        if cpu_count<min(requested,4) or psutil.virtual_memory().available<64*2**30:
            raise RuntimeError('SC53_CPU_RAM_ADMISSION')
        os.sched_setaffinity(0,set(free[:cpu_count]))
        stack.callback(os.sched_setaffinity,0,affinity)
        started=time.time()
        yield dict(pid=os.getpid(),physical_GPU=2,uuid=GPU_UUID,CPUs=free[:cpu_count],
                   requested_CPUs=requested,
                   started_unix=started,before=before,after=after)
