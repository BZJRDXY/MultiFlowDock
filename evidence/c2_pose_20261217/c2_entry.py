"""One UUID-bound process per rank. No reference data in the inference path."""
import os, sys, time
from datetime import timedelta
from pathlib import Path
import c2_run as train
from c1core import publish
from common import CARDS


def main():
    folder=Path(sys.argv[1]); rank=int(sys.argv[2])
    assert folder.parent.parent==train.OUT and folder.parent.name.startswith('job')
    spec=train.read(folder/'launch.json')
    phase=spec['mode'];cards=spec['cards'];world=len(cards)
    assert cards in ([4,5,7],[4,5,6,7]) and 0<=rank<world
    assert os.environ['C2_RUN_MODE']==phase==folder.name
    assert os.environ['CUDA_VISIBLE_DEVICES']==CARDS[cards[rank]] and train.torch.cuda.device_count()==1
    assert spec['plan']==train.read(train.OUT/'sealed50.json')['sha']
    assert spec['eval']==train.sha(train.DEST/'k10.json')
    assert all(train.sha(Path(p))==h for p,h in spec['versions'].items())
    dist=train.dist
    if phase in ('fit','qa'):
        dist.init_process_group('gloo',init_method=(folder/'init').as_uri(),rank=rank,world_size=world,
                                timeout=timedelta(minutes=12))
    started=time.time()
    try:
        if phase=='qa':train.check_run(folder,rank,world)
        elif phase=='fit':
            assert train.read(folder.parent/'qa'/'exit.json')['ok']
            assert train.read(folder.parent/'gate.json')['proceed']
            train.fit(folder,rank,world)
        elif phase in ('parent','tuned'):
            train.infer(folder,rank,world,None if phase=='parent' else folder.parent/'fit')
        else:raise ValueError(phase)
    finally:
        if dist.is_initialized():dist.destroy_process_group()
    publish(folder/f'rank{rank}.json',dict(rank=rank,card=cards[rank],uuid=CARDS[cards[rank]],pid=os.getpid(),
        peak=train.torch.cuda.max_memory_allocated(),start=started,finish=time.time()))


if __name__=='__main__':main()
