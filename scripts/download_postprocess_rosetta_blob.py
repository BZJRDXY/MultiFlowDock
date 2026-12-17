"""Download a digest-pinned public official image layer, never execute it.

Reads a short-lived public CDN URL from stdin, keeps it out of stdout/logs.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import requests

p = json.load(sys.stdin)
out = Path(p['output'])
assert out.is_relative_to(Path('/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016'))
assert not out.exists()
start = time.monotonic()
h = hashlib.sha256()
n = 0
last = start
with requests.get(p['url'], stream=True, timeout=(20, 90)) as response:
    response.raise_for_status()
    with out.with_suffix(out.suffix+'.partial').open('xb') as f:
        for chunk in response.iter_content(4*1024*1024):
            f.write(chunk)
            h.update(chunk)
            n += len(chunk)
            if time.monotonic()-last > 45:
                print(json.dumps(dict(bytes=n, seconds=time.monotonic()-start)), flush=True)
                last = time.monotonic()
assert h.hexdigest() == p['sha256'], 'OFFICIAL_BLOB_CHECKSUM_MISMATCH'
assert n == p['size'], 'OFFICIAL_BLOB_SIZE_MISMATCH'
os.replace(out.with_suffix(out.suffix+'.partial'), out)
receipt = dict(source='official Docker Hub rosettacommons/rosetta linux/amd64',
               image_manifest='sha256:59b9166d5cf3f5e06e95df42be1f363855e19542e2b5c82bc06a67cb2e027980',
               layer_sha256=h.hexdigest(), bytes=n, seconds=time.monotonic()-start, path=str(out))
out.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt), flush=True)
