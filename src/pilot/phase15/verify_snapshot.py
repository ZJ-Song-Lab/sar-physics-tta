"""End-to-end integrity report once the SSH snapshot is complete."""
from pathlib import Path
import hashlib,json,sys,subprocess
from collections import Counter
from datetime import datetime
base=Path(__file__).resolve().parent
backup=base.parents[2]/'SAR_server_backup'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    tag=backup/'initial_verified.json'
    final=json.loads(tag.read_text())
    manifest=backup/'initial_manifest.json'
    assert digest(manifest)==final['manifest_sha256']
    files=json.loads(manifest.read_text())['files']
    prior=json.loads((backup/'prelaunch_manifest.json').read_text())['files']
    assert all(files[n][0:2]==f[0:2] for n,f in prior.items())
    assert len(files)==final['files']
    for n,(size,h,t) in files.items():
        p=backup/'4-dinghuibianyua'/n
        assert p.stat().st_size==size and digest(p)==h,n
    for n,(size,h,t) in files.items():
        if n.startswith('phase15/') and (n.endswith('.csv') or n.endswith('.log') or n.endswith('.pt') or n.endswith('.npz')):
            p=base.parent/n
            assert p.exists() and digest(p)==h,n
    checks=[]
    for group in ('main','nested','transfer','radiometry','exposure','rescaled'):
        p=base if group=='main' else base/group
        checks.append(json.loads((p/'local_check.json').read_text()))
    assert sum(r['rows'] for r in checks)==3940
    assert sum(r['archives'] for r in checks)==160
    info=dict(snapshot=final,original_unchanged=len(prior),rescored=sum(r['rows'] for r in checks),
              max_abs_error=max(r['max_abs_error'] for r in checks),results=checks)
    (base/'verification.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info))
if __name__=='__main__':verify()
