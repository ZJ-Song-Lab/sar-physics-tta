"""A portable bundle for inspecting scores and figures. The full model archive stays separate."""
import json,zipfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
out=root.parents[2]/'SAR_server_backup'/'SAR_15_18_review.zip'
report=json.loads((root/'verification.json').read_text())
assert report['rescored']==3940
items=[]
for f in root.rglob('*'):
    if not f.is_file() or f.suffix not in ('.py','.csv','.md','.json','.png','.pdf','.log'):continue
    if 'external_cache' in f.parts:continue
    items.append(f)
items.extend([root.parent/'metrics.py',root.parent/'phase13/prepare_inputs.py',root.parent/'phase13/experiment.py',root.parent/'phase5/means.csv'])
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(items):z.write(f,f.relative_to(root.parent).as_posix())
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print(out,len(items),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())

