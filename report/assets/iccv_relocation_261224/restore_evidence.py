"""Verify exact evidence bytes; optionally restore without overwriting other content."""
from pathlib import Path,PurePosixPath
import argparse,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--out',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parent;count=0;total=0
for bundle in ('data.json','provenance.json','code.json'):
 for name,v in json.loads((root/bundle).read_text())['files'].items():
  rel=PurePosixPath(name)
  if rel.is_absolute() or '..' in rel.parts:raise ValueError(name)
  b=v['text'].encode('utf-8');assert len(b)==v['bytes']
  assert hashlib.sha256(b).hexdigest()==v['sha256'],name
  if a.out:
   target=a.out/Path(*rel.parts)
   if target.exists():assert target.read_bytes()==b,f'refusing overwrite: {target}'
   else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
  count+=1;total+=len(b)
print(json.dumps({'verified_files':count,'verified_bytes':total,'restored_to':str(a.out) if a.out else None}))
