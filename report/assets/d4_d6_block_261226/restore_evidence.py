"""Verify exact text bundles; optionally restore into a new directory."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path);a=p.parse_args();root=Path(__file__).resolve().parent
if a.out:a.out.mkdir(parents=True,exist_ok=False)
n=0
for name in ('d4','d6','block','provenance','baseline','code'):
    for key,x in json.loads((root/(name+'.json')).read_text())['files'].items():
        b=x['text'].encode('utf-8');assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256'],key
        path=Path(key);assert not path.is_absolute() and '..' not in path.parts
        if a.out:
            dest=a.out/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
        n+=1
print('Verified',n,'files; restored to',a.out if a.out else '(verification only)')
