"""Restore hash-verified text records to a NEW directory. Does not execute code."""
import argparse, hashlib, json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('bundle',type=Path,help='raw_records.json or runtime_sources.json')
p.add_argument('destination',type=Path,help='Must not already exist')
a=p.parse_args()
data=json.loads(a.bundle.read_text(encoding='utf-8'))
verified=[]
for name,entry in data['files'].items():
 rel=Path(name)
 if rel.is_absolute() or '..' in rel.parts: raise ValueError(name)
 b=entry['text'].encode('utf-8')
 if hashlib.sha256(b).hexdigest()!=entry['sha256']: raise ValueError('Hash mismatch: '+name)
 verified.append((rel,b))
a.destination.mkdir(parents=True,exist_ok=False)
for name,b in verified:
 target=a.destination/name
 target.parent.mkdir(parents=True,exist_ok=True)
 target.write_bytes(b)
print(f'Restored {len(verified)} verified files to {a.destination}')
