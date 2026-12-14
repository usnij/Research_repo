"""Losslessly verify/reconstruct grouped experimental records. Python stdlib only."""
from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args()
repo=Path(__file__).resolve().parents[3]
manifest=json.loads((repo/'report/assets/stoch_adc_261214/source_manifest.json').read_text())['files']
cache={}
def restore(key,item):
    source=(repo/item['path']).resolve()
    assert source.is_relative_to(repo)
    if item['storage']=='binary_slice':
        with source.open('rb') as f:
            f.seek(item['offset']);return f.read(item['bytes'])
    if item['path'] not in cache:cache[item['path']]=json.loads(source.read_text())['records']
    r=cache[item['path']][item['record_key']]
    if 'text' in r:return r['text'].encode('utf-8')
    if 'original_text' in r:
        assert json.loads(r['original_text'])==r['data']
        return r['original_text'].encode('utf-8')
    f=r['serialization']
    return (json.dumps(r['data'],indent=f['indent'],ensure_ascii=f['ensure_ascii'],sort_keys=f['sort_keys'])+('\n' if f['trailing_newline'] else '')).encode('utf-8')
if a.output:assert not a.output.exists(),'Choose a new output directory'
total=0
for key,item in manifest.items():
    assert not Path(key).is_absolute() and '..' not in Path(key).parts
    b=restore(key,item)
    assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256'],key
    total+=len(b)
if a.output:
    a.output.mkdir(parents=True)
    for key,item in manifest.items():
        target=a.output/key;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(restore(key,item))
print(json.dumps({'verified_original_files':len(manifest),'verified_original_bytes':total,'output':str(a.output) if a.output else None}))
