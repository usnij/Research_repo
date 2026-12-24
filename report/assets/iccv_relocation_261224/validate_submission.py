from pathlib import Path
import json,csv,io,hashlib,math,re,argparse
p=argparse.ArgumentParser();p.add_argument('--existing-repo',type=Path);a=p.parse_args()
A=Path(__file__).resolve().parent;report=A.parents[1]/'[DIGLAB][261224][모진수]Relocation_공통이동보정_실험결과.md'
bundles={f:json.loads((A/f).read_text()) for f in ['data.json','provenance.json','code.json']}
count=0
for b in bundles.values():
 for path,v in b['files'].items():
  raw=v['text'].encode();assert len(raw)==v['bytes'];assert hashlib.sha256(raw).hexdigest()==v['sha256'],path;count+=1
raw=bundles['data.json']['files']
def js(path):return json.loads(raw[path]['text'])
def rows(path):return list(csv.DictReader(io.StringIO(raw[path]['text'])))
checks={};recalculated={}
for phase,n in [('stage1_probe',8),('causal_freeze10',4)]:
 for scene in ['room','bicycle']:
  prefix=f'{phase}/{scene}/';meta=js(prefix+'complete.json');cs=meta['checks'];assert len(cs)==n
  assert len({c['pairs'] for c in cs[1:]})==1;assert len({c['rays'] for c in cs})==1
  assert max(c['initial'] for c in cs)-min(c['initial'] for c in cs)<=1e-4
  assert max(c['event_end'] for c in cs[1:])-min(c['event_end'] for c in cs[1:])<=1e-4
  scores={r['arm']:r for r in rows(prefix+'scores.csv')};off={int(x['k']):float(x['psnr']) for x in rows(prefix+'off.csv') if x['stage']=='end'}
  Ns=set();diff=0.;recalculated[phase+'/'+scene]={}
  for c in cs:
   arm=c['arm'];rr=rows(prefix+arm+'.csv');assert len(rr)==18
   assert [x['stage'] for x in rr[:3]]==['initial','pre','post']
   for x in rr:Ns.add(int(x['n']));assert math.isfinite(float(x['psnr']));assert math.isfinite(float(x['ssim']))
   end=[x for x in rr if x['stage']=='end'];ks=[int(x['k']) for x in end];assert ks==[0,1,2,5,10,15,20,30,40,50,60,70,80,90,100]
   gap=[off[k]-float(x['psnr']) for k,x in zip(ks,end)];pos=[max(0.,g) for g in gap]
   auc=lambda y:sum((b-a)*(u+v)/200 for a,b,u,v in zip(ks,ks[1:],y,y[1:]))
   peak=gap.index(max(gap));hit=next((ks[i] for i in range(peak+1,len(ks)-1) if gap[i]<=.02 and gap[i+1]<=.02),None)
   recovery='NA' if max(gap)<=.02 else 'censored' if hit is None else str(hit)
   calc={'D100':auc(pos),'signed100':auc(gap),'worst':max(gap),'gap100':gap[-1]}
   for key,value in calc.items():diff=max(diff,abs(value-float(scores[arm][key])))
   assert scores[arm]['recovery']==recovery;recalculated[phase+'/'+scene][arm]=calc
  assert len(Ns)==1 and diff<1e-12
  checks[phase+'/'+scene]={'branches':n,'curve_rows':n*18,'N':next(iter(Ns)),'max_score_recalculation_error':diff}
for scene in ['room','bicycle']:
 for arm in ['off','native']:
  assert raw[f'stage1_probe/{scene}/{arm}.csv']['sha256']==raw[f'causal_freeze10/{scene}/{arm}.csv']['sha256']
 for arm in ['freeze_position','freeze_attributes']:
  audit=js(f'causal_freeze10/{scene}/{arm}_freeze_audit.json');assert len(audit['rows'])==10
  assert all(v==0 for row in audit['rows'] for k,v in row.items() if k.endswith('_remaining_max'))
for path,v in raw.items():
 if path.endswith('_motion.csv'):assert len(rows(path))==20
# Reproduce gate violations without using recorded decision booleans.
fails=[]
for scene in ['room','bicycle']:
 d=recalculated['stage1_probe/'+scene]
 if d['native']['D100']<.05:fails.append(scene+' native D100 < .05')
 if d['q']['D100']<.02:fails.append(scene+' q D100 < .02')
 if d['q']['D100']-d['p']['D100']<max(.01,.2*d['q']['D100']):fails.append(scene+' P effect too small vs Q')
 if d['p']['gap100']-d['q']['gap100']>.02:fails.append(scene+' P trailing Q at 100')
 if d['p']['D100']>=min(d['native']['D100'],d['inherit']['D100']):fails.append(scene+' P not better than native/inherit')
for arm in ['hold','shuffle']:
 mean=sum(recalculated['stage1_probe/'+s][arm]['D100']-recalculated['stage1_probe/'+s]['p']['D100'] for s in ['room','bicycle'])/2
 if mean<.005:fails.append('mean advantage < .005 vs '+arm)
assert fails==json.loads((A/'summary.json').read_text())['stage1']['reasons']
# Validation file is the sole self-reference not yet written.
links=[]
for doc in [report,A/'README.md']:
 for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
  if target.startswith(('https://','http://','#')):continue
  f=(doc.parent/target).resolve()
  if f==A/'validation.json':continue
  if not f.exists() and a.existing_repo:
   relative=f.relative_to(A.parents[2]);f=a.existing_repo/relative
  assert f.exists(),(doc,target)
  links.append(target)
output={'pass':True,'original_files_verified':count,'conditions':checks,'reproduced_decision':'STOP','reproduced_reasons':fails,'replay_controls':'4 curves byte-identical','motion_files':6,'motion_rows_each':20,'freeze_audits':4,'local_links_checked':len(links),'input_models_uploaded':False}
(A/'validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(output,ensure_ascii=False,indent=2))
