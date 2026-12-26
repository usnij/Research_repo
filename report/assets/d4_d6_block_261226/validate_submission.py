"""CPU-only verification of published original text and reported numeric results."""
from pathlib import Path
import csv,io,json,hashlib,statistics as st,math,re
A=Path(__file__).resolve().parent
bundles=['d4','d6','block','provenance','baseline','code']
files={};count=0
for name in bundles:
    data=json.loads((A/(name+'.json')).read_text())
    for p,x in data['files'].items():
        b=x['text'].encode('utf-8');assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256'],p
        assert p not in files,p;files[p]=x['text'];count+=1
def js(p):return json.loads(files[p])
def rows(p):return list(csv.DictReader(io.StringIO(files[p])))
def near(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
checks={};d4=[]
for scene in ('room','bicycle'):
    for step in (3100,1100):
        base=f'results/reuse_{scene}{step}/';m=js(base+'complete.json');assert m['steps']==1000
        meta={c['arm']:c for c in m['checks']};assert set(meta)==set('HGLS')
        for k in ('entry','plan','N','M','rays','step'):assert len({c[k] for c in meta.values()})==1
        assert len({meta[a]['children'] for a in 'GLS'})==1
        values={}
        for arm in 'HGLS':
            rr={int(r['k']):r for r in rows(base+arm+'.csv')};values[arm]=st.mean(float(rr[k]['psnr']) for k in (900,925,950,975,1000))
            assert all(int(r['n'])==meta[arm]['N']+(meta[arm]['M'] if arm=='G' else 0) for k,r in rr.items() if k>=0)
        recorded=next(r for r in rows('d4_all_states.csv') if r['scene']==scene and int(r['step'])==step)
        for arm in 'HGLS':near(values[arm],recorded[arm])
        passed=values['G']-values['H']>=.02 and values['S']-values['L']>=.01 and values['S']-values['G']>=-.02 and values['S']>=values['H'] and meta['H']['overlap']<meta['H']['M']
        near(passed,recorded['D4_signal']);d4.append(dict(scene=scene,step=step,PSNR=values,pass_=passed))
checks['D4']={'paths':16,'passed_states':sum(x['pass_'] for x in d4),'states':d4}
cal=js('calibration.json');d6={}
for scene in ('counter','garden','truck','playroom'):
    errors={m:[] for m in ('D6x4','D6x4_cal','D3','D4_cal','mix_cal')};ratios=[]
    for level in ('normal','limited'):
        m=js(f'results/d6_test/{scene}/{level}/summary.json');N=m['N'];k=m['K'];K=k['D0'];assert m['seed']==778 and m['calibration']==cal
        for method in ('D4','D6x4'):
            a,b=cal[method];near(k[method+'_cal'],round(N*min(1,max(0,a*k[method]/N+b))))
        near(k['mix_cal'],round((k['D4_cal']+k['D6x4_cal'])/2))
        for method in errors:
            e=st.mean(100*abs(t['K']-K)/K for t in m['trials'] if t['method']=='D3') if method=='D3' else 100*abs(k[method]-K)/K
            errors[method].append(e)
        ratios.append(m['seconds']['D6x4']/m['seconds']['D0'])
    d6[scene]={k:st.mean(v) for k,v in errors.items()};d6[scene]['time_ratio']=st.mean(ratios)
j=js('d6_judgment.json')
near(st.mean(x['D6x4'] for x in d6.values()),j['D6x4_mean_error_pct'])
near(st.mean(x['time_ratio'] for x in d6.values()),j['D6x4_mean_time_ratio'])
checks['D6']={'test_states':8,'dev_states':4,'raw_error_pct':st.mean(x['D6x4'] for x in d6.values()),'calibrated_error_pct':st.mean(x['D6x4_cal'] for x in d6.values()),'calibrated_wins_over_D3':sum(x['D6x4_cal']<x['D3'] for x in d6.values()),'scenes':d6}
checks['block']={}
for name,n in [('block_bicycle_audit',4),('block_bicycle_m4_audit',12),('block_room_m2_audit',12)]:
    rr=rows('results/'+name+'/scores.csv');assert len(rr)==2*n
    summary=js('results/'+name+'/complete.json')
    for B in (32,64):
        rs=[r for r in rr if int(r['B'])==B];c=next(x for x in summary['summary'] if x['B']==B)
        for r in rs:near(100*abs(float(r['estimated_K'])-int(r['K0']))/int(r['K0']),r['abs_pct'])
        near(st.mean(float(r['abs_pct']) for r in rs),c['mean_abs_pct'])
    checks['block'][name]={'repeats':n,'correctness_pass':summary['correctness_pass'],'max_gap':max(float(r['max_selected_score_gap']) for r in rr),'mean_error_pct_by_B':{str(c['B']):c['mean_abs_pct'] for c in summary['summary']}}
for scene in ('room','bicycle'):
    rr=rows(f'results/block_controls_{scene}/controls.csv');summary=js(f'results/block_controls_{scene}/complete.json')
    for c in summary['summary']:
        rs=[r for r in rr if r['method']==c['method']];assert len(rs)==12
        near(st.mean(float(r['abs_pct']) for r in rs),c['mean_abs_pct']);near(st.mean(float(r['seconds']) for r in rs),c['mean_seconds'])
checks['periodic_scope']='Fixed model only; zero count error does not establish robustness during learning.'
projection=0
for path in files:
    if path.startswith('results/projection_') and path.endswith('/projection_repeats.csv'):
        perview=rows(path.replace('projection_repeats.csv','projection_union.csv'))
        for r in rows(path):
            rr=[x for x in perview if x['repeat']==r['repeat'] and x['method']==r['method']];assert len(rr)==8
            near(sum(int(x['dispatch']) for x in rr)/sum(int(x['pixels']) for x in rr),r['C2']);projection+=1
checks['projection_repeats_recomputed']=projection
report=A.parents[1]/'[DIGLAB][261226][모진수]D4_D6_Block_군집_실험결과.md'
links=0
for doc in (report,A/'README.md'):
    for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
        if target.startswith(('https://','http://','#')):continue
        p=(doc.parent/target).resolve()
        if p==A/'validation.json':continue
        assert p.exists(),(doc,target);links+=1
result=dict(pass_=True,source_files_byte_verified=count,checks=checks,local_links_verified=links,large_arrays_published=False)
(A/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
