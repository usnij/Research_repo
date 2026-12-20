"""Build the professor-facing Gaussian Count report from retained measurements.

No GPU work, cloud changes, or simulated replacement measurements are performed.
Run with the original workspace available; output is a portable report/ tree.
"""
from pathlib import Path
import csv, json, hashlib, statistics as st, sys, shutil, collections, re, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'package/report')
opts=parser.parse_args()
ROOT = opts.workspace.resolve()
R = ROOT/'1219/count13_remote_261221'
OLD = ROOT/'1219/gaussian_count_runs'
PLAN = ROOT/'1219/count17_full_plan_261220'
KIT = ROOT/'1219/gaussian_count_review/kit/report/code/variance_audit'
CPU = ROOT/'1219/gaussian_count_review/cpu_check'
OUT = opts.out.resolve()
A = OUT/'assets/gaussian_count_261221'
I = OUT/'report_image_모진수/261221_gaussian_count'
A.mkdir(parents=True, exist_ok=True); I.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R))
from aggregate_generalization import resolve

def j(p): return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def avg(xs): return float(np.mean(list(xs)))
def mdtable(headers, data):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
                     ['|'+'|'.join(map(str,r))+'|' for r in data])
def writecsv(name, data):
    data=list(data)
    keys=list(dict.fromkeys(k for x in data for k in x))
    with (A/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
def dump(name, obj): (A/name).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
bundles={k:{} for k in ['counts','diagnostics','training','provenance']}
source_index={}
def keep(p, bundle):
    p=Path(p).resolve(); key=str(p.relative_to(ROOT))
    if key in bundles[bundle]: return
    raw=p.read_bytes(); meta={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    if p.suffix=='.csv':
        with p.open() as f:
            allrows=list(csv.reader(f))
        value={'columns':allrows[0] if allrows else [],'rows':allrows[1:]}
        meta['rows']=len(allrows)-1 if allrows else 0
    elif p.suffix=='.json': value=j(p)
    elif p.suffix=='.jsonl': value=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    else: value=p.read_text()
    bundles[bundle][key]={'source':meta,'value':value};source_index[key]=dict(meta,bundle=bundle+'.json')

summary=j(R/'report_data/summary.json'); assert not summary['issues']
assert summary['remote_baselines']==41 and summary['remote_screens']==256
assert len(summary['baselines'])==51
general=j(R/'report_data/generalization/status.json'); assert general['complete']
scenes=rows(R/'report_data/generalization/scenes.csv')
groups=rows(R/'report_data/generalization/summary.csv')
main=rows(R/'report_data/generalization/runs.csv')
spec=j(KIT/'scenes.json')['scenes']
order=['room','bicycle','bonsai','counter','kitchen','flowers','garden','stump','treehill',
       'train','truck','drjohnson','playroom','courtyard','facade','office','pipes']
scene_map={x['scene']:x for x in scenes}
labels={'development':'개발','within':'동일 자료','transfer':'자료 전이','external':'외부 검증'}
estimators=['raw','uniform','difference','stratified','sqrt']
names={'raw':'검사 없음','uniform':'균일 검사','difference':'균일 차이 보정','stratified':'비례 배분','sqrt':'제곱근 배분'}
jobs=[]; sensitivity=[]; parity=[]
for scene in order:
    for seed in [777,778,779]:
        for step in [3000,7000,15000]:
            for suffix in ['main','parity']:
                p=resolve(scene,seed,f't{step}_{suffix}'); m=j(p/'manifest.json')
                assert m['complete'] and m['args']['reps']==(8 if suffix=='main' else 1)
                for file in ['manifest.json','audits.csv','selection.csv']:
                    keep(p/file,'counts')
                jobs.append(dict(scene=scene,seed=seed,step=step,kind=suffix,source=str(p.relative_to(ROOT)),
                                 checkpoint_sha256=m['checkpoint_sha256'],N=m['initial_n'],views=m['views'],
                                 ds=m['ds'],method=m['method'],args=m['args']))
                if suffix=='parity':
                    rr=rows(p/'selection.csv'); native=[x for x in rr if x['denom']=='native' and x['policy']=='threshold']
                    assert native and all(int(x['fp'])==int(x['fn'])==0 for x in native)
                    parity.append(dict(scene=scene,seed=seed,step=step,fp=0,fn=0))
for scene in ['room','bicycle','counter','train','drjohnson','courtyard']:
    for name in ['sensitivity_ray_rates','sensitivity_views4','sensitivity_viewseed261217','sensitivity_tau_half','sensitivity_tau_double']:
        p=resolve(scene,777,name); m=j(p/'manifest.json'); assert m['complete']
        for file in ['manifest.json','audits.csv','selection.csv']: keep(p/file,'counts')
        rr=rows(p/'audits.csv')
        for rate in sorted({float(x['p']) for x in rr}):
            vals={e:avg(float(x['mape']) for x in rr if x['estimator']==e and float(x['p'])==rate and float(x['q'])==.05 and x['mape']) for e in ['sqrt','stratified']}
            sensitivity.append(dict(scene=scene,condition=name,p=rate,views=m['args']['views'],tau=m['args']['tau'],
                                    proportional=vals['stratified'],sqrt=vals['sqrt'],delta_pct=vals['sqrt']-vals['stratified']))
assert len(jobs)==306 and len(sensitivity)==42 and len(parity)==153
writecsv('sensitivity.csv',sensitivity)
for name in ['scenes.csv','summary.csv','runs.csv']:
    shutil.copy2(R/'report_data/generalization'/name,A/name)
    keep(R/'report_data/generalization'/name,'counts')
keep(CPU/'replay/replay.csv','counts');shutil.copy2(CPU/'replay/replay.csv',A/'replay.csv')
keep(CPU/'math/enumeration.csv','diagnostics')
for p in (CPU/'cov').iterdir():
    if p.is_file() and p.suffix in ['.csv','.json']: keep(p,'diagnostics')
for scene in ['room','bicycle']:
    for mode in ['screen','cost','shadow','cov']:
        p=OLD/scene/mode
        for f in p.iterdir():
            if f.suffix in ['.csv','.json'] and f.is_file(): keep(f,'counts' if mode=='screen' else 'diagnostics')
for name in ['cov_validation.json','shadow_validation.json','room_fallback_causes.json','bicycle_fallback_causes.json']:
    keep(OLD/name,'diagnostics')
cov=j(OLD/'cov_validation.json'); shadow=j(OLD/'shadow_validation.json')
costall=[]; temporal=[]; selection=[]
for scene in ['room','bicycle']:
    costall += [dict(scene=scene,**x) for x in rows(OLD/scene/'cost/cost.csv')]
    temporal += [dict(scene=scene,**x) for x in rows(OLD/scene/'shadow/events.csv')]
    selection += [dict(scene=scene,experiment='screen',**x) for x in rows(OLD/scene/'screen/selection.csv')]
    selection += [dict(scene=scene,experiment='cov',**x) for x in rows(OLD/scene/'cov/selection.csv')]
writecsv('cost.csv',costall); writecsv('temporal.csv',temporal);writecsv('selection.csv',selection)
costsummary=[]
for scene in ['room','bicycle']:
    rr=[x for x in costall if x['scene']==scene]
    assert len(rr)==108 and all(int(x['label_mismatch'])==0 and float(x['max_score_gap'])<=1e-6 for x in rr)
    for arm in sorted({x['arm'] for x in rr}):
        part=[x for x in rr if x['arm']==arm];assert len(part)==12
        costsummary.append(dict(scene=scene,arm=arm,median=st.median(float(x['total_s']) for x in part),
            p95=float(np.quantile([float(x['total_s']) for x in part],.95)),
            base=avg(float(x['base_coverage'])*100 for x in part),extra=avg(float(x['extra_coverage'])*100 for x in part),
            peak=max(float(x['peak_mib']) for x in part),fallback=sum(int(x['fallback_views']) for x in part),
            f1=avg(float(x['f1']) for x in part)))
writecsv('cost_summary.csv',costsummary)

growth_files=[OLD/'room_growth_control_validation.json',OLD/'room_growth_sensitivity_validation.json',
              OLD/'room_capacity_validation.json',OLD/'room_lower_cap_validation.json',
              PLAN/'bicycle_growth/controls_sensitivity_validation.json',PLAN/'bicycle_growth/capacity_validation.json']
for p in growth_files:keep(p,'training')
training=[]
for x in j(growth_files[0]):
    v=x['last'];training.append(dict(scene='room',kind='control',arm=x['arm'],gamma=.02,parents=x['parents'],N=int(v['n']),
            psnr=float(v['psnr_db']),ssim=float(v['ssim']),seconds=float(v['elapsed_s']),source=x['output']))
for x in j(growth_files[1])['results']:
    v=x['last'];training.append(dict(scene='room',kind='sensitivity',arm=x['arm'],gamma=x['gamma'],parents=x['parents'],N=int(v['n']),
            psnr=float(v['psnr_db']),ssim=float(v['ssim']),seconds=float(v['elapsed_s']),source=str(OLD/'room_growth_sensitivity_plan/runs'/x['name'])))
for x in j(growth_files[4])['runs']:
    p=PLAN/'bicycle_growth/runs'/x['name'];v=rows(p/'curve.csv')[-1]
    training.append(dict(scene='bicycle',kind='control' if x['name'].startswith('control') else 'sensitivity',
        arm=x['arm'],gamma=x['gamma'],parents=x['parents'],N=x['N'],psnr=x['psnr'],ssim=float(v['ssim']),seconds=x['seconds'],source=str(p)))
capacity=[]
for x in j(growth_files[2])['rows']:
    capacity.append(dict(scene='room',arm=x['arm'],cap=x['cap'],N=x['N'],psnr=x['psnr_db'],ssim=x['ssim'],
        updates=x['updates'],seconds=x['elapsed_s'],passed=x['passed'],cap_reached=x['cap_reached'],source=x['source']))
for x in j(growth_files[3])['runs']:
    v=x['last_within_budget'];capacity.append(dict(scene='room',arm=x['arm'],cap=x['cap'],N=int(v['n']),psnr=float(v['psnr_db']),
        ssim=float(v['ssim']),updates=int(v['updates']),seconds=float(v['elapsed_s']),passed=x['target_met'],cap_reached=int(v['n'])==x['cap'],source=x['output']))
for x in j(growth_files[5])['rows']:
    capacity.append(dict(scene='bicycle',arm=x['arm'],cap=x['cap'],N=x['N'],psnr=x['psnr'],ssim=x['ssim'],
        updates=x['updates'],seconds=x['elapsed_s'],passed=x['meets_target'],cap_reached=x['cap_reached'],source=x['output']))
assert len(training)==36 and len(capacity)==30
for x in training+capacity:
    p=Path(x['source'])
    for name in ['manifest.json','curve.csv','events.csv']:
        if (p/name).exists():keep(p/name,'training')
    assert (p/'curve.csv').exists(),p
writecsv('training.csv',training);writecsv('capacity.csv',capacity)
for p in [OLD/'room_capacity_control_plan/preregistered_target.json',OLD/'room_lower_cap_plan/preregistered_plan.json',
          PLAN/'bicycle_growth/preregistered_target.json']:
    if p.exists():keep(p,'training')
for base in [OLD/'room_growth_control_plan',OLD/'room_growth_sensitivity_plan',OLD/'room_capacity_control_plan',OLD/'room_lower_cap_plan',PLAN/'bicycle_growth']:
    for p in base.glob('*.json'):
        if p.stat().st_size<2**20:keep(p,'provenance')
for p in KIT.iterdir():
    if p.suffix in ['.py','.sh','.json','.md']:keep(p,'provenance')
for p in [R/'assignment.json',R/'aggregate_generalization.py',R/'build_auto_report.py',R/'pdf_requirement_audit.json',
          R/'report_data/generalization/status.json',PLAN/'plan.json']:
    if p.exists():keep(p,'provenance')
for p in R.glob('input_*.json'):keep(p,'provenance')
for p in R.glob('records/instance_*/receipts/*.json'):keep(p,'provenance')
for p in PLAN.glob('receipts/*.json'):keep(p,'provenance')
for p in PLAN.glob('bicycle_growth/commands/*'):
    if p.is_file():keep(p,'provenance')
for base in [OLD/'room_growth_control_plan',OLD/'room_growth_sensitivity_plan',OLD/'room_capacity_control_plan',OLD/'room_lower_cap_plan']:
    for p in base.rglob('*command*.json'):
        if p.is_file():keep(p,'provenance')
for p in R.glob('records/instance_*/data/*/input_manifest.json'):keep(p,'provenance')
for p in R.glob('records/instance_*/history/ds1_before_resolution_change/receipts/*'):
    if p.is_file() and p.suffix in ['.json','.log','.txt']:keep(p,'provenance')
baseline_paths=list((R/'records').glob('instance_*/bases/*/protocol.json'))
reused=j(R/'bundle/reused_seed777.json')
for scene in reused:
    baseline_paths.append(next((ROOT/'1219/gaussian_count_bases').glob(f'*/{scene}/seed_777/protocol.json')))
assert len(baseline_paths)==51
baseline_protocols=[]
for p in baseline_paths:
    protocol=j(p)
    assert protocol['budget_method']=='fine_tracks_v1',p
    for name in ['protocol.json','budget.json','resolved_config.json','runtime_manifest.json','initial.json','complete.json',
                 'evaluation_3000.json','evaluation_7000.json','evaluation_15000.json','evaluation_30000.json']:
        if (p.parent/name).exists():keep(p.parent/name,'provenance')
    seq=p.parent/'training_manifest.json'
    if seq.exists():
        d=j(seq)
        baseline_protocols.append({'source':str(seq.relative_to(ROOT)),'sha256':sha(seq),'signature':d['signature'],
                                   'sequence':d.get('sequence'),'rows_retained_locally':len(d['rows'])})
bundles['provenance']['training_sequence_metadata']={'value':baseline_protocols}
bundles['provenance']['summary_snapshot']={'value':{'baselines':summary['baselines'],'generalization':general,'jobs':jobs,'parity':parity}}
writecsv('baselines.csv',summary['baselines'])
for name,value in bundles.items():dump(name+'.json',{'schema':'source-keyed; CSV columns plus rows; original SHA256 retained','files':value})
shutil.copy2(KIT/'DIGLAB_Gaussian_Count_Guide.pdf',A/'DIGLAB_Gaussian_Count_Guide.pdf')
if Path(__file__).resolve()!=A/'build_report.py':shutil.copy2(__file__,A/'build_report.py')

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
fig,ax=plt.subplots(figsize=(9,6))
y=np.arange(17); vv=[scene_map[s] for s in order]
ax.barh(y-.17,[float(v['proportional_mean_pct']) for v in vv],.33,label='Proportional',color='#6684ad')
ax.barh(y+.17,[float(v['sqrt_mean_pct']) for v in vv],.33,label='Square root',color='#36a58a')
ax.set_yticks(y,order);ax.invert_yaxis();ax.set_xlabel('Mean absolute relative count error (%)');ax.legend()
for line in [1.5,8.5,12.5]:ax.axhline(line,color='#aaaaaa',lw=.6)
fig.tight_layout();fig.savefig(I/'generalization.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,scene in zip(axs,['room','bicycle']):
    v=[x for x in costsummary if x['scene']==scene and x['arm'] in ['full','sqrt','proxy','sparse_proxy']]
    ax.bar([x['arm'] for x in v],[x['median'] for x in v],color=['#6684ad','#d48a50','#36a58a','#9a75aa'])
    ax.set_title(scene.title());ax.set_ylabel('Median decision time (s)')
fig.tight_layout();fig.savefig(I/'cost.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,scene in zip(axs,['room','bicycle']):
    for method,label in [('mean','Vector mean norm'),('corrected','Corrected'),('resplit','4 resplits')]:
        vv=[x for x in cov[scene]['scores'] if x['denom']=='native' and x['policy']=='same_K' and x['method']==method]
        ax.plot([x['kind'] for x in vv],[x['f1'] for x in vv],marker='o',label=label)
    ax.set_title(scene.title());ax.set_ylabel('F1 at the same estimated K');ax.set_ylim(.5,.75)
axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(I/'cov_selection.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
targets={'room':j(growth_files[2])['frozen']['target_psnr_db'],'bicycle':j(growth_files[5])['target_psnr_db']}
for ax,scene in zip(axs,['room','bicycle']):
    for arm,marker in [('native','o'),('periodic','s'),('periodic_proxy','^')]:
        v=[x for x in capacity if x['scene']==scene and x['arm']==arm]
        ax.scatter([x['N']/1000 for x in v],[x['psnr'] for x in v],label=arm,marker=marker)
    ax.axhline(targets[scene],color='black',ls='--',lw=1,label='Frozen target')
    ax.set_title(scene.title());ax.set_xlabel('Actual Gaussian count (thousands)');ax.set_ylabel('PSNR within time budget (dB)')
axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(I/'capacity.png');plt.close(fig)

asset='assets/gaussian_count_261221/'
img='report_image_모진수/261221_gaussian_count/'
L=[]
def add(s=''): L.append(s)
def link(label,file): return f'[{label}]({asset}{file})'
add('# [DIGLAB] 희소 광선 학습에서 가우시안 증식 후보 수 추정 및 제어 실험')
add('\n작성: 모진수 · 결과 정리: 2026-12-21 · 기준: '+link('Gaussian Count Guide, 2026-12-19판','DIGLAB_Gaussian_Count_Guide.pdf'))
add('''
## 요약

1. **후보 수 추정의 일반화는 확인했다.** 광선 6.25%로 예측하고 Gaussian 5%를 검사했을 때, 제곱근 배분은 비례 배분보다 개발 2씬과 새 15씬 모두에서 평균 개수 오차가 작았다. 세 검증군 평균 차이와 외부 4씬 중 3씬 이상 개선이라는 사전 기준을 충족했다.
2. **개수가 맞는 것과 빠르게 학습하는 것은 달랐다.** 실사 부분 검사는 대부분 전 화면 재계산으로 대체되어 전수 계산보다 약 2배 느렸다. 변화하는 모델의 검사 정책도 두 개발 씬에서 채택 기준을 통과하지 못했다. 따라서 부분 검사 정책을 적용한 학습의 품질·속도 개선은 주장하지 않는다.
3. **후속 방향은 주기적 전수 보정과 실제 추가량 제어다.** 분산·공분산 교정은 제곱크기 추정을 개선했지만 같은 개수의 후보 선택은 개선하지 못했다. 별도 주기적 전수 대조군은 두 씬의 동일 시간 실험에서 더 적은 Gaussian으로 목표 품질에 도달했으나, 단일 seed·시험 범위 안의 관측 결과다.

## 1. PDF 요구사항과 실제 수행 범위

‘측정 완료’와 ‘방법 채택 기준 통과’를 구분한다. 이 보고서는 12월 19일 Gaussian Count PDF의 실험 1~6을 대상으로 하며 이전 Variance Joint PDF의 A~E 결과와 합산하지 않는다.
''')
add(mdtable(['PDF 항목','수행·제출 자료','결과·판정'],[
['1·2·8쪽: 기록 복원·추정량','replay 10,000회/마스크; Room·Bicycle 실사 screen 각 8×1,000회; 검사율 1·2·5·10%','측정 완료. 개수와 위치를 분리'],
['3쪽: 일반화','17씬×3seed×3단계=153상태, 전수 일치 검사 153개; 대표 6씬의 민감도 30실행','153/153 완료. 사전 일반화 기준 충족'],
['4쪽: 실측 비용','씬별 준비 2회 + 9조건×12회; 시간·광선·메모리·불일치','정확성 충족. 선택 검사 속도 이점 미확인'],
['5쪽: 안정성','씬별 1,600 update·16판단·50정책=800행','검사 정책 0/32개 채택. 조건부 제안 학습 보류'],
['6쪽: 분산·공분산','씬별 3설계×64회×8뷰; 앞/뒤 반복 분리; 합집합 재분할 4회','측정 완료. 순위 개선 없어 개수 제어와 결합하지 않음'],
['7쪽: 실제 학습','두 씬 각각 대조군 6 + γ/부모 민감도 12; 동일시간 상한 Room 13·Bicycle 17실행','대조군 범위 완료. 부분 검사 제안은 앞 단계 기준 미달로 미실행'],
['8쪽: 제출·재현','본문 표·그림, replay/cost/scenes/summary/temporal/selection/training/capacity 및 출처 묶음','파일 링크와 원본 SHA256 제공. 모델 보존은 별도 검증 기록'],
]))
add('''
### 공통 정의와 시작 상태

- **N**은 모델의 Gaussian 총수, **K**는 같은 고정 진단 시점에서 전수 계산으로 얻은 증식 후보 수다. K는 실제로 추가할 개수나 기하학적 정답 위치가 아니다.
- 각 뷰의 위치 gradient에 카메라 거리/2를 곱한 크기를 누적하고, gradient가 0이 아닌 뷰 수로 나눈다(분모 0이면 1). 점수 ≥ 0.0002이면 후보다. 미관측 Gaussian도 모집단 N에 남긴다.
- **p**는 광선 샘플링률, **q**는 Gaussian 검사율이다. p=6.25%, q=5%는 서로 다른 모집단이다. 희소 gradient는 포함확률 p로 보정한다. 고정 모델 진단 손실은 0.8 L1 + 0.2(1−SSIM)이다.
- 렌더러는 학생의 **Sparse 3DGRT**다. 기존 7k 모델 복원과 새 기준 학습을 분리했다. 기준 학습 자체는 기존 희소 학습기(4뷰/update·좌표 구조 손실·장면별 block 설정)이며, 전수 광선 기준은 **진단 단계에서** 계산한다. dense 학습 모델 51개를 만들었다는 뜻이 아니다.
- 최초 Room/Bicycle 모델의 지정 상한은 각각 1,013,619 / 3,021,939개다. 새 기준군은 실행 protocol에 기록된 `fine_tracks_v1` 절차로 장면별 상한을 산정하고 seed 777·778·779를 사용했다. Room/Bicycle의 기존 block 8/6과 새 실제 학습의 block 8을 혼동하지 않는다. 정확한 seed·cap·block·카메라 ID·모델 SHA는 출처 묶음의 manifest에 있다.
- 기존 7k 두 씬의 실사 screen도 **1,000회/광선 기록**이다. 10,000회는 저장된 판정 기록의 replay이며 둘을 같은 실행으로 보고하지 않는다.
''')
add('## 2. 실험 1 — 후보 수는 복원되는가, 위치도 맞는가\n')
add('검사 전 예상 후보/비후보 두 집단 안에서 비복원 균일 추출한다. 비례 배분은 검사 수를 집단 크기 Nₕ에, 제곱근 배분은 √Nₕ에 비례시킨다. 두 방식 모두 K̂=ΣNₕ·kₕ/mₕ로 확장한다. 제곱근 배분의 최적성을 가정하지 않는다.\n')
rep=rows(CPU/'replay/replay.csv')
add('### 2.1 저장 기록 재현과 새 실사 측정\n')
table=[]
for scene in ['room','bicycle']:
    rr=rows(OLD/scene/'screen/audits.csv'); mm=j(OLD/scene/'screen/manifest.json')
    for e in estimators:
        x=next(x for x in rep if x['scene'].lower()==scene and float(x['p'])==.0625 and float(x['q'])==.05 and x['estimator']==e)
        part=[x for x in rr if x['estimator']==e and float(x['q'])==.05]
        table.append([scene,names[e],f"{float(x['mape']):.3f}",f"{avg(float(v['mape']) for v in part):.3f}",f"{avg(float(v['p95']) for v in part):.3f}",f"{avg(float(v['exceed2_pct']) for v in part):.2f}"])
add(mdtable(['씬','검사 방식','replay 평균오차 %','실사 평균오차 %','조건부 P95 평균 %','오차 2% 초과 %'],table))
add('\n기존 Room: N=1,011,870, K=20,130. Bicycle: N=487,592, K=60,154. 실사 표는 8개 광선 기록 각각의 모의 검사 통계를 평균했다. **조건부 P95의 평균**은 모든 재검사 표본을 합친 pooled P95와 다르므로 PDF 첫 표와 그대로 같아야 하는 수치가 아니다. q 전체 값은 '+link('개수 원자료','counts.json')+' 및 '+link('replay.csv','replay.csv')+'에 있다.\n')
add('검사율에 따른 실사 평균오차 / 조건부 P95 평균(%):\n')
qt=[]
for q in [.01,.02,.05,.1]:
    row=[f'{100*q:g}%']
    for scene in ['room','bicycle']:
        for e in ['stratified','sqrt']:
            vv=[x for x in rows(OLD/scene/'screen/audits.csv') if float(x['q'])==q and x['estimator']==e]
            row.append(f"{avg(float(x['mape']) for x in vv):.2f} / {avg(float(x['p95']) for x in vv):.2f}")
    qt.append(row)
add(mdtable(['q','Room 비례','Room 제곱근','Bicycle 비례','Bicycle 제곱근'],qt)+'\n')
add('### 2.2 후보 수를 맞춰도 위치는 완전히 복원되지 않는다\n')
rr=[]
for scene in ['room','bicycle']:
    data=rows(OLD/scene/'screen/selection.csv')
    for policy in ['threshold','same_K','oracle_K']:
        v=[x for x in data if x['denom']=='native' and x['policy']==policy]
        # screen records single and mean separately; report the direct single estimate.
        v=[x for x in v if x['method']=='single']
        assert len(v)==8
        rr.append([scene,{'threshold':'희소 임계값','same_K':'검사로 추정한 K','oracle_K':'전수 참 K'}[policy],f"{avg(float(x['chosen']) for x in v):,.1f}",f"{avg(float(x['f1']) for x in v):.4f}"])
add(mdtable(['씬','같은 희소 순위에서 개수 결정','선택 수 평균','F1'],rr))
add('\nF1=2TP/(2TP+FP+FN). 참 K를 알려 줘도 희소 점수의 순위 오류는 남는다. 두 집합이 모두 비면 F1은 비우며, 이 경우를 1점으로 채우지 않는다. '+link('선택 결과 전체','selection.csv')+'\n')
add('## 3. 실험 2 — 17씬 일반화와 민감도\n')
add('기준 학습은 51/51개(원격 41, 기존 로컬 seed777 재사용 10), 주 비교는 17씬×3seed×3k·7k·15k의 153상태다. 각 상태는 같은 모델·8뷰·광선 반복 8회·검사 반복 1,000회, q=1·2·5·10%다. 아래 주 표는 q=5%에서 반복 → 상태 → 씬 순으로 평균했다. 153개 p=100% parity 조건 모두 native 임계값 판정의 오탐·누락이 0이다.\n')
table=[]
for scene in order:
    x=scene_map[scene];v=[z for z in main if z['scene']==scene and z['estimator']=='sqrt']
    b=[z for z in summary['baselines'] if z['scene']==scene]
    table.append([labels[x['group']],scene,b[0]['downsample'],f"{min(100*int(z['K'])/int(z['N']) for z in v):.2f}–{max(100*int(z['K'])/int(z['N']) for z in v):.2f}",f"{float(x['proportional_mean_pct']):.3f}",f"{float(x['sqrt_mean_pct']):.3f}",f"{float(x['delta_pct']):+.3f}",f"{max(float(z['mean_pct']) for z in v):.3f}"])
add(mdtable(['군','씬','ds','K/N 범위 %','비례 오차 %','제곱근 오차 %','차이 %p','최악 상태 오차 %'],table))
add('\n![17씬의 후보 수 평균 절대 상대오차]('+img+'generalization.png)\n')
add('표의 차이는 제곱근−비례이며 음수일수록 제곱근이 좋다. 최악 상태는 해당 씬 9개 seed×학습 단계 중 평균오차가 가장 큰 상태다. 외부 Office/Pipes는 절대 오차가 상대적으로 높으므로 개선 여부와 정확도 수준을 구분한다.\n')
add(mdtable(['군','개선 씬','평균 차이 %p','95% 구간 %p','최악 씬 평균오차 %'],[
    [labels[x['group']],f"{x['wins']}/{x['expected_scenes']}",f"{float(x['mean_delta_pct']):+.3f}",
     f"[{float(x['ci_low']):+.3f}, {float(x['ci_high']):+.3f}]" if x['ci_low'] else '씬 수<5: 산출 안 함',f"{float(x['worst_sqrt_pct']):.3f}"] for x in groups]))
add('\n동일자료 7씬만 씬 단위 bootstrap 5,000회로 구간을 계산했다. 세 검증군 평균 차이가 모두 음수이고 외부 4/4씬이 개선되어 **사전 일반화 기준은 충족**한다. 이 판정은 후보 수 오차에 한정한다.\n')
add('### 3.1 민감도와 실패 기록\n')
add(mdtable(['대표 씬','비교 조건 수','제곱근 개선 조건','가장 큰 차이 %p'],[[scene,len(v:= [x for x in sensitivity if x['scene']==scene]),sum(x['delta_pct']<0 for x in v),f"{max(x['delta_pct'] for x in v):+.3f}"] for scene in ['room','bicycle','counter','train','drjohnson','courtyard']]))
add('\n각 씬에서 p=12.5·25·50%, 뷰 4개, 다른 뷰 추출 seed 261217, 임계값 0.0001/0.0004를 비교했다(5실행, 7조건). 8뷰·p=6.25%·τ=0.0002는 주 비교에 있다. 민감도는 대표 씬 seed777의 7k에서만 수행했으며 17씬 전 조합으로 확대하지 않았다. '+link('민감도 수치','sensitivity.csv')+'\n')
add('ETH3D는 왜곡 보정 영상과 COLMAP 카메라를 사용했다. 원해상도 ds=1의 LPIPS 평가에서 GPU 메모리 부족이 발생해 사용자 승인 후 ds=2로 재실행했다. 실제 영상 크기에 맞춘 카메라 변환·입력 지문과 원해상도 실패 이력을 남겼다. 외부 검증은 이 해상도 변경을 포함한 조건이며, 최초 동결 설정을 전혀 바꾸지 않은 평가라고 표현하지 않는다. 완료된 주 비교 153상태에는 K=0이나 누락 상태가 없다. K=0 처리 규칙은 상대오차를 비우고 절대 개수오차와 N 대비 오차를 남기는 것이다. 실내(Room/Bonsai/Counter/Kitchen/DrJohnson/Playroom/Office/Pipes)와 실외 나머지 씬의 개별 결과를 유지하고 해상도가 다른 품질 값을 하나로 평균하지 않는다.\n')
add(link('장면별','scenes.csv')+' · '+link('군별·신뢰구간','summary.csv')+' · '+link('학습 단계·seed별 오차/꼬리빈도','runs.csv')+'\n')
add('### 3.2 기준 학습의 품질\n')
add('30k 기준 학습의 3seed 평균±표준편차(PSNR). 제안한 개수 제어를 적용해 얻은 화질이 아니다. 시간은 GPU가 다른 로컬 4070 SUPER와 원격 4090을 합산 비교하지 않으며 '+link('51개 실행별 품질·기기·시간','baselines.csv')+'에 분리했다.\n')
bt=[]
for scene in order:
    vv=[x for x in summary['baselines'] if x['scene']==scene]
    bt.append([scene,vv[0]['downsample'],f"{avg(x['N'] for x in vv):,.0f}",f"{avg(x['PSNR'] for x in vv):.3f} ± {st.stdev(x['PSNR'] for x in vv):.3f}",f"{avg(x['SSIM'] for x in vv):.4f}",f"{avg(x['LPIPS'] for x in vv):.4f}"])
add(mdtable(['씬','ds','최종 N','PSNR dB','SSIM','LPIPS'],bt)+'\n')
add('Pipes 등 기준 품질 자체가 낮거나 seed 차이가 큰 씬도 제외하지 않았다. 그 모델의 전수 후보 수를 잘 복원했다는 결과가 해당 장면의 재구성 품질이 좋다는 의미는 아니다.\n')
add('## 4. 실험 3 — 정확한 부분 검사에 실제로 드는 비용\n')
add('기존 7k 두 모델, RTX 4070 SUPER에서 조건별 준비 2회 후 순서를 섞어 12회 측정했다. 시간을 확정한 뒤 독립 전수 채점을 수행했다. 모의 검사 시간을 실제 재계산 속도로 사용하지 않는다.\n')
add(mdtable(['씬','조건','시간 중앙값/P95 초','1차/추가 픽셀 %','최대 Torch MiB','전 화면 대체 /96뷰'],[
    [x['scene'],x['arm'],f"{x['median']:.3f}/{x['p95']:.3f}",f"{x['base']:.1f}/{x['extra']:.1f}",f"{x['peak']:.0f}",x['fallback']] for x in costsummary]))
add('\n![같은 기준의 실제 검사 시간]('+img+'cost.png)\n')
add('총 216개 측정에서 검사 판정 불일치 0개, 최대 점수 절대차 0으로 정확성 기준(≤10⁻⁶)을 충족했다. 그러나 제곱근 검사는 전수보다 Room 약 2.02배, Bicycle 약 2.03배 오래 걸렸다. `proxy`는 1차 예측만 L1이고 정밀 검사·채점에는 SSIM을 유지한다. `sparse_proxy`의 빠른 시간은 손실이 다른 1차 점수만의 비용이며 정확한 SSIM 후보 판정의 가속이 아니다.\n')
add('SSIM 미분은 주변 영상이 필요해 독립 6.25% 샘플의 정확한 문맥 계산이 전 화면에 가까워진다. 별도로 선택 Gaussian의 보수적 지지 구가 카메라 평면과 교차하여 부분 투영이 전 화면으로 대체됐다(Room 575/576, Bicycle 576/576 카메라별 검사). 이는 실제 모든 Gaussian의 영향이 전 화면이라는 뜻은 아니다. 더 좁고 정확한 투영 구현의 속도는 아직 검증하지 않았다. 1·2차 중복 광선은 두 번 계산한 만큼 합산했으며 메모리는 전체 GPU 사용량이 아닌 Torch 최대 할당량이다. '+link('원 측정·단계별 시간','cost.csv')+'\n')
add('## 5. 실험 4 — 모델이 변할 때 보정이 유지되는가\n')
add('자동 증식은 끄고 공통 학습 경로에서 1,600 update 동안 100 update마다 16회 판단했다. 검사 간격 L=1·2·4·8, α=1/0.35이며 갱신 사이에는 후보 비율만 유지하고 현재 점수로 순위를 다시 계산한다. 과거 Gaussian ID를 재사용하지 않는다. 씬별 50정책 중 실제 검사 정책(stratified/sqrt/proxy/cluster)은 32개다.\n')
selected=[]
for scene in ['room','bicycle']:
    assert shadow[scene]['validation']['zero_truth_rows']==0
    candidates=[x for x in shadow[scene]['policies'] if x['arm'] in ['stratified','sqrt','proxy','cluster']]
    assert len(candidates)==32 and not any(x['diagnostic_gate'] for x in candidates)
    for arm,period,alpha in [('sqrt','1','1.0'),('sqrt','8','1.0'),('proxy','4','0.35'),('periodic_proxy','4','0.35')]:
        x=next(x for x in shadow[scene]['policies'] if x['arm']==arm and x['period']==period and x['alpha']==alpha)
        selected.append([scene,f'{arm}, L{period}, α{alpha}',f"{x['total_s']:.2f}",f"{x['mean_pct']:.2f}/{x['p95_pct']:.2f}",f"{x['f1']:.3f}",f"{x['bias_pp']:+.4f}/{x['jitter_pp']:.4f}"])
add(mdtable(['씬','대표 정책','16회 결정 비용 초','평균/P95 오차 %','F1','편향/변동량 %p'],selected))
add('\n채택 기준은 같거나 더 싼 주기적 전수 정책보다 평균·P95 오차가 낮고 F1 하락이 0.01 이내인 것이다. 참조 코드의 사후 비교군 선택 절차를 적용한 결과 두 씬 모두 **0/32개**였다. 평활화로 흔들림이 줄어도 편향·지연·F1까지 좋아진 것으로 해석하지 않는다. 위 표는 대표값이며 모든 50정책·갱신 후 경과별 오차/F1·비교군을 '+link('진단 근거','diagnostics.json')+'에 보존했다. K=0 판단은 두 씬 모두 0회다. L8은 갱신이 2번뿐이므로 장기 안정성을 입증하지 않는다.\n')
add('시간은 정책별 판단 비용 합계로 공통 학습·검증·독립 전수 채점 시간을 제외했다. shadow의 선택 마스크 NPZ는 원 구현에서 저장하지 않았으므로 events.csv 기반 집계는 가능하지만 모든 선택 집합의 사후 재채점까지 가능하다고 주장하지 않는다. '+link('시간순 전체 판단','temporal.csv')+'\n')
add('## 6. 실험 5 — 분산 추정과 후보 순위 교정을 분리해 판단\n')
add('비중복 두 묶음의 확률 보정 gradient를 a,b라 두면 M=(a+b)/2, D=‖a−b‖²/4, V̂=(1−p)D, Q̂=a·b+pD다. independent 설계는 V̂=D, Q̂=a·b다. Q 평가에는 음수를 그대로 남기고 후보 점수로 바꿀 때만 √max(0,Q̂)를 사용했다. 이 계수를 블록·적응 샘플링에 그대로 적용하지 않는다.\n')
table=[]
for scene in ['room','bicycle']:
    for k in ['exclusive','fixed','independent']:
        v=next(x for x in cov[scene]['aggregate_variance'] if x['kind']==k)
        rel=[x for x in cov[scene]['reliability'] if x['kind']==k]
        table.append([scene,k,f"{v['variance_over_observed_squared_error']:.4f}"]+[f"{float(x['corr']):.3f}" for x in sorted(rel,key=lambda z:int(z['fit_reps']))])
add(mdtable(['씬','설계','분산 합/실제 제곱오차 합','2회','4회','8회','16회','32회','64회'],table))
add('\n씬별 3설계×64회×8뷰와 비중복 합집합 4회 재분할을 측정했다. 64회 신뢰도는 앞 32회 추정과 뒤 32회 오차의 비교다. 상관은 사전에 정한 최대 4,096개 ID 중 관측된 항목, 합계 비율은 dense_nonzero 전체 집계다. 전체 합계가 맞는다는 사실이 모든 Gaussian의 개별 분산이 정확함을 뜻하지 않는다.\n')
table=[]
for scene in ['room','bicycle']:
    for k in ['exclusive','fixed','independent']:
        v=[x for x in cov[scene]['scores'] if x['kind']==k and x['denom']=='native' and x['policy']=='same_K']
        val={x['method']:x['f1'] for x in v}
        table.append([scene,k,f"{val['mean']:.4f}",f"{val['corrected']:.4f}",f"{val['resplit']:.4f}" if 'resplit' in val else '해당 없음'])
add(mdtable(['씬','설계','벡터 평균→크기 F1','공분산 교정 F1','4회 재분할 교정 F1'],table))
add('\n![동일 후보 수에서의 분산 교정 선택 정확도]('+img+'cov_selection.png)\n')
add('제곱크기 추정의 편향·MSE는 줄었지만 실제 후보 선택 F1은 개선되지 않았다. 참 K로 개수를 맞춘 oracle_K와 dense 분모 조건도 별도 기록했다. **따라서 이 교정을 개수 제어와 결합하지 않는다.** 합집합 직접 gradient와 M의 최대 상대차는 Room 9.62×10⁻⁸, Bicycle 8.71×10⁻⁸였다.\n')
add('부호를 유지한 Q의 대표 결과(exclusive, dense에서 gradient가 0이 아닌 관측 전체):\n')
qt=[]
for scene in ['room','bicycle']:
    for method in ['mean','dot','corrected','resplit']:
        x=next(x for x in cov[scene]['signed_q_metrics'] if x['kind']=='exclusive' and x['bucket']=='dense_nonzero' and x['method']==method)
        qt.append([scene,method,f"{x['bias']:+.3e}",f"{x['mse']:.3e}",f"{100*x['negative']:.2f}%"])
add(mdtable(['씬','Q 방식','평균 편향','MSE','음수 비율'],qt)+'\n')
add('추가 비용도 있다. 실사는 각 비중복 설계에서 같은 합집합을 4회 나눠 A/B gradient를 다시 계산했다. 첫 A/B 2회와 합집합 검증 1회, 추가 분할마다 한쪽 1회씩 총 6회 미분한다(반대쪽은 합집합에서 복원). 독립 설계는 A/B 2회+합집합 1회다. 이 횟수는 뷰·반복당이며 처음 전수 기준을 만드는 비용은 별도다. 이는 기본 gradient 한 번의 비용과 같지 않다. 정확한 픽셀별 제곱합을 열거하는 검사는 작은 합성 장면에서만 수행했다. 8광선 전수 열거 6,561/420가지와 실사 분할 평균을 구분한다. 실제 온라인 가속은 실험 3 외에서 주장하지 않는다. 부호 유지 Q의 편향/MSE/음수 비율 및 0·1·2회 이상 관측 구간은 '+link('진단 원자료','diagnostics.json')+'에 있다.\n')
add('## 7. 실험 6 — 후보 수를 실제 추가량으로 바꿨을 때\n')
add('새 seed777의 3k 모델(Room N=363,209, Bicycle N=175,022)에서 시작했다. 학습은 4뷰/update, 기존 좌표 구조 손실·block8이며 진단 8뷰는 별도다. 같은 update의 카메라·광선·위치 잡음 난수 규칙을 공유한다. 100 update마다 ΔN=max(0,min(round(γK_used),cap−N,floor(1.05N)−N))을 사용하고 부모가 없으면 추가하지 않는다.\n')
add('### 7.1 같은 1,600 update, 추가량만 바꾼 대조군\n')
add(mdtable(['씬','방식','실제 N','PSNR dB','SSIM','학습+제어 초'],[[x['scene'],x['arm'],f"{x['N']:,}",f"{x['psnr']:.3f}",f"{x['ssim']:.4f}",f"{x['seconds']:.2f}"] for x in training if x['kind']=='control']))
add('\nγ=0.02, 상한=시작 N의 1.10배, 부모=생존 전체에서 opacity 비례 추출이다. sparse/full/periodic/periodic_proxy에 γ=0.01·0.05 및 selected 부모를 추가해 씬별 12개 민감도를 수행했다. 목표 추가량·실제 추가량·부모 적격 수·상한 도달·학습/검사 시간의 전체 이벤트는 '+link('학습 근거','training.json')+'에, 36개 실행 비교는 '+link('training.csv','training.csv')+'에 있다.\n')
add('native는 원래 update 이후 증식하고 개입 조건은 update 전에 판단·증식하므로 native 대비 차이를 후보 수만의 순수 효과로 단정하지 않는다. all 부모에서는 같은 K와 난수일 때 순위가 달라도 같은 학습 결과가 나올 수 있다. periodic L4·α0.35는 지정 대조군이며 shadow에서 채택한 우승 정책이 아니다. sqrt/proxy/cluster의 실제 학습은 안정성 기준 미달로 보류했다.\n')
add('### 7.2 같은 시간·고정 목표 품질에서 관측한 최소 N\n')
add('예산·목표를 결과 전에 고정했다. Room은 60초·28.95093dB, Bicycle은 27.7165초·21.93770dB다. 별도 native 실행의 예산 내 마지막 PSNR에서 0.1dB를 뺀 목표다. 학습·검사·증식 시간을 포함하고 검증·준비·저장은 별도 기록했다. 예산 안의 **마지막** 검증값을 사용하며 최고값 선택이나 보간을 하지 않았다.\n')
table=[]
for scene in ['room','bicycle']:
    for arm in ['native','periodic','periodic_proxy']:
        vv=[x for x in capacity if x['scene']==scene and x['arm']==arm]
        passed=[x for x in vv if x['passed']];best=min(passed,key=lambda x:x['N'])
        table.append([scene,arm,f"{best['N']:,}",f"{best['psnr']:.4f}",f"{best['ssim']:.4f}",f"{best['seconds']:.3f}",f"{len(vv)-len(passed)}/{len(vv)}",'예' if best['cap_reached'] else '아니오'])
add(mdtable(['씬','방식','최소 관측 N','PSNR','SSIM','예산 내 시각 초','목표 미달/실행','상한 도달'],table))
add('\n![동일 시간의 실제 N과 검증 품질]('+img+'capacity.png)\n')
add('초기 상한 1.05·1.10·1.20배에서 주기적 전수 방식의 실제 N이 같고 상한에 닿지 않아 범위를 확장했다. Room은 1.0025·1.005배, Bicycle은 1.0025·1.005·1.01·1.02배를 추가했다. Room 13개, Bicycle 17개 실행의 예산 내 마지막 검증 시점은 모두 예산의 5% 이내다. Room periodic의 가장 낮은 상한도 성공해 더 낮은 실패 경계는 확인하지 못했다. native는 같은 낮은 상한 확장을 수행하지 않았으므로 표의 최소 관측 N 차이만으로 정책의 최적 크기 우위를 단정하지 않는다. 단일 seed이며 전역 최소 N을 찾았다는 결론도 아니다. '+link('전체 상한·실패·시간 결과','capacity.csv')+'\n')
add('## 8. 보고 결론과 남은 한계\n')
add('''
후보 수를 정확히 추정하는 효과는 개발 장면을 넘어 확인됐다. 반면 현재의 정확한 부분 재검사는 비용이 크고, 갱신 안정성과 위치 선택 개선도 확보하지 못했다. **현재 지지되는 결과는 ‘개수 추정의 일반화’와 ‘주기적 전수 대조군의 제한된 가능성’이며, 새로운 저비용 증식 제어 학습법이 완성됐다는 결과는 아니다.**

다음 검증의 우선순위는 같은 SSIM 기준에서 전 화면 대체를 줄일 수 있는지, 또는 이미 더 저렴한 주기적 전수 보정을 사용할지다. 동일 시간·N 비교는 낮은 상한을 native에도 적용하고 독립 seed로 반복해야 한다. 분산 교정은 제곱크기 추정 개선과 순위 개선이 분리된 분석 결과로 남긴다.

Room 실험6의 12개 민감도 등 일부 optional 종료 모델은 저장하지 않았다. 공통 시작 모델, 실행 설정, 전체 학습 곡선·이벤트·품질은 남아 있으나 해당 분기의 새 정성 렌더링에는 재실행이 필요하다. 시간제한 실험의 final.pt는 종료 모델이며 예산 내 마지막 검증 시점 모델과 같다고 가정하지 않는다. 원격 모델 백업·파기는 이 보고서의 수치 완료와 별개로 검증 영수증에서 확인한다.

## 9. 출처와 재현 자료
''')
add(mdtable(['파일','내용'],[
[link('counts.json','counts.json'),'336개 주/전수/민감도 screen의 manifest·audits·selection + 개발 씬 기존 측정'],
[link('diagnostics.json','diagnostics.json'),'실측 비용, shadow 전체 정책·경과별 결과, cov 전체 Q오차·신뢰도·선택, 합성 수식 검산'],
[link('training.json','training.json'),'36개 고정 update + 30개 시간/상한 실행의 곡선·이벤트·사전 고정값·검증'],
[link('provenance.json','provenance.json'),'참조 코드 원문·입력 명세·실행 영수증·checkpoint/코드 SHA·환경 및 baseline51개'],
[link('보고서 생성 코드','build_report.py'),'보존된 실측 CSV/JSON에서 표·그림·요구사항 검사 재생성(GPU 학습 실행 없음)'],
[link('파일 지문 목록','index.json'),'묶음과 원본 자료의 크기·SHA256, 표/그림/요구사항 검증 결과'],
]))
add('''
JSON은 압축 ZIP이 아니라 유사 실험을 합친 자료다. `files`의 원본 상대경로를 찾아 `value`를 읽는다. CSV는 `columns`와 `rows`로 저장해 열 이름 반복을 줄였고 모든 셀을 보존했다. 원본 SHA는 원래 파일 바이트를 가리키며 다시 직렬화한 파일의 SHA와 동일함을 뜻하지 않는다. 기준 학습 30k의 전체 뷰 순서 로그는 로컬에 보존하고 보고 묶음에는 생성 규칙·seed·행 수·원본 SHA를 넣었다. 기계별 절대경로는 실행 당시 출처로 남겼다. 보고서의 상대 링크는 함께 복사하면 그대로 동작한다.

표 재집계에는 이 묶음만으로 충분하다. GPU 실험 재실행에는 manifest에 기록된 원본 데이터·checkpoint·학생 runtime 환경이 추가로 필요하다. 대용량 모델과 NPZ는 로컬 보존 대상으로 GitHub 보고 묶음에 포함하지 않았다. 모델/배열 미포함을 원자료가 삭제됐다는 뜻으로 해석하지 않는다.

전체 보고서 재생성은 보존 작업공간에서 실행한다(numpy·matplotlib 필요).

```bash
python assets/gaussian_count_261221/build_report.py --workspace /home/jinsu/Documents/Github/논문 --out /tmp/gaussian_count_report
```

실험 재실행은 `provenance.json`의 참조 코드와 각 `manifest.json`의 `args`, 모델/입력 SHA를 함께 사용한다. 출처 경로를 현재 머신의 경로로 대응시키되 seed·뷰·손실·p/q·상한은 바꾸지 않는다. 데이터가 필요한 실측을 PDF의 CPU demo 결과로 대체하지 않는다.
''')
report=OUT/'[DIGLAB][261221][모진수]Gaussian_Count_PDF_실험결과.md'
report.write_text('\n'.join(L)+'\n')
checks={'primary_states':153,'parity_states':153,'sensitivity_runs':30,'sensitivity_conditions':42,
        'baselines':51,'fixed_step_training_runs':36,'capacity_runs':30,'cost_rows':216,
        'shadow_rows':1600,'generalization_gate':general['generalization_gate'],
        'conditional_audit_training':'withheld: shadow gate failed',
        'known_limitations':['ETH3D ds2 after ds1 OOM','Room optional final models omitted','no mask NPZ in shadow','single seed actual training']}
dump('index.json',dict(checks=checks,sources=source_index,artifacts={str(p.relative_to(OUT)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in list(A.iterdir())+list(I.iterdir()) if p.is_file() and p.name!='index.json'}))
print(json.dumps({'report':str(report),'files':len([p for p in OUT.rglob('*') if p.is_file()]),'MiB':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())/2**20,'checks':checks},ensure_ascii=False))
