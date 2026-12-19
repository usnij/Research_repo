"""Build a portable report from preserved 1217 measurements; never train or alter source results."""
from pathlib import Path
import csv, json, hashlib, shutil, statistics as st, argparse, re
ap=argparse.ArgumentParser();ap.add_argument('--source-root',type=Path,default=Path('/home/jinsu/Documents/Github/논문'));ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'package');a=ap.parse_args()
ROOT=a.source_root; OUT=a.output
ASSET=Path('assets/variance_joint_261219'); IMAGE=Path('report_image_모진수/261219_variance_joint')
for p in [OUT/ASSET,OUT/IMAGE]:p.mkdir(parents=True,exist_ok=True)
scenes={'Room':('1217/room_ab_261217','1217/room_cce_261217'),'Bicycle':('1217/bicycle_261217','1217/bicycle_261217/cce')}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def readcsv(p):return list(csv.DictReader(p.open()))
def dump(name,d): (OUT/ASSET/name).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
# CSV values remain their exact original strings. No rounding in bundled data.
data={};prov={'source_root':str(ROOT),'audit_date':'2026-12-19','sources':{},'verification_rerun':'All four preserved CPU verification scripts exited 0 on 2026-12-19; no GPU training rerun.'};code={}
def take(p,dest):
 p=ROOT/p; key=str(p.relative_to(ROOT));prov['sources'][key]={'sha256':sha(p),'bytes':p.stat().st_size}
 dest[key]=readcsv(p) if p.suffix=='.csv' else json.loads(p.read_text()) if p.suffix=='.json' else p.read_text()
for scene,(ab,ce) in scenes.items():
 data[scene]={'AB':{},'CCE':{},'metadata':{}}
 for f in ['selection','trials','budget','audit','dense_views','summary']:take(Path(ab)/'main'/f'{f}.csv',data[scene]['AB'])
 for stage in ['c1','e10','e60']:
  for f in (['c1.csv','c2.csv','tiles.csv'] if stage=='c1' else ['branches.csv','effects.csv','tiles.csv']):take(Path(ce)/stage/f,data[scene]['CCE'])
  for f in ['manifest.json','recording.json']+(['common_anchor.json'] if stage=='c1' else ['selected_pair.json','validation_records.json']):take(Path(ce)/stage/f,data[scene]['metadata'])
 for base,fs in [(ab,['commands.json','verification.json','source_manifest.json','checkpoint_receipt.json','data_environment.json','README.md','main/manifest.json','training/resolved_config.json','training/runtime_manifest.json','training/protocol.json','environment.sh']),(ce,['verification.json','summary.json'])]:
  for f in fs:
   p=Path(base)/f
   if (ROOT/p).exists():take(p,data[scene]['metadata'])
 if (ROOT/ce/'commands.json').exists():take(Path(ce)/'commands.json',data[scene]['metadata'])
 for f in ['curves.png','errors.png','selected_views.png']:
  shutil.copy2(ROOT/ab/'main'/f,OUT/IMAGE/f'{scene.lower()}_{f}')
 for f in ['c1_rates.png','e_effects.png']:shutil.copy2(ROOT/ce/f,OUT/IMAGE/f'{scene.lower()}_{f}')
 for base,fs in [(ab,['verify_results.py' if scene=='Room' else 'verify_ab.py']),(ce,['verify_results.py','recorded_run.py'])]:
  for f in fs:take(Path(base)/f,code)
# Preserve prior-record reanalysis separately from new GPU scene data.
replay={}
for f in ['audit.csv','main18.csv','audit.json']:take(Path('1217/room_ab_261217/cpu_check/replay')/f,replay)
take(Path('1217/room_ab_261217/cpu_check.log'),replay)
src=Path('1217/room_ab_261217/runtime_repo/report/code/variance_joint')
for p in (ROOT/src).iterdir():
 if p.suffix in ['.py','.sh','.md']:take(p.relative_to(ROOT),code)
take(Path('1217/room_ab_261217/runtime_repo/report/assets/stoch_adc_261214/data/D_decision_verification.json'),replay)
shutil.copy2(ROOT/'1217/Variance_Joint_Guide.pdf',OUT/ASSET/'Variance_Joint_Guide.pdf')
prov['pdf_sha256']=sha(ROOT/'1217/Variance_Joint_Guide.pdf')
dump('results.json',data);dump('D_previous_records.json',replay);dump('code_and_verification.json',code)
# Data accessor and unbiased sample SD across stochastic repeats.
def rows(scene,stage,filename):
 ab,ce=scenes[scene];group='AB' if stage=='main' else 'CCE';return data[scene][group][str(Path(ab if stage=='main' else ce)/stage/filename)]
def num(r,k):return float(r[k])
def avg(rs,k):return st.mean(num(r,k) for r in rs)
def ms(rs,k,scale=1,d=3):
 v=[num(r,k)*scale for r in rs];return f'{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}' if len(v)>1 else f'{v[0]:.{d}f}'
def sel(s,p,m,den='native'):return [r for r in rows(s,'main','selection.csv') if num(r,'p')==p and r['method']==m and r['denominator']==den]
lines=[]
def add(s=''):lines.append(s)
def table(head,rs):
 add('| '+' | '.join(head)+' |');add('|'+'|'.join(['---']*len(head))+'|')
 for r in rs:add('| '+' | '.join(map(str,r))+' |')
 add()
def img(name,alt):add(f'![{alt}]({IMAGE}/{name})\n')
add('# [DIGLAB] 희소 광선의 증식·재배치 판단과 분산 활용 실험 결과')
add('\n작성: 모진수 · 정리일: 2026-12-19 · 대상: Room / Bicycle\n')
add(f'기준: 1217 폴더의 [Variance_Joint_Guide.pdf]({ASSET}/Variance_Joint_Guide.pdf), 2026-12-16판. **PDF가 요청한 두 씬의 예비실험 A/B·D·C1·C2·E는 완료했다.** 여기서 완료는 고정 모델 판정, 100-step 재배치 비교, 10초·60초 국소 개입까지다. 장면 전체 정책을 적용한 장기 학습·최종 화질·최적 Gaussian 수 탐색은 PDF에서 별도 후속 검증으로 구분한 범위다. 이후 진행한 복셀맵 실험은 이 보고서에 합산하지 않았다.\n')
add('## 요약\n')
add('1. **광선을 줄이면 증식 후보가 늘고 전체 계산과의 일치도가 낮아졌다.** 벡터 평균은 크기 평균보다 낫지만 같은 기대 광선 수의 단일 샘플링보다 우수하지 않았다. 내적 교정은 과잉 선택을 줄이는 대신 실제 후보의 누락을 늘렸다.\n2. **후보 수 보정과 후보 식별은 다른 문제였다.** 5% 검사로 후보 수를 맞춰도 내적 교정의 선택 순위는 평균 벡터보다 좋지 않았다. 재배치에서는 층화 부모 선택이 복제 수 분산을 Room 25.1%, Bicycle 8.6% 줄였지만, 불투명도 분산을 더한 광선 배분의 추가 효과는 작았다.\n3. **“고분산이면 광선 추가, 저분산이면 Gaussian 추가” 가설은 지지되지 않았다.** E의 72개 실행 모두 시작 모델보다 검증 MSE가 증가했다. Room의 고·저분산 차이는 작고 반복 부호가 섞였고, Bicycle은 10초·60초 모두 가설 반대 방향이었다.\n')
add('## 1. 요구사항과 완료 범위\n')
table(['PDF 항목','실제 수행·확인','상태'],[
['1쪽 준비 / D 기록 재분석','기존 92조건×8방식 재분석, 검사율 1·5·10%, 각 100회; CPU 합성·입력 연동 검사','완료'],
['2·4쪽 A/B','씬별 7k 모델 1개, 고정 8뷰; 50·25·12.5·6.25% 각 8회 + 100% 1회; 4점수×2분모','완료: 씬별 선택표 264행'],
['3쪽 D 동일 예산 순위','mean 기반 raw/5% 차이검사/5% 층화검사 예산을 mean·cross에 공통 적용','완료: 씬별 198행'],
['5쪽 C1','공통 재배치 직후 시작, 100 step; dense 1회 + uniform/near/risk 각 8회','완료: 씬별 25분기'],
['5쪽 C2','C1 dense의 생존·opacity·재배치 개수 고정; 복원추출/층화추출 각 100회','완료: 신규 생성과 혼합 안 함'],
['6쪽 E','적격 high/low 영역 쌍; hold/ray/grow; 10초·60초 각각 3회; 별도 검증 8뷰','완료: 씬별 36분기'],
['1쪽 제출 자료','curves/errors, selection/trials/budget/manifest, 학습뷰 가림 시각 확인, 해석','본문 그림 + JSON 원자료로 정리'],
['6쪽 후속 검증','광선 수만 증가/배분만 변경 분리, 전체 장면 장기 학습, 상한별 최적 개수','미실행: 예비 결과 이후의 후속 범위']])
add('이 PDF에는 이전 REV.2의 F1≥0.9를 이유로 E를 보류하는 규칙이 없다. 이번 E는 실제로 수행했다.\n')
add('## 2. 시작 상태와 공통 설정\n')
table(['항목','Room','Bicycle'],[
['렌더러 / 생성 학습기','Sparse GRT, 지정 11/8 학습기','동일'],['체크포인트 / Gaussian 수','7,000 step / 1,011,870','7,000 step / 487,592'],['Gaussian 상한','1,013,619','3,021,939'],['이미지 축소','2배','4배'],['A/B 전체 계산 후보','20,130','60,154'],['고정 학습뷰 ID','134, 11, 101, 228, 14, 135, 162, 12','82, 7, 61, 140, 8, 83, 100, 168'],['A/B 손실','0.8 L1 + 0.2 (1−SSIM)','동일'],['C1/E 손실','0.8 L1 + 기존 opacity/scale 정규화','동일'],['실험 seed / GPU','261216 / RTX 4070 SUPER','동일']])
add('두 시작 모델은 **sparse 학습으로 만든 중기 상태**이며, 과거 다른 PDF에서 사용한 dense 7k 모델과 구분한다. 생성 학습은 step당 4뷰·block 8 설정, 30k 일정 중 7k 저장본을 사용했다. A/B는 이 모델을 고정하고 optimizer 갱신 없이 측정한다. C1은 공통 갱신 7000에서 재배치를 처리한 뒤 Adam을 포함해 복원하고 7001–7100을 비교한다. E는 원래 7k 상태에서 각 분기를 시작한다.\n')
add('시작 모델은 씬당 하나다. 8회 또는 3회 반복은 같은 시작 상태의 샘플링 반복이며 독립 학습 체크포인트 8개/3개가 아니다. A/B 전체 기준도 선택한 8뷰의 dense 판정이며 장면의 정답 증식 위치를 뜻하지 않는다.\n')
add('## 3. A/B — 광선을 줄이면 후보 판정이 어떻게 달라지는가\n')
add('각 시점의 위치 gradient에 카메라–Gaussian 거리/2를 곱한다. 시점별 점수를 합한 뒤 nonzero gradient 관측 횟수로 나누고, 점수 ≥ 0.0002를 후보로 삼는다. 최대 축이 장면 크기의 1% 이하이면 clone, 그 외는 split 후보로 기록했다. 실제 증식은 실행하지 않는다.\n')
table(['점수','계산','기대 광선 예산'],[['single','‖g‖','확률 p 한 묶음'],['mean_norm','(‖a‖+‖b‖)/2','독립 p/2 두 묶음'],['mean','‖(a+b)/2‖','위와 같은 a,b'],['cross','√max(0,a·b)','위와 같은 a,b']])
add('a,b는 각 샘플링 확률로 보정한 벡터다. 중복 픽셀은 두 번 계산한다. 전체 영상에서 L1+SSIM 미분을 먼저 고정하므로 서로 같은 손실의 광선 기여를 비교한다. 이 과정의 시간은 실제 sparse 학습의 가속 수치로 해석하지 않는다.\n')
add('### 3.1 후보 수와 F1\n')
add('native 분모 기준, 8회 평균. 각 셀은 **후보 수 / F1**. F1=2TP/(2TP+FP+FN), 1이면 전체 계산의 후보 집합과 완전히 일치한다. 전체 반복 및 표준편차는 원자료에 보존했다.\n')
table(['씬','광선 비율','single','크기 평균','벡터 평균','내적 교정'],[[s,f'{p*100:g}%']+[f'{avg(sel(s,p,m),"predicted"):,.0f} / {avg(sel(s,p,m),"f1"):.4f}' for m in ['single','mean_norm','mean','cross']] for s in scenes for p in [.5,.25,.125,.0625]])
for s in scenes:img(f'{s.lower()}_curves.png',f'{s} 후보 수와 F1, 평균과 반복 표준편차')
add('### 3.2 과잉 선택과 누락: 25%\n')
table(['씬','점수','FP 과잉','FN 누락','정밀도','재현율'],[[s,m,f'{avg(sel(s,.25,m),"fp"):,.1f}',f'{avg(sel(s,.25,m),"fn"):,.1f}',f'{avg(sel(s,.25,m),"precision"):.4f}',f'{avg(sel(s,.25,m),"recall"):.4f}'] for s in scenes for m in ['single','mean','cross']])
add('내적 교정으로 후보 수가 줄어드는 현상 자체를 개선으로 보지 않는다. 두 벡터 내적은 제곱 크기에 대해 불편일 수 있지만, 음수를 0으로 자르고 제곱근을 취한 뒤 임계값 판정을 하면 실제 후보도 빠질 수 있다.\n')
add('### 3.3 분모 효과와 분산 진단\n')
add('native는 샘플링 gradient의 nonzero 관측 수, fixed는 dense nonzero 관측 수다. 두 묶음 방식의 native 분모는 평균 벡터로 통일했다. fixed는 원인 분석용이며 sparse 계산에서 무료로 얻는 값이 아니다.\n')
table(['씬','비율','single F1 native→fixed','mean F1 native→fixed','cross F1 native→fixed','분산 추정/실측 오차','음수 내적'],[[s,f'{p*100:g}%']+[f'{avg(sel(s,p,m),"f1"):.4f} → {avg(sel(s,p,m,"fixed"),"f1"):.4f}' for m in ['single','mean','cross']]+[f'{avg([r for r in rows(s,"main","trials.csv") if num(r,"p")==p],"estimated_trace")/avg([r for r in rows(s,"main","trials.csv") if num(r,"p")==p],"squared_error"):.4f}',f'{avg([r for r in rows(s,"main","trials.csv") if num(r,"p")==p],"negative_active")*100:.2f}%'] for s in scenes for p in [.5,.25,.125,.0625]])
add('분산 추정은 ‖a−b‖²/4, 실측 오차는 ‖(a+b)/2−G‖²다. 위 비율은 Gaussian·뷰 전체 합의 반복 평균끼리 나눈 값이다. 1에 가까워도 **Gaussian 하나하나의 분산 추정이 정확하다는 증거는 아니다.** 음수 내적 비율의 분모는 평균 벡터가 nonzero인 Gaussian–뷰 관측이다.\n')
add('실제 광선 비용도 확인했다. 다음은 전체 픽셀 대비 반복 평균 비율이며 paired는 중복 계산을 포함한다. 100%에서도 paired는 50% 두 묶음이므로 무작위성이 남는다.\n')
table(['씬','기대 비율','single 실제','paired 실제','중복/전체'], [[s,f'{p*100:g}%']+[f'{avg([r for r in rows(s,"main","trials.csv") if num(r,"p")==p],k)/avg([r for r in rows(s,"main","trials.csv") if num(r,"p")==p],"pixels")*100:.3f}%' for k in ['single_rays','pair_rays','overlap']] for s in scenes for p in [.5,.25,.125,.0625]])
add('### 3.4 오판 위치와 가림 확인\n')
for s in scenes:
 img(f'{s.lower()}_selected_views.png',f'{s} 고정 학습뷰 8개')
 img(f'{s.lower()}_errors.png',f'{s} 대표 시점의 과잉 선택과 누락')
add('선택된 Room 영상에는 식물·테이블·의자 등의 가림 경계, Bicycle 영상에는 벤치·자전거 프레임·수목의 겹침이 있다. 가림 정도는 PDF 요구대로 시각 확인했으며 씬 간 가림량의 정량 비교는 수행하지 않았다. 오판 그림은 6.25% 첫 반복의 **8뷰 합산 Gaussian 판정을 첫 뷰의 중심점에 투영**한 결과다. 해당 픽셀 자체의 오차 원인이나 표면 가시성의 정답으로 읽지 않는다.\n')
add('## 4. D — 후보 수 추정과 선택 순위를 분리\n')
add('### 4.1 기존 기록 재분석\n')
add('이 표는 새 Room·Bicycle GPU 학습 결과가 아니라 기존 REV.2 판정표의 모의 검사다. 주조건 18개(total_period8, 기본 손실, dense_plus)에서 조건별 100회 |추정 후보 수−전체 후보 수|/전체 후보 수를 평균했다.\n')
r=next(v for k,v in replay.items() if k.endswith('main18.csv'))
table(['검사율','기존 개수','검사 표본만','누락−과잉 차이 보정','층화 검사'],[[f'{q*100:g}%']+[f'{float(next(x["mean_mae_pct"] for x in r if x["method"]=="total_period8" and float(x["q"])==q and x["estimator"]==m)):.3f}%' for m in ['raw','audit_only','difference','stratified']] for q in [.01,.05,.1]])
add('PDF 3쪽 수치를 재현했다. 마스크 경고가 있는 Bicycle S1 12k를 포함한 주조건 18개임을 유지한다. 보고서 데이터에는 경고 열과 모든 조건을 함께 남겼다. 이는 후보 수 추정 오차의 개선이지, 실제 검사 연산 절감이나 개별 후보 선택의 개선을 뜻하지 않는다.\n')
add('### 4.2 새 A/B에서 동일한 K로 순위 비교\n')
add('각 반복에서 mean 점수로 하나의 예산 K를 추정하고 mean과 cross 순위에 똑같이 준다. audit은 5% 검사로 누락을 더하고 과잉을 빼는 차이 보정이다. 층화는 예상 후보/비후보 집단별 검사다.\n')
br=[]
for s in scenes:
 for p in [.5,.25,.125,.0625]:
  for b in ['raw','audit','stratified']:
   rr=[r for r in rows(s,'main','budget.csv') if num(r,'p')==p and r['budget']==b]
   x=[r for r in rr if r['method']=='mean_native'];y=[r for r in rr if r['method']=='cross_native']
   br.append([s,f'{p*100:g}%',b,f'{avg(x,"predicted"):,.1f}',f'{avg(x,"f1"):.4f}',f'{avg(y,"f1"):.4f}',f'{avg(y,"selected_zero"):.1f}'])
table(['씬','비율','K 결정','공통 K','mean F1','cross F1','cross 0점 선택 수'],br)
add('모든 비율에서 같은 후보 수의 cross 순위는 mean보다 낮은 F1이었다. 후보 수가 맞는 것과 적절한 Gaussian을 찾는 것은 별개임을 확인했다.\n')
add('## 5. C1 — 재배치 판단용 광선 배분\n')
add('동일 모델·Adam·학습뷰 순서·위치 잡음 난수로 100 step을 비교한다. dense는 모든 픽셀, 나머지는 매 step 12.5% 복원추출이다. near는 절반 균일 + 절반 opacity 임계값 근접도 배분, risk는 절반 균일 + 나머지에 근접도와 opacity gradient 분산을 함께 사용한다. 사전 측정은 각 학습뷰의 4×4 영역에서 1,024광선씩 두 번 추출한다. opacity 임계값은 0.005, 근접도 폭은 0.002다.\n')
add('**잘못 옮김**은 dense에서 살아남는데 sparse에서 사망한 수/dense 생존 수, **놓친 사망**은 dense에서 사망하는데 sparse에서 살아남은 수/dense 사망 수다. 두 분모가 다르므로 비율끼리 단순 합산하지 않는다. 각 sparse 조건 8회 평균 ± SD.\n')
cr=[]
for s in scenes:
 for arm in ['uniform','near','risk']:
  r=[x for x in rows(s,'c1','c1.csv') if x['arm']==arm]
  cr.append([s,arm,ms(r,'false_death_rate',100),ms(r,'missed_death_rate',100),ms(r,'fp',d=1),ms(r,'fn',d=1),ms(r,'seconds',d=2)])
table(['씬','방식','잘못 옮김 (%)','놓친 사망 (%)','잘못 옮긴 수','놓친 수','100 step 초'],cr)
add('dense 생존/사망 수는 Room 927,853/84,017, Bicycle 474,377/13,215다. near→risk의 오류 비율 변화는 Room −0.0002/+0.0046%p, Bicycle −0.0066/−0.0416%p로 작다. 이 결과만으로 분산 추가의 안정적인 우위를 주장하지 않는다. 시간에는 아래 사전 측정 비용이 별도로 필요하며 실행 순서·반복 차이도 있어 표의 차이를 알고리즘 가속률로 단정하지 않는다.\n')
for s in scenes:img(f'{s.lower()}_c1_rates.png',f'{s} C1 두 오류 비율')
add('## 6. C2 — 부모 샘플링의 중복·변동\n')
add('C1 dense의 재배치 직전 opacity, 생존 목록과 옮길 개수를 고정했다. opacity 비례 기존 복원추출과 누적확률을 같은 폭으로 나누는 층화추출을 각각 100회 비교했다. 신규 생성은 섞지 않았다.\n')
table(['씬','방식','옮길 수','복제 수 분산 합','고유 부모 평균±SD','선택 시간(ms)'],[[s,r['sampler'],r['count'],f'{num(r,"trace_var"):,.3f}',f'{num(r,"unique_mean"):,.2f} ± {num(r,"unique_sd"):.2f}',f'{num(r,"milliseconds_per_sample_set"):.3f}'] for s in scenes for r in rows(s,'c1','c2.csv')])
add('층화추출의 분산 합은 Room에서 기존의 0.7490배, Bicycle에서 0.9140배였다. 같은 부모를 여러 번 뽑는 변동이 줄었다는 결과이며 실제 재배치 후 최종 화질 향상까지 검증한 것은 아니다. 100회 집계값과 고정 입력은 보존했지만 개별 100회 부모 ID 목록이 보고용 JSON에 들어있는 것은 아니다.\n')
add('## 7. E — 분산으로 광선 추가와 Gaussian 추가의 이득을 구분할 수 있는가\n')
add('같은 학습뷰에서 평균 RGB MSE·영역 픽셀 수·관측 Gaussian 수 차이가 각각 20% 이내인 영역 쌍 중 위치 변동량 비가 가장 큰 쌍을 고른다. 검증뷰는 선택에 쓰지 않는다. hold=12.5% 광선 유지, ray=18.75% 광선 및 선택 영역 집중, grow=12.5% 광선에 Gaussian 64개를 한 번 추가한다. 부모 후보 상한 1,024개. 자동 재배치·추가를 중지하고 10초·60초 각각 같은 난수 반복 3회를 비교한다.\n')
table(['씬','선택뷰','고/저 영역','영역 MSE 고/저','관측 Gaussian 고/저','위치 변동량 고/저'],[['Room','228','7 / 13','0.000820 / 0.000955','4,770 / 5,545','0.021659 / 0.002773'],['Bicycle','83','10 / 11','0.003112 / 0.003642','2,975 / 3,264','0.215736 / 0.048755']])
add('이득=개입 전 검증 MSE−개입 후 검증 MSE. **양수는 개선, 음수는 악화**다. 아래 값은 별도 검증 8뷰의 평균 MSE 변화 ×10⁶이며, 반복 3회 평균 ± SD다.\n')
er=[];dr=[]
for s in scenes:
 for stage in ['e10','e60']:
  for pair in ['high','low']:
   rr=[r for r in rows(s,stage,'branches.csv') if r['pair']==pair];ee=[r for r in rows(s,stage,'effects.csv') if r['pair']==pair]
   er.append([s,stage[1:]+'초',pair]+[ms([r for r in rr if r['arm']==arm],'gain',1e6) for arm in ['hold','ray','grow']]+[ms(ee,'ray_vs_grow',1e6)])
  ef=rows(s,stage,'effects.csv');ds=[(float(next(r['ray_vs_grow'] for r in ef if r['pair']=='high' and int(r['rep'])==i))-float(next(r['ray_vs_grow'] for r in ef if r['pair']=='low' and int(r['rep'])==i)))*1e6 for i in range(3)]
  dr.append([s,stage[1:]+'초',f'{st.mean(ds):+.3f} ± {st.stdev(ds):.3f}',', '.join(f'{v:+.3f}' for v in ds),f'{sum(v>0 for v in ds)}/3'])
table(['씬','시간','영역','hold 이득','ray 이득','grow 이득','ray−grow'],er)
add('가설의 직접 비교값은 **(고분산 ray−grow)−(저분산 ray−grow)**다. 양수이면 고분산에서 광선 쪽으로 상대 이득이 이동한 것이다.\n')
table(['씬','시간','고−저 차이, ×10⁶','반복별 값','가설 방향 반복'],dr)
for s in scenes:img(f'{s.lower()}_e_effects.png',f'{s} 국소 개입 효과')
add('72/72개 분기의 검증 MSE가 시작 모델보다 증가했다. 따라서 ray−grow가 양수인 조건도 “광선을 더 쏘면 화질이 좋아졌다”가 아니라 “grow보다 덜 악화됐다”는 뜻이다. Room의 차이는 작고 부호가 섞이며 Bicycle은 모두 가설 반대다. **이번 설정에서 가설을 지지하는 일관된 신호는 확인하지 못했다.**\n')
add('한 뷰 연속 학습·손실 변경·제한 시간 내 실제 갱신 수 차이가 포함되어 있으므로 악화 원인을 분산 자체로 확정할 수는 없다. ray는 광선 수와 공간 배분을 동시에 바꾼다. Room은 시작 개수가 상한에 가깝지만 64개 추가는 실제로 수행했고, Bicycle은 상한에 여유가 있으므로 두 씬을 모두 “상한 때문에 추가하지 못했다”고 설명할 수 없다.\n')
add('### 7.1 사전 측정 비용과 실제 수행량\n')
pr=[];cost=[]
for s in scenes:
 for stage in ['c1','e10','e60']:
  rr=rows(s,stage,'c1.csv' if stage=='c1' else 'branches.csv');v=rr[0]
  tiles=rows(s,stage,'tiles.csv');pr.append([s,stage,f'{float(v["pilot_seconds_shared"]):.3f}',f'{sum(int(t["pixels"]) for t in tiles):,}','262,144'])
 for stage in ['e10','e60']:
  for pair in ['high','low']:
   for arm in ['hold','ray','grow']:
    rr=[r for r in rows(s,stage,'branches.csv') if r['pair']==pair and r['arm']==arm]
    cost.append([s,stage[1:],pair,arm,f'{avg(rr,"steps"):.1f}',f'{avg(rr,"rays"):,.0f}',f'{avg(rr,"seconds"):.3f}',f'{avg(rr,"setup_seconds"):.3f}'])
table(['씬','실험','사전 측정 초','사전 full-forward 광선','사전 sampled forward/backward 광선'],pr)
add('다음은 각 3회 평균. 수동 추가 비용은 제한 시간에 포함한다. 모델 복원·데이터 로딩·사후 검증 렌더링은 제한 시간 밖이며, 광선은 중복을 포함한 draw 수다.\n')
table(['씬','제한초','영역','분기','갱신 수','광선 수','실측초','추가 준비초'],cost)
add('## 8. 검증·원자료·재현\n')
add('2026-12-19에 보존된 독립 검증 스크립트 네 개를 다시 실행했고 모두 통과했다. 새 GPU 학습은 하지 않았다.\n')
table(['검사','결과'],[['100% single의 전체 계산 재현','두 씬 native/fixed 모두 FP=FN=0'],['A/B 반복 배열 재계산','씬별 33회, 선택표 264행, 동일 예산 198행, 검사 1,188행 확인'],['C1 저장 opacity 판정','씬별 25분기에서 FP/FN·분모·100-step 구간 재계산'],['E 검증 배열','씬별 36분기 MSE 변화·조치 차이 재계산; train/validation 분리 및 10/60초 동일 영역 쌍 확인'],['코드·체크포인트','해시 일치, 원 알고리즘 변경 없음; 기록 보강 wrapper는 별도 보존'],['남긴 진단 경고','Room view 135의 visibility=0/nonzero-gradient 2건 유지; 정의한 nonzero 분모로 계산']])
add(f'- [결과 데이터 results.json]({ASSET}/results.json): Room/Bicycle별 원본 CSV 행, 반복별 선택·분산·광선·예산, C1/C2/E 전체 표, manifest·설정·실행 명령·검증 기록. 경로 키로 원 파일을 찾을 수 있다.\n- [기존 기록 D 재분석]({ASSET}/D_previous_records.json): 입력 판정표, 모든 audit 결과, main18 및 CPU 검사 로그.\n- [코드·검증 스크립트]({ASSET}/code_and_verification.json): 제공 알고리즘·README·실행 스크립트와 이번 결과의 독립 검증 코드 원문.\n- [출처 및 파일 해시]({ASSET}/provenance.json): 원본 경로·SHA256·크기, 정리 날짜. 표의 숫자는 CSV에서 재집계하며 CSV 문자열은 반올림하지 않고 보존했다.\n- [보고서 생성 스크립트]({ASSET}/build_report.py): 원자료에서 이 표와 JSON 묶음을 다시 생성한다.\n')
add('대형 checkpoint·Gaussian별 NPZ는 업로드용 묶음에 복제하지 않았고 기존 로컬 원본을 그대로 보존했다. 보고용 JSON은 원래 CSV/JSON을 묶은 것으로, Gaussian별 배열 전체를 대신하지 않는다. 해당 배열의 파일별 해시는 각 씬 verification 기록에 있으며 원자료 위치는 아래와 같다.\n')
for s,(ab,ce) in scenes.items():add(f'- {s} A/B: `{ROOT/ab}`; C1/C2/E: `{ROOT/ce}`.\n')
add('재검증은 위 폴더의 `verify_results.py`(Bicycle A/B는 `verify_ab.py`)를 Python/NumPy 환경에서 실행한다. 실제 GPU 실험 재실행 명령은 results.json의 `commands.json` 항목을 사용하되 출력 경로를 새 폴더로 지정한다. 기반 소스 커밋은 `471529857871c7fff5aa14e7b07f932aa10f9930`이며 실행 환경과 renderer 빌드 해시는 runtime_manifest 항목에 있다.\n')
name='[DIGLAB][261219][모진수]Variance_Joint_PDF_실험결과.md'
(OUT/name).write_text('\n'.join(lines))
shutil.copy2(Path(__file__),OUT/ASSET/'build_report.py')
prov['report_files']={str(p.relative_to(OUT)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file() and p.name!='provenance.json'}
# Self-check the exported tables and all relative report links.
checks={}
for scene in scenes:
 selection=rows(scene,'main','selection.csv')
 assert len(selection)==264 and len(rows(scene,'main','trials.csv'))==33
 assert len(rows(scene,'main','budget.csv'))==198
 for r in selection:
  tp,fp,fn=[int(r[k]) for k in ['tp','fp','fn']]
  assert int(r['predicted'])==tp+fp
  assert abs(float(r['f1'])-2*tp/(2*tp+fp+fn))<1e-12
 assert all(int(r['fp'])==int(r['fn'])==0 for r in selection if float(r['p'])==1 and r['method']=='single')
 assert len(rows(scene,'c1','c1.csv'))==25
 assert all(int(r['repeats'])==100 for r in rows(scene,'c1','c2.csv'))
 for stage in ['e10','e60']:
  br=rows(scene,stage,'branches.csv');ef=rows(scene,stage,'effects.csv')
  assert len(br)==18 and len(ef)==6
  assert all(float(r['gain'])<0 for r in br)
  assert all(int(r['n1'])-int(r['n0'])==(64 if r['arm']=='grow' else 0) for r in br)
  for e in ef:
   gain={r['arm']:float(r['gain']) for r in br if r['pair']==e['pair'] and r['rep']==e['rep']}
   assert abs(float(e['ray_vs_grow'])-(gain['ray']-gain['grow']))<1e-12
 checks[scene]={'AB_trials':33,'selection_rows':264,'budget_rows':198,'C1_branches':25,'C2_repeats_per_sampler':100,'E_branches':36,'passed':True}
links=re.findall(r'\]\(([^)]+)\)',(OUT/name).read_text())
assert all((OUT/link).is_file() for link in links if not link.endswith('provenance.json'))
prov['export_validation']={'passed':True,'scenes':checks,'local_links_checked':len(links),'PDF_scope':'1217/Variance_Joint_Guide.pdf; two-scene preliminary experiments, not full-training policy validation'}
dump('provenance.json',prov)
print(OUT/name);print('files',len(list(OUT.rglob('*'))),'bytes',sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
