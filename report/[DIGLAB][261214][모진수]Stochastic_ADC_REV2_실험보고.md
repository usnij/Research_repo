# 표집 gradient의 분산과 densification 교정 — REV.2 실험 보고

작성일: 2026-12-14 · 보고 범위: **교정식 검증과 E 진행/보류 판단까지**. 원문의 H는 사용자 요청으로 제외했고, 11~12절의 새 replay 구현은 별도 후속 연구다.

## 요약

1. 표집에 따른 densification 통계 부풀림을 확인했고, B의 **1/k 분산 설명 기준**을 충족했다.
2. 두 교정 후보 모두 GRT 주조건 18개에서 **F1 0.9에 미달**해 교정 학습(E)은 보류한다.
3. B 추가 분석·커널 C·경계 씬 검증 결과와 출처를 보존했으며, **유효성 경고 20개 행**은 별도로 표시했다.

## 1. 연구 질문과 교정 방법

질문은 **“표집으로 빨라진 backward가 densification 대상을 바꾸는가, 실측 분산만으로 원래 선택을 복원할 수 있는가?”**이다. 같은 모델·같은 뷰에서 정확한 backward와 표집 backward를 비교한다. 학습 모델이 달라서 생긴 차이와, 한 모델에서 backward만 바꿔 생긴 차이를 구분한다.

ADC는 Gaussian마다 위치 gradient의 **크기를 먼저 구한 뒤 여러 뷰에서 평균**하여 clone·split 대상을 고른다. 표집 gradient의 벡터 평균이 exact와 가까워도, 잡음이 섞인 벡터의 크기 평균은 커질 수 있다. 따라서 B의 벡터 평균 수렴, C의 분산 추정 정확도, D의 선택 집합 복원은 서로 다른 검증이다.

| 비교 | 바꾸는 것 | 그대로 두는 것 |
|---|---|---|
| 무교정 | stochastic backward | 동일 모델·뷰·손실·ADC 임계값 0.0002 |
| 후보 1 | 전체 분산으로 ADC 점수를 축소 | 임계값·뷰 순서·모델 |
| 후보 2 | gradient 방향에 수직인 분산만으로 축소 | 임계값·뷰 순서·모델 |
| 배율 대조 | 선택 씬에서 정한 고정 threshold 배율 | 확인 씬에서 추가 튜닝 없음 |

분산을 재는 step에서 `A=Σ w²‖g‖²`, `B=Σ w²V`를 누적한다. `w=카메라 거리/2`, `m=분산을 잰 횟수`, `n=보인 전체 횟수`로 두면 교정은 다음과 같다. 기호 B는 아래 식의 분산 누적값이며 측정 항목 B와 구분한다.

```text
ρ = clip(1 − (1 − 2/(3m)) × B/A, 0, 1)
교정 ADC 점수 = √ρ × (Σ w‖g‖)/n
```

표집 분산을 이용해 **densification 통계만 줄이는 방법**이다. 이 고정 모델 실험에서 pose·K, 렌더 이미지, 모델 파라미터를 보정한 것은 아니다. 기본 분산 측정 비율은 무작위 1/8이며 1/4·1/16도 비교했다.

## 2. 원문 요구사항별 판정

대조 기준은 [사용자 지정 계획](https://claude.ai/artifact/Jf4YMsf8inN7fH2MqBFatE)의 보존된 [REV.2 원문](assets/stoch_adc_261214/provenance/REV2_요구원문.txt) 2·4·6·7·8·12절이다. 이 보고서 작성 시 웹의 최신 변경 여부를 재확인했다고 주장하지 않는다. 원문 7절의 기준을 결과에 맞춰 바꾸지 않았다. [초기 9개 점검을 포함한 요구사항 대조표](assets/stoch_adc_261214/요구사항_대조표.md)에서 요구·근거·예외를 항목별로 확인할 수 있다.

| 항목 | 사전 기준·요구 | 결과와 보고 상태 |
|---|---|---|
| A 부풀림 | 95% CI 하한>1.10, 2/3씬·2/3 checkpoint | 기존 dense+ E0 기본손실 9/9 하한 충족; 전체 손실·분모·reference 표 보존 |
| B 분산 설명 | 1/k 기울기>0, 절편/정확에너지 ±5% | 새 GRT 기본손실 dense+ 18/18 수치 기준 충족; 별도 경고 1조건 포함 |
| B 추가 분석 | Gaussian별 분산 비율·64회 평균 편향, opacity별 | 90개 본 조건 전부 측정; original/dense+ 구분; 표집 오차도 함께 기록 |
| C 추정 | gradient 크기 구간별 slope 0.8~1.25; 주기 1/4·1/8·1/16 | 구간별 slope·rho 확보; 안정적인 통과 없음. 미달에 따른 커널 제곱합 검토·실측도 수행 |
| D 선택 | F1≥0.9 및 무교정보다 높음; 두 씬 선택/한 씬 확인 | 기본손실 dense+ 두 후보 각각 0/18 통과. Bicycle/Garden 선택 후 Room 고정 적용 |
| 경계 처리 | 기준을 바꾸지 않고 씬 추가 | Counter S1 3k 측정; original/dense+ 모두 후보1 F1<0.9 |
| E 교정 학습 | 개수 ±10%, PSNR ≥기준−0.15dB, 시간≤간격400 | D 미달로 미실행. 교정 후 품질 실패라고 해석하지 않음 |
| F MCMC | 동일 cap의 품질 방향 비교 | 기존 12회 결과 보존. cache 수정 전 결과로 별도 표시 |
| G 속도 | 1/(1−f+f/8)≥1.25 | 기존 6조건 상한1.516~1.835배; 실제 가속 시연 아님 |
| H dead 판정 | 동일 상태에서 100step·표집/뷰 순서 분리 | 사용자 요청으로 제외; 완료로 표시하지 않음 |
| 새 구현 착수 | A·B 기준 및 무교정 F1<0.9; 분산 비율 참고 | 수치상 연구 착수 근거는 있음. 유효성 한계와 C/D 미달을 해결한 방법 완성은 아님 |

## 3. 실험 설정과 결과 계열

공개 코드: `XuPaya/Stoch3DGS`, commit `01dfeba4c4c32e4e11b50841e16c9d9bba249839`. 새 측정 장비는 인스턴스별 RTX 4090(드라이버 보고 VRAM 약48GB), PyTorch 2.1.2+cu118·CUDA11.8이다. [3번 환경 기록](assets/stoch_adc_261214/원본경로_색인.md#source-7b867fb6626705d4).

- 데이터: Mip-NeRF 360 Bicycle·Garden은 images_4, Room·Counter는 images_2. 기존 split·평가 간격8 유지.
- E0: 기준 backward·densify 간격300. S1: stochastic backward·간격300. G0: 3DGUT 기준 모델. 보완용 모델 seed0. 기존 기준선 S0는 stochastic·간격400이다.
- checkpoint 3k/7k/12k는 학습 iteration이다. 누락 E0 3k·7k 및 S1/G0 3k·7k·12k를 재생성하고 기존 E0 12k를 재사용했다. **새 3k/7k와 기존 12k를 같은 학습 궤적으로 간주하지 않는다.**
- A는 기존 200관측 기록 재사용. 새 B/C/D는 고정 모델의 300관측, 첫 50고유뷰 64추출·나머지 250관측 16추출. Counter는 D 전용 300관측·2추출이다. 이미지 수가 부족한 씬은 순열 반복이므로 300고유뷰라고 부르지 않는다.
- 기본손실은 0.8 L1+0.2(1−SSIM). L1 대조는 기존 실험과 같은 0.8계수를 유지. 임계값0.0002·기본 probe1/8 고정; 1/4·1/16은 비교 조건이다.
- GRT는 전체 픽셀 forward 후 ray 안 Gaussian을 표집하는 backward. GUT는 전체 forward 후 L1 loss 픽셀을 1/4·1/16 표집한다.
- gradient는 카메라 거리/2 가중을 적용한다. common 분모는 exact visibility에서 보인 횟수(0-gradient 포함), native는 원래 nonzero-gradient 횟수다. A는 둘 다, D 주표는 common을 사용한다.
- B/C/D 새 측정은 3씬×(GRT12그룹+GUT6그룹)=54그룹·90행, Counter1그룹·2행을 더해 **55그룹·92행**이다. 학습55회라는 뜻이 아니다.
- 기존 A·kernel C·F/G는 기존 모델의 증거로 재사용한다. 새 B와 과거 D를 같은 모델에서 잰 인과 관계처럼 결합하지 않는다.

### 3.1 실제 실행 수와 이번 보고의 범위

기존 학습은 E0 9회·S0 9회·S1 6회, GUT checkpoint용 3회, MCMC 12회로 **39회**다. 보완에서는 누락 모델 생성 9회와 Counter 1회, 총 **10회**를 별도로 실행했다. 보완 측정 55그룹·92행을 학습 횟수에 더하지 않는다. 기존 학습과 보완 학습을 합쳐 동일 조건의 seed 반복으로 집계하지 않는다.

원문의 E 교정 학습은 D 기준에 따라 보류했고 H는 사용자 요청으로 제외했다. [24개 기준선과 12개 MCMC의 실행별 품질표](assets/stoch_adc_261214/상세결과표.md)를 부록에 수록했다.

초기 점검 중 원 TensorBoard 파일 확인과 cap 분기 발동의 독립 검증처럼 증거가 제한된 항목은 대조표에 표시했다. 이를 포함해 REV.2의 모든 절차를 완전 준수했다고 보고하지 않는다.

[기존 학습별 평가·로그](assets/stoch_adc_261214/기존측정_출처색인.md) · [이번 보완 실행 manifest](assets/stoch_adc_261214/원본경로_색인.md#source-4e73ab643767c14b)

## 4. 비교 기준·구현 점검

원문 시험0에서 original과 마지막 hit 포함 기준(dense+)의 차이가1%를 넘으면 A/B/D를 dense+로도 계산하도록 했다. 세 씬 모두 해당하여 original/dense+ 결과를 별도로 남겼다. dense+는 시험용 비교 기준이며 모든 파라미터의 완전한 exactness가 증명됐다는 뜻은 아니다.

| 씬 | 위치 gradient 차이 | dense+ SH 미분/중앙차분 | 합성 hit p50/p90/p99/max | 47hit 초과 ray |
|---|---|---|---|---|
| Bicycle | 1.133% | 1.000023 | 21 / 36 / 58 / 119 | 3.342% |
| Garden | 1.221% | 1.000005 | 26 / 43 / 71 / 125 | 7.146% |
| Room | 3.624% | 0.999995 | 28 / 52 / 82 / 149 | 13.196% |

출처: [시험0·SH·slot·resume 보고와 로그](assets/stoch_adc_261214/원본경로_색인.md#source-d73dad31fc2624c6). 기존 E0 30k·씬당8뷰에서의 진단이며 전체 checkpoint·전체뷰의 hit 분포로 확대하지 않는다.

- C++ cache 할당16/기록64 불일치를64로 수정하고 실제 빌드 폭 확인. native resume의 `build_acc()` 누락을 수정했다. 모델·Adam·step 복원 및 동일 뷰 RGB 차이0을 확인했으나 H의100step 완료를 의미하지 않는다.
- 새 측정은 모델 불변·RGB차이<1e-4·frame/뷰 목록·캐시폭을 검사했다. 스크립트·diff·환경·smoke 로그는 증거 색인에 있다. 원문 9개 1분 점검을 각각 같은 형식으로 모두 실행했다고 소급 인증하지 않는다.
- **실행 순서 차이:** 기존30k 학습은 cache 수정 전이었다. 이후 고정 모델 재측정이 과거 학습의 메모리 문제를 소급 수정하지 않는다. 새로 만든 모델은 cache64로 학습했지만 재사용 E0 12k와 구분한다.

초기 점검 결과의 요지는 **비교 기준을 보완할 필요가 있었고, 이를 반영한 고정 모델 재측정은 확보했다**는 것이다. 기존 학습을 cache64 조건으로 다시 수행한 것으로 해석하지 않는다. [기존 결과별 실제 로그](assets/stoch_adc_261214/기존측정_출처색인.md)에서 원 수치와 재측정 기록을 함께 확인할 수 있다.

## 5. A — 같은 모델에서의 ADC 통계 부풀림

기존 dense+·E0·기본손실·common 결과다. 아래는 새 모델 재측정이 아니다. 원문의 손실2종·분모2종·모델2종·original/dense+ 전체는 [기존 전체 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-6c9c31e5307044af) 및 [정규화 수치·원 로그 연결](assets/stoch_adc_261214/원본경로_색인.md#source-0b6081c30aff3792)에 있다.

| 씬 | step | 표집/기준 초과율 | 95% CI | 하한>1.10 |
|---|---|---|---|---|
| [bicycle](assets/stoch_adc_261214/원본경로_색인.md#source-0edc29ee8adb879b) | 3000 | 1.593 | [1.571, 1.594] | 충족 |
| [bicycle](assets/stoch_adc_261214/원본경로_색인.md#source-34256981ecb74202) | 7000 | 2.539 | [2.415, 2.508] | 충족 |
| [bicycle](assets/stoch_adc_261214/원본경로_색인.md#source-954eead0aaa002b7) | 12000 | 3.119 | [2.806, 2.970] | 충족 |
| [garden](assets/stoch_adc_261214/원본경로_색인.md#source-9a9536d546005ed1) | 3000 | 1.739 | [1.712, 1.758] | 충족 |
| [garden](assets/stoch_adc_261214/원본경로_색인.md#source-9aed6ddf65b79ca0) | 7000 | 2.503 | [2.379, 2.497] | 충족 |
| [garden](assets/stoch_adc_261214/원본경로_색인.md#source-d9f8dac177fb9062) | 12000 | 3.643 | [3.189, 3.530] | 충족 |
| [room](assets/stoch_adc_261214/원본경로_색인.md#source-ad0e1843b0c74031) | 3000 | 1.338 | [1.324, 1.356] | 충족 |
| [room](assets/stoch_adc_261214/원본경로_색인.md#source-6c222f52cd9fe912) | 7000 | 1.549 | [1.528, 1.574] | 충족 |
| [room](assets/stoch_adc_261214/원본경로_색인.md#source-4e50ddf694b3d271) | 12000 | 2.092 | [2.011, 2.139] | 충족 |

[A의 조건별 결과 JSON·실행 로그](assets/stoch_adc_261214/기존측정_출처색인.md)에 original/dense+와 모델·손실·분모별 출처를 연결했다.

뷰 단위 cluster bootstrap 1,000회다. 일부 percentile CI가 점추정치를 포함하지 않는 기록도 그대로 남겼다. CI coverage 검증을 수행했다고 주장하지 않는다.

## 6. B — 1/k 분산 설명과 opacity별 추가 분석

같은 뷰에서 k개 gradient **벡터를 평균한 뒤 제곱 크기**를 계산한다. k=1,2,4,8,16에서 exact 제곱 크기와의 차이를1/k에 회귀한다. 이 관계가 맞아도 개별 Gaussian의 분산 추정 정확성(C)·선택 복원(D)은 별도로 검증해야 한다.

| 조건·원 결과 | 기울기 | 절편/exact 에너지 | 64회 평균 상대오차 | 64회 평균 cosine | B 수치 기준 |
|---|---|---|---|---|---|
| [bicycle E0 3000 default dense+][N2] | 0.0064673 | -0.961% | 0.0582 | 0.9982 | 충족 |
| [bicycle E0 7000 default dense+][N6] | 0.0181694 | -0.986% | 0.0877 | 0.9957 | 충족 |
| [bicycle E0 12000 default dense+][N10] | 0.0319516 | -0.490% | 0.1239 | 0.9919 | 충족 |
| [bicycle S1 3000 default dense+][N14] | 0.0053171 | -1.056% | 0.0547 | 0.9984 | 충족 |
| [bicycle S1 7000 default dense+][N18] | 0.0145460 | -0.940% | 0.0775 | 0.9966 | 충족 |
| [bicycle S1 12000 default dense+][N22] † | 0.0230788 | -1.053% | 0.0952 | 0.9951 | 충족 |
| [garden E0 3000 default dense+][N32] | 0.0123322 | -1.353% | 0.0634 | 0.9979 | 충족 |
| [garden E0 7000 default dense+][N36] | 0.0212416 | -1.369% | 0.1139 | 0.9932 | 충족 |
| [garden E0 12000 default dense+][N40] | 0.0246296 | -1.511% | 0.1627 | 0.9864 | 충족 |
| [garden S1 3000 default dense+][N44] | 0.0090876 | -1.370% | 0.0506 | 0.9986 | 충족 |
| [garden S1 7000 default dense+][N48] | 0.0175902 | -1.423% | 0.0907 | 0.9957 | 충족 |
| [garden S1 12000 default dense+][N52] | 0.0238352 | -1.567% | 0.1349 | 0.9906 | 충족 |
| [room E0 3000 default dense+][N62] | 0.0013226 | -1.760% | 0.0487 | 0.9988 | 충족 |
| [room E0 7000 default dense+][N66] | 0.0022510 | -2.510% | 0.0689 | 0.9975 | 충족 |
| [room E0 12000 default dense+][N70] | 0.0032587 | -3.512% | 0.1031 | 0.9944 | 충족 |
| [room S1 3000 default dense+][N74] | 0.0012016 | -1.523% | 0.0474 | 0.9989 | 충족 |
| [room S1 7000 default dense+][N78] | 0.0019021 | -2.098% | 0.0601 | 0.9981 | 충족 |
| [room S1 12000 default dense+][N82] | 0.0030454 | -2.617% | 0.0939 | 0.9953 | 충족 |

64회 진단 두 열은 각 조건의 **50개 고유 뷰 평균**이다. 아래 그래프는 이 표와 같은 새 모델 계열이다.

![B: 표집 평균 개수에 따른 제곱 크기 초과량](report_image_모진수/261214/B_inverse_k.png)

가로축 1/k가 줄어들수록 초과량이 감소한다. 세로축은 exact 에너지로 정규화했고, 점은 측정값·선은 회귀선이다. 이 관계가 개별 Gaussian의 분산 추정 성공을 보장하지는 않는다.

기존 B의 1/k 그래프와 64회 평균 상대오차·cosine은 [기존 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-6c9c31e5307044af)에 보존했다. 새90조건은300관측 에너지에서 회귀를 재계산했다. [새 전체 B/C/D 표](assets/stoch_adc_261214/원본경로_색인.md#source-28bf2cdeab9b2da1).

### 6.1 표집 분산이 전체 gradient 변동에서 차지하는 비율

Gaussian별 비율은 `표집 분산 / (exact gradient의 뷰 간 분산 + 표집 분산)`이다. 아래는 각 조건에서 구간 내 분산들을 합쳐 구한 비율의 **6조건(E0/S1×3checkpoint) 중앙값**이다. Gaussian별 비율의 평균/중앙값과 다른 집계다. 이 요약에는 경고 조건도 포함되어 있다. 정확한 Gaussian별 분포·관측 개수·각 조건 값은 [540개 구간 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-1a7484d5e3cb7669)에 있다. 표집 분산이 상대적으로 큰 구간을 확인하는 참고값이며 교정 성공 기준으로 새로 사용하지 않는다.

| 씬(default·dense+) | [0,.005) | [.005,.01) | [.01,.05) | [.05,.1) | [.1,.5) | [.5,1] |
|---|---|---|---|---|---|---|
| bicycle | 0.977 | 0.962 | 0.900 | 0.848 | 0.663 | 0.365 |
| garden | 0.981 | 0.973 | 0.926 | 0.873 | 0.696 | 0.418 |
| room | 0.970 | 0.945 | 0.752 | 0.653 | 0.384 | 0.174 |

**분산 비율의 관측:** 낮은 opacity 구간에서는 표집 분산의 비중이 크고, 높은 opacity 구간에서는 상대적으로 작다. 따라서 “표집 분산을 줄여도 어느 Gaussian에서나 영향이 같다”고 볼 수 없다. 이 값은 연구 착수의 참고 근거이며, 높은 비율이 곧 현재 교정식의 성공을 뜻하지 않는다.

### 6.2 64회 평균과 exact의 차이: 표집 오차와 편향을 구분

각 조건의 50고유뷰·opacity6구간에서 `평균 gradient−exact` 벡터와 제곱 오차, 추정 표집 오차를 저장했다. 아래는 기본손실 18조건의 구간별 상대 제곱량 중앙값이다. 각 조건 값은 먼저50뷰 합으로 계산한다. `보정 편향²/에너지=(Σ오차²−Σ표집오차)/Σexact에너지`이며 음수도 자르지 않는다. **체계적 편향에 대한 유의성 판정이나 원문 replay 시험3의99% CI 통과로 해석하지 않는다.**

| opacity | 평균오차²/exact에너지 | 표집오차/exact에너지 | 보정 편향²/exact에너지 |
|---|---|---|---|
| [0,.005) | 0.637003 | 0.636132 | 0.005822 |
| [.005,.01) | 0.367894 | 0.367977 | -0.000991 |
| [.01,.05) | 0.122424 | 0.121813 | 0.000468 |
| [.05,.1) | 0.069833 | 0.069359 | 0.000395 |
| [.1,.5) | 0.017660 | 0.017176 | 0.000545 |
| [.5,1] | 0.003120 | 0.002894 | 0.000252 |

각 열을 조건별로 계산한 뒤 **열마다 중앙값**을 취했으므로 표에서 첫 열−둘째 열이 셋째 열과 정확히 같을 필요는 없다. 원 조건별로는 정의식대로 계산된다. 평균오차에는 유한 표집 오차가 섞여 있으므로 그 전부를 체계적 편향이라고 부르지 않는다.

original과 dense+의 같은 구간 비교를 모두 수록했다. 마지막 hit 누락에 의한 차이와 표집기 자체 편향을 한 숫자로 동일시하지 않는다. [B 분산 그림](assets/stoch_adc_261214/원본경로_색인.md#source-66bbebc914f1932c), [B 편향 진단 그림](assets/stoch_adc_261214/원본경로_색인.md#source-d16e026dfba2363b).

## 7. C — 분산 추정과 rho 주기

앞 8추출로 기준 분산, 독립 뒤 8추출로 추정한다. pair는 두 추출 차이의 제곱/2, pair4는 네 쌍 평균이다. Adam v−m²는 다른 뷰·학습 이력의 비교 대상이다. 아래는 새 기본손실 dense+ 결과이며 **전체 slope가 범위 안이라는 이유만으로 5개 크기 구간을 통과시키지 않는다.**

| 조건·원 결과 | pair 전체 slope | pair 통과구간/5 | pair4 전체 slope | pair4 통과구간/5 |
|---|---|---|---|---|
| [bicycle E0 3000 default dense_plus][N2] | 1.0779 | 1/5 | 0.7072 | 0/5 |
| [bicycle E0 7000 default dense_plus][N6] | 0.7057 | 0/5 | 0.7443 | 0/5 |
| [bicycle E0 12000 default dense_plus][N10] | 0.1710 | 0/5 | 0.8746 | 1/5 |
| [bicycle S1 3000 default dense_plus][N14] | 0.5779 | 0/5 | 1.1086 | 1/5 |
| [bicycle S1 7000 default dense_plus][N18] | 0.6530 | 0/5 | 0.6549 | 0/5 |
| [bicycle S1 12000 default dense_plus][N22] † | 0.4833 | 0/5 | 0.5808 | 0/5 |
| [garden E0 3000 default dense_plus][N32] | 0.7765 | 0/5 | 0.7612 | 0/5 |
| [garden E0 7000 default dense_plus][N36] | 2.0765 | 0/5 | 0.8286 | 1/5 |
| [garden E0 12000 default dense_plus][N40] | 0.1707 | 0/5 | 0.1683 | 0/5 |
| [garden S1 3000 default dense_plus][N44] | 0.8470 | 1/5 | 0.7978 | 0/5 |
| [garden S1 7000 default dense_plus][N48] | 0.5429 | 0/5 | 0.9438 | 1/5 |
| [garden S1 12000 default dense_plus][N52] | 0.3787 | 0/5 | 0.4677 | 0/5 |
| [room E0 3000 default dense_plus][N62] | 0.8543 | 2/5 | 0.8152 | 1/5 |
| [room E0 7000 default dense_plus][N66] | 1.2021 | 1/5 | 0.7333 | 1/5 |
| [room E0 12000 default dense_plus][N70] | 1.8770 | 0/5 | 1.0110 | 1/5 |
| [room S1 3000 default dense_plus][N74] | 0.7439 | 0/5 | 0.7625 | 0/5 |
| [room S1 7000 default dense_plus][N78] | 0.7445 | 0/5 | 0.6932 | 0/5 |
| [room S1 12000 default dense_plus][N82] | 0.3087 | 0/5 | 0.3078 | 0/5 |

전체 90조건의 pair/pair4/Adam·GUT sign·5분위 값은 [보완 JSON](assets/stoch_adc_261214/원본경로_색인.md#source-0ed1a1d87760712e) 및 [C 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-1a7484d5e3cb7669)에 있다. 재사용 E0 12k의 optimizer 제거 사본에서 Adam을 새로 만들어 역사적 결과로 채우지 않는다. 해당 비교는 기존 Adam 증거를 사용한다.

일부 전체 slope는 허용 범위에 들어가지만, 크기 구간 전체에서 안정적으로 맞지 않는다. pair4로 추출 수를 늘려도 같은 문제가 남는다. **분산을 측정할 수는 있으나, 현재 비용 조건에서 Gaussian별 교정에 믿고 쓸 정확도를 확보하지 못했다**는 판정이다. [Adam·GUT 부호 탐침을 포함한 모든 구간 기울기](assets/stoch_adc_261214/상세결과표.md)를 별도 표로 제공한다.

### 7.1 주기 1/4·1/8·1/16 비교

후보별 rho 분포·0/1 비율·probe 없는 Gaussian 개수와 동일 Gaussian의 주기 간 차이를 계산했다. 아래는 기본손실 18조건에서 **각 조건의 분포 요약값을 중앙값으로 집계**한 기술통계다. 학습 중 시간 오버헤드는 E 미실행으로 측정하지 않았다.

| 후보 | rho평균 /4 | rho평균 /8 | rho평균 /16 | rho(/4−/8) std | rho(/16−/8) std |
|---|---|---|---|---|---|
| total | 0.3909 | 0.4825 | 0.5461 | 0.3718 | 0.4130 |
| perp | 0.7751 | 0.8015 | 0.8250 | 0.3819 | 0.3905 |

위 차이의 표준편차는 **같은 조건 안에서 Gaussian별 rho 차이가 얼마나 흩어지는지**를 요약한 값이다. 학습 반복 간 표준편차나 시간 오버헤드가 아니다.

### 7.2 C 미달 후 커널 제곱합 검토

동일 ray·Gaussian의 8슬롯 기여를 합쳐 `V_ray=(8Σ||c||²−||Σc||²)/7`을 계산하는 대안을 구현·측정했다. 미선택 슬롯은 0, 중복 Gaussian은 ray 내 합산, 거리 가중 유지. 추가 forward/backward 없이 계산 가능한 것과 실제 정확성은 별개다. 아래는 **기존 모델·300관측** 결과로 새 모델 C와 구분한다.

| 씬 | step | 기존 pair | kernel1회 | kernel8회평균 | 단일 추정기 판정 |
|---|---|---|---|---|---|
| Bicycle | 3000 | 0.7428 | 0.7543 | 0.7510 | 미달 |
| Bicycle | 7000 | 0.4224 | 0.5459 | 0.5746 | 미달 |
| Bicycle | 12000 | 0.1710 | 0.1784 | 0.9211 | 미달 |
| Garden | 3000 | 0.7395 | 0.7384 | 0.7469 | 미달 |
| Garden | 7000 | 0.4131 | 0.4409 | 0.3967 | 미달 |
| Garden | 12000 | 0.1707 | 0.3317 | 0.2985 | 미달 |

출처: [커널 결과·출처 해시](assets/stoch_adc_261214/원본경로_색인.md#source-0b6081c30aff3792)의 `kernel_records`, [기존 C 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-6c9c31e5307044af). 원문이 요구한 전환 검토를 수행했다. Room까지 커널 검증을 했거나 kernel D·품질 개선을 달성했다고 주장하지 않는다. 8뷰·512추출 기준의 추가 진단에서는 slope 개선 신호가 있었지만 평가 집합이 달라 C 통과 재분류에 쓰지 않았다.

[커널의 조건별 원 결과·실행 로그](assets/stoch_adc_261214/기존측정_출처색인.md)

## 8. D — 선택 복원과 후보 선택

정답 집합은 같은 모델의 exact/dense+ ADC 통계가 0.0002를 넘는 Gaussian이다. Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). **정답에 가까운 densification 대상 선택을 복원하는 검사이며 PSNR의 대체값은 아니다.**

후보 1은 전체 분산, 후보 2는 gradient에 수직인 분산을 사용한다. `rho=clip(1−(1−2/(3n_probe)) B/A,0,1)`로 줄인 `sqrt(rho)·평균 gradient 크기`를 비교한다. 후보와 배율은 Bicycle/Garden만으로 정하고 Room/Counter에 고정했다. Room 결과를 이미 열람했던 보완 실험이므로 새 맹검이라고 하지 않는다.

| 조건·원 결과 | 무교정 F1 | 후보1 F1 | 후보2 F1 | 고정배율 F1 |
|---|---|---|---|---|
| [bicycle E0 3000 default dense_plus][N2] | 0.7667 | 0.8032 | 0.7836 | 0.7692 |
| [bicycle E0 7000 default dense_plus][N6] | 0.5614 | 0.6323 | 0.5853 | 0.6552 |
| [bicycle E0 12000 default dense_plus][N10] | 0.4751 | 0.5550 | 0.4968 | 0.6028 |
| [bicycle S1 3000 default dense_plus][N14] | 0.7890 | 0.8148 | 0.8049 | 0.7397 |
| [bicycle S1 7000 default dense_plus][N18] | 0.6330 | 0.6883 | 0.6553 | 0.6693 |
| [bicycle S1 12000 default dense_plus][N22] † | 0.6054 | 0.6678 | 0.6275 | 0.6565 |
| [garden E0 3000 default dense_plus][N32] | 0.7247 | 0.7993 | 0.7527 | 0.7430 |
| [garden E0 7000 default dense_plus][N36] | 0.5563 | 0.6583 | 0.5885 | 0.5810 |
| [garden E0 12000 default dense_plus][N40] | 0.4178 | 0.5599 | 0.4487 | 0.4652 |
| [garden S1 3000 default dense_plus][N44] | 0.7420 | 0.8135 | 0.7741 | 0.7301 |
| [garden S1 7000 default dense_plus][N48] | 0.6564 | 0.7359 | 0.6879 | 0.6925 |
| [garden S1 12000 default dense_plus][N52] | 0.5840 | 0.6822 | 0.6201 | 0.5945 |
| [room E0 3000 default dense_plus][N62] | 0.8480 | 0.8925 | 0.8678 | 0.6726 |
| [room E0 7000 default dense_plus][N66] | 0.7718 | 0.8321 | 0.7931 | 0.6243 |
| [room E0 12000 default dense_plus][N70] | 0.6259 | 0.7460 | 0.6573 | 0.5207 |
| [room S1 3000 default dense_plus][N74] | 0.8646 | 0.8969 | 0.8840 | 0.6824 |
| [room S1 7000 default dense_plus][N78] | 0.8139 | 0.8529 | 0.8318 | 0.6599 |
| [room S1 12000 default dense_plus][N82] | 0.7123 | 0.7807 | 0.7380 | 0.5746 |

기본손실·dense+ 후보 선택 평균 F1은 후보 1=0.70086, 후보 2=0.65211이므로 후보 1을 선택했다. 고정 배율 1.92400은 threshold 조정 대조이며 shrinkage와 다른 방법이다. Room에서는 이 배율이 무교정보다 낮은 F1을 보여, 단순 스케일 조정이 씬 간에 안정적으로 적용되지 않았다. [모든 손실/reference의 선택·배율](assets/stoch_adc_261214/원본경로_색인.md#source-115ccee366bfbf19).



| 방법 | 평균 Precision | 평균 Recall | 평균 F1 | 평균 Spearman |
|---|---|---|---|---|
| 무교정 | 0.5263 | 0.9848 | 0.6749 | 0.9562 |
| 후보 1 | 0.7212 | 0.7760 | 0.7451 | 0.6213 |
| 후보 2 | 0.5716 | 0.9333 | 0.6999 | 0.8458 |

위 표는 18조건의 **조건별 지표를 단순 평균**한 값이며 모든 Gaussian을 합쳐 계산한 F1이 아니다. 후보 1은 과도한 선택을 줄여 precision을 높이지만, exact가 고른 대상을 놓치는 recall 손실도 생긴다. 후보 1의 순위상관은 무교정보다 낮아졌으므로, F1 개선을 전체 순위 복원 성공으로 해석해서도 안 된다. 순위상관이 높더라도 고정 threshold 근처의 집합이 다르면 F1은 낮을 수 있다.

[92조건의 TP·FP·FN·Precision·Recall·F1·Spearman 전체표](assets/stoch_adc_261214/상세결과표.md)

### 8.1 경계 확인 — Counter 추가 씬

과거 Room S1 3k의 0.8986을 반올림해 통과시키지 않고 Counter를 추가했다. 새 Room 값 0.89687과 기존 값 0.8986은 모델 계열이 다르다. Counter는 D 전용이고 후보·probe·배율을 다시 맞추지 않았다.

| 조건·원 결과 | 무교정 F1 | 후보1 P | 후보1 R | 후보1 F1 | 후보2 F1 | 고정배율 F1 |
|---|---|---|---|---|---|---|
| [counter S1 3000 default original][N91] | 0.8723 | 0.8882 | 0.8881 | 0.8881 | 0.8824 | 0.6633 |
| [counter S1 3000 default dense_plus][N92] | 0.8758 | 0.8947 | 0.8873 | 0.8910 | 0.8857 | 0.6631 |

### 8.2 GUT 보조 비교

GUT는 일부 조건에서 F1 수치가 0.9를 넘는다. 이를 숨기지 않되, **18개 행 모두 가시성 마스크 경고가 있으므로 최종 유효성 통과로 인정하지 않는다.** 후보는 같은 fraction의 Bicycle/Garden에서 선택했다. 전체 P/R/F1·Spearman은 증거 색인과 JSON에 있다.

| 씬·step·표집률(원 결과) | 무교정 F1 | 후보1 F1 | 후보2 F1 |
|---|---|---|---|
| [bicycle 3000 f=0.25][N25] † | 0.9302 | 0.9464 | 0.9416 |
| [bicycle 3000 f=0.0625][N26] † | 0.7415 | 0.8123 | 0.7718 |
| [bicycle 7000 f=0.25][N27] † | 0.9096 | 0.9303 | 0.9185 |
| [bicycle 7000 f=0.0625][N28] † | 0.7057 | 0.7793 | 0.7233 |
| [bicycle 12000 f=0.25][N29] † | 0.9112 | 0.9137 | 0.9169 |
| [bicycle 12000 f=0.0625][N30] † | 0.7234 | 0.7526 | 0.7336 |
| [garden 3000 f=0.25][N55] † | 0.8814 | 0.9308 | 0.9034 |
| [garden 3000 f=0.0625][N56] † | 0.5192 | 0.7778 | 0.5726 |
| [garden 7000 f=0.25][N57] † | 0.9067 | 0.9464 | 0.9189 |
| [garden 7000 f=0.0625][N58] † | 0.6697 | 0.8202 | 0.6955 |
| [garden 12000 f=0.25][N59] † | 0.9314 | 0.9434 | 0.9352 |
| [garden 12000 f=0.0625][N60] † | 0.7675 | 0.8167 | 0.7784 |
| [room 3000 f=0.25][N85] † | 0.9399 | 0.9395 | 0.9458 |
| [room 3000 f=0.0625][N86] † | 0.6989 | 0.8237 | 0.7404 |
| [room 7000 f=0.25][N87] † | 0.9329 | 0.9265 | 0.9340 |
| [room 7000 f=0.0625][N88] † | 0.7163 | 0.7989 | 0.7355 |
| [room 12000 f=0.25][N89] † | 0.8721 | 0.8881 | 0.8746 |
| [room 12000 f=0.0625][N90] † | 0.6311 | 0.7092 | 0.6484 |

## 9. E 보류·F/G·구현 방향

**현재 결론은 D 선택 복원 기준 미달에 따른 E 보류다.** 원문 7절의 기준을 달성하지 못해 E의 GRT 9회·GUT 15회 교정 풀학습을 진행하지 않았다. 따라서 교정 후 품질·Gaussian 개수·학습시간의 성공이나 실패를 판정할 수 없다.

### 9.1 F — MCMC 조합

M0는 exact, M1은 quasi backward. 씬별 동일 Gaussian cap과 seed 0·1의 평균이며, 실제 학습 중 개수가 매 순간 동일하다는 뜻은 아니다. 이 실험은 ADC 교정과 별개다. 모두 수정 전 학습 기록이다.

| 씬 | 방식 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 학습시간(분) |
| --- | --- | --- | --- | --- | --- |
| bicycle | M0 | 25.406 | 0.7787 | 0.2282 | 61.26 |
| bicycle | M1 | 23.834 | 0.6526 | 0.3811 | 43.65 |
| garden | M0 | 26.982 | 0.8594 | 0.1322 | 60.86 |
| garden | M1 | 27.027 | 0.8505 | 0.1564 | 35.34 |
| room | M0 | 31.242 | 0.9275 | 0.2705 | 109.73 |
| room | M1 | 30.838 | 0.9161 | 0.3003 | 46.65 |

M1은 빨랐지만 SSIM·LPIPS는 세 씬 모두 악화됐다. PSNR 차이(M1−M0)는 Bicycle −1.572dB, Garden +0.045dB, Room −0.405dB다. 원안의 예상인 “약 0.1dB 차이”가 관측 사실인 것은 아니다. 이 차이를 dead 판정 때문이라고 설명하려면 아직 완료되지 않은 H가 필요하다.

### 9.2 G — 속도 상한

같은 checkpoint에서 densification OFF, 200 iteration 중 앞 50 제외, optimizer 학습률 0으로 측정한 수정 전 기록이다. 아래 시간은 기록된 단계별 시간의 합이며 end-to-end 학습시간과 다르다. GUT backward를 이상적으로 8배 빠르게 만들 때의 상한은 `1/(1−f+f/8)`이다.

| 씬 | checkpoint | GRT exact(ms) | GRT quasi(ms) | GUT(ms) | GUT backward 비중 f | 이론 상한 |
| --- | --- | --- | --- | --- | --- | --- |
| bicycle | 7000 | 72.51 | 42.69 | 23.13 | 0.389 | 1.516× |
| bicycle | 12000 | 86.53 | 52.50 | 30.42 | 0.411 | 1.562× |
| garden | 7000 | 91.01 | 51.22 | 29.40 | 0.444 | 1.635× |
| garden | 12000 | 98.02 | 56.84 | 34.26 | 0.464 | 1.683× |
| room | 7000 | 116.28 | 49.98 | 13.58 | 0.520 | 1.835× |
| room | 12000 | 134.69 | 62.70 | 31.38 | 0.428 | 1.599× |

6조건 모두 상한 1.25배는 넘지만 **구현해 얻은 가속률이 아니다.** 새 커널 누적의 실제 전체 학습 오버헤드 역시 아직 측정하지 않았다. 수정 전 GRT 시간은 cache64 조건으로 재측정된 성능이라고 표현하지 않는다.



[F의 12회 실행별 원 품질·학습 로그](assets/stoch_adc_261214/기존측정_출처색인.md) · [G의 forward/backward/BVH/손실/optimizer 단계별 표](assets/stoch_adc_261214/상세결과표.md)

### 9.3 현재 결과가 지지하는 범위

새 방법을 연구할 근거는 남아 있다. 통계 부풀림과 표집 분산의 영향을 확인했고 현재 두 교정식이 정확한 선택을 복원하지 못했다. 다만 새 replay 방법의 속도·품질 우위를 입증한 것은 아니다. 후속 연구에서는 가시성/분모의 일관성을 먼저 확정하고, 기준 분산의 잡음과 방향 추정 오차를 분리해 검증할 필요가 있다. 원문 11~12절의 W0/W1/W2 구현·시험 1~4는 수행 완료로 표시하지 않는다.

## 10. 유효성 경고와 해석 범위

| 경고 | 범위 | 관측·해석 |
|---|---|---|
| exact/stochastic visibility 불일치 | GUT 18행 | RGB 차이 0·exact 마스크 밖 가중 gradient 최대 0·선택 변화 0. 다만 0-gradient 가시성의 변동이 관측 분모에 영향을 줄 수 있어 엄격 검사는 보류 |
| 마스크 적용 여부에 따른 exact 선택 변화 | Bicycle S1 12k 기본손실 original/dense+ 2행 | exact 집합 Gaussian 1개 차이, 후보 선택 변화 0. 크기가 작아도 경고를 삭제하지 않음 |
| cache 수정 시점·모델 계열 | 기존 학습/재사용 E0 12k | 수정 후 측정이 과거 학습을 소급 수정하지 않음 |
| 분산 기준 자체의 추정 잡음 | C의 8회 기준 | 512회 소규모 진단의 개선은 원문 판정 변경 근거가 아님 |

GUT 소규모 추가 진단은 Bicycle/Garden의 2씬×3checkpoint×3뷰×2비교=36건이다. 가시성이 다른 Gaussian의 gradient와 RGB 차이는 0이었다. Room 전수 진단이나 300관측 전체의 검증으로 확대하지 않는다. 원래 엄격 검사는 **ready=false, 20개 경고 행**이다. [경고별 원 결과](assets/stoch_adc_261214/원본경로_색인.md#source-601309842e073966).

## 11. 장비·실제 실행 시간·보존

아래는 이번 보완의 완료 실행 로그에서 합산한 시간이다. 학습은 checkpoint 저장을 제외하고, 측정은 각 완료 그룹의 elapsed를 사용하므로 CPU 처리·동기화를 포함할 수 있다. **순수 GPU 커널 시간·임대 과금 시간·전체 프로젝트 소요시간과 구분한다.** 초기 설치·다운로드·실패 재시도·별도 진단·CPU 보고 작성은 합산하지 않았다.

| 장비별 씬(RTX4090) | 모델 생성 수 | 학습(분) | 측정 그룹 | 측정(분) | 합계(시간) | 근거 |
|---|---|---|---|---|---|---|
| Bicycle | 3 | 19.17 | 18 | 77.51 | 1.611 | [로그](assets/stoch_adc_261214/원본경로_색인.md#source-88b01863265f15fc) |
| Garden | 3 | 22.16 | 18 | 83.32 | 1.758 | [로그](assets/stoch_adc_261214/원본경로_색인.md#source-58aa012cc83cf979) |
| Room + Counter | 4 | 37.57 | 19 | 158.84 | 3.274 | [로그](assets/stoch_adc_261214/원본경로_색인.md#source-3308768fd983ee7c) |

**보존 검증:** 805개 파일·79.44MB, 92개 결과 행, 90개 B 회귀 재계산, 736개 D 판정 재계산, 보고 표·그림 재생성 완료. [검증 JSON](assets/stoch_adc_261214/원본경로_색인.md#source-96499f60dae5992e). 1·2·3번 인스턴스는 보존 검증 후 사용자 요청에 따라 파기했다. [3번 파기 응답](assets/stoch_adc_261214/원본경로_색인.md#source-a3eacf852da98019).

데이터셋·체크포인트·모든 반복 gradient는 로컬로 복사하지 않았다. 고정된 opacity 구간·임계값·배율의 현재 보고는 재생성할 수 있다. 임의의 새 구간·새 threshold·새 뷰로 GPU 재측정하려면 원자료와 모델을 다시 준비해야 한다. 보존된 소스·설정·모델 해시는 실행 추적용이다. 원 결과 JSON과 로그는 유사 실험별 JSON으로 통합했다. 출처 링크에서 통합 파일·원본 경로·SHA256을 확인할 수 있으며, 원본 형식으로 복원할 수도 있다. 79.44MB는 원 보완 증거 파일의 합이며, 기존 실험 출처·색인·그림을 추가한 게시 묶음 전체 크기는 별도 검증 manifest에 기록한다.

## 12. 근거와 재생성

- [92행 전체 B·D 표와 그림](assets/stoch_adc_261214/원본경로_색인.md#source-28bf2cdeab9b2da1), [B opacity·C rho·D held-out 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-1a7484d5e3cb7669).
- [정량 JSON/행별 출처](assets/stoch_adc_261214/원본경로_색인.md#source-0ed1a1d87760712e), [원문 조건 manifest](assets/stoch_adc_261214/원본경로_색인.md#source-4e73ab643767c14b), [실행 범위](assets/stoch_adc_261214/원본경로_색인.md#source-ed6de4b1fcfa0e15).
- [기존A/C kernel/F/G 상세표](assets/stoch_adc_261214/원본경로_색인.md#source-6c9c31e5307044af), [기존 증거·archive member·hash](assets/stoch_adc_261214/원본경로_색인.md#source-0b6081c30aff3792), [시험0·코드 diff·로그](assets/stoch_adc_261214/원본경로_색인.md#source-d73dad31fc2624c6).
- [전체 요구사항 대조표](assets/stoch_adc_261214/요구사항_대조표.md) · [기존 수치의 실행 로그 색인](assets/stoch_adc_261214/기존측정_출처색인.md) · [전체 상세 지표](assets/stoch_adc_261214/상세결과표.md).
- [CPU 재검증·재생성 방법](code/stoch_adc_261214/README.md)에서 실행 명령을 확인할 수 있다. 원 측정값·로그·해시 파일은 변경하지 않는다.
- [통합 전 파일·링크 검증](assets/stoch_adc_261214/원본경로_색인.md#source-09abb2bf8e5c2d22) · [통합 전 게시 파일 SHA256 목록](assets/stoch_adc_261214/원본경로_색인.md#source-e643d20f08db601d).

## 13. 교정식의 개선 방향과 F1 판정에 대한 고찰

### 13.1 현재 교정식은 무엇을 개선했고, 무엇을 놓쳤는가

후보 1은 무교정 대비 평균 F1을 **0.6749 → 0.7451**로 높였다. 그러나 precision 상승(**0.5263 → 0.7212**)과 함께 recall이 **0.9848 → 0.7760**으로 내려갔고, Spearman도 **0.9562 → 0.6213**으로 낮아졌다. 즉, 과도한 선택은 줄였지만 exact가 선택한 Gaussian까지 제외하며 순서를 바꾸었다. 이는 **교정이 전혀 효과 없다는 결과도, 정확한 선택을 복원했다는 결과도 아니다.** 수치는 8절의 18조건별 지표 평균이다.

B의 통과는 표집 수에 따른 분산 변화가 설명된다는 근거다. 그것만으로 분산을 스칼라 크기에서 줄이는 교정식이 Gaussian별 ADC 통계와 threshold 통과 여부까지 정확히 복원한다고 결론낼 수는 없다. C에서 확인한 분산 추정의 불안정성, 방향 추정 오차, visibility·관측 분모의 불일치도 분리해야 한다. 현재 결과만으로 D 미달의 원인을 하나로 확정하지 않는다.

### 13.2 다음 교정은 어떻게 설계할 것인가

**우선순위는 전체 통계를 더 강하게 줄이는 것보다, 불확실한 선택에만 계산을 추가하는 방식이다.** 다음은 후속 실험 제안이며 이번 보고에서 검증한 방법이 아니다.

1. **같은 뷰에서 벡터를 먼저 평균한 뒤 크기를 계산한다.** 같은 Gaussian·모델·뷰를 고정하고 표집 난수만 바꾼 gradient 벡터를 평균한다. 서로 다른 뷰의 벡터를 먼저 섞으면 방향 상쇄로 ADC의 대상 통계가 바뀌므로 구분해야 한다. 독립·무편향 조건에서 평균의 분산은 표본 수에 반비례하지만, backward 자체의 편향은 반복 평균으로 없어지지 않는다. 적은 반복 수부터 F1 개선과 추가 비용을 함께 비교한다.
2. **threshold 부근에서만 추가 표집한다.** threshold에서 충분히 떨어진 Gaussian은 기존 판정을 유지하고, 반복 추정에서 판정이 바뀌는 영역에만 추가 probe 또는 정확한 통계를 사용한다. 다만 Gaussian별 추가 표집이 커널에서 실제로 가능한지, 해당 픽셀·ray의 재계산 비용이 얼마나 되는지는 별도 구현 검증이 필요하다. 현재의 저장 판정 비트만으로 임의 threshold나 이 정책의 효과를 재평가할 수는 없다.
3. **교정량을 정하기 전에 기준과 불확실성을 검증한다.** exact/stochastic의 hit·visibility·분모를 맞추고, 분산 추정과 편향을 구분한다. 그다음 교정 강도나 추가 표집 기준을 선택 씬에서 고정하고 새로운 씬에서 확인한다. 사후에 씬별 배율을 조절해 F1만 높이는 방식은 일반화의 근거로 삼지 않는다.

### 13.3 F1을 통과 기준으로 쓰는 것이 적절한가

**목표가 exact의 densification 선택 집합 복원이라면 F1은 적절한 직접 지표다.** 선택되지 않는 Gaussian이 많을 때 전체 accuracy만 보는 문제를 피하면서, 과잉 선택(FP)과 누락(FN)을 함께 평가한다. 이번 사전 기준인 **F1 ≥ 0.9 및 무교정보다 개선**은 그대로 유지하므로, 현재 D 미달과 E 보류 판정도 바꾸지 않는다.

다만 F1은 FP와 FN의 중요도를 같은 방식으로 다루고, 모든 Gaussian을 동일한 한 건으로 센다. threshold에서 얼마나 떨어졌는지, 누락한 Gaussian이 최종 영상에 얼마나 기여하는지, 추가 계산 비용이 얼마인지는 반영하지 않는다. 따라서 **F1 0.9는 이번 실험의 합격선이지, 렌더링 품질을 보장하는 보편적 법칙은 아니다.** 이 결과만으로 해당 합격선이 달성 불가능하다고 결론낼 수도 없다.

후속 실험에서는 F1을 유지하되 **precision·recall, 선택 개수와 clone/split 구성, threshold까지의 거리별 오분류, 통계 오차·순위, 실제 추가 시간**을 함께 보고하는 것이 좋다. 특히 후보 1처럼 precision을 얻는 대신 recall을 잃는 교정은 누락이 어디서 발생하는지 먼저 확인해야 한다. 새 방법이 D를 충족하면 E에서 **최종 품질·Gaussian 개수·학습시간**을 확인해 선택 복원의 실용적 가치를 판단한다. 평가 기준을 보완한다면 새 실험 전에 고정하며, 이번 결과를 소급해 통과시키는 데 사용하지 않는다.

[N1]: assets/stoch_adc_261214/원본경로_색인.md#source-c543c72accf251f0
[N2]: assets/stoch_adc_261214/원본경로_색인.md#source-c14b2192f9a20dbb
[N3]: assets/stoch_adc_261214/원본경로_색인.md#source-1d72840443b79467
[N4]: assets/stoch_adc_261214/원본경로_색인.md#source-836340d311f2e683
[N5]: assets/stoch_adc_261214/원본경로_색인.md#source-1b46a6e7bbd38cfc
[N6]: assets/stoch_adc_261214/원본경로_색인.md#source-ffbfac2c97880e6d
[N7]: assets/stoch_adc_261214/원본경로_색인.md#source-8e7dcdb2a8337ea2
[N8]: assets/stoch_adc_261214/원본경로_색인.md#source-8e332e80b02b4eb1
[N9]: assets/stoch_adc_261214/원본경로_색인.md#source-3108e3048dbfc823
[N10]: assets/stoch_adc_261214/원본경로_색인.md#source-7cbeb667f121e98d
[N11]: assets/stoch_adc_261214/원본경로_색인.md#source-5fb58c1b5f03791a
[N12]: assets/stoch_adc_261214/원본경로_색인.md#source-2446e079afdea354
[N13]: assets/stoch_adc_261214/원본경로_색인.md#source-f06e110ea867f565
[N14]: assets/stoch_adc_261214/원본경로_색인.md#source-6a8fbe45ed4329fe
[N15]: assets/stoch_adc_261214/원본경로_색인.md#source-fc5676eefb5e846f
[N16]: assets/stoch_adc_261214/원본경로_색인.md#source-1eae2ba62f7a7bd6
[N17]: assets/stoch_adc_261214/원본경로_색인.md#source-74a3fc9f9327c180
[N18]: assets/stoch_adc_261214/원본경로_색인.md#source-e13786333bcf27b5
[N19]: assets/stoch_adc_261214/원본경로_색인.md#source-a5f29b66502bd03d
[N20]: assets/stoch_adc_261214/원본경로_색인.md#source-183472006415c89f
[N21]: assets/stoch_adc_261214/원본경로_색인.md#source-6ef2d3e5bbc662e1
[N22]: assets/stoch_adc_261214/원본경로_색인.md#source-d848976d56f06110
[N23]: assets/stoch_adc_261214/원본경로_색인.md#source-5447c5613842f380
[N24]: assets/stoch_adc_261214/원본경로_색인.md#source-4479656c6cecc26b
[N25]: assets/stoch_adc_261214/원본경로_색인.md#source-b30f3b4ae0a403bb
[N26]: assets/stoch_adc_261214/원본경로_색인.md#source-114d2b1f187dec4e
[N27]: assets/stoch_adc_261214/원본경로_색인.md#source-fc4cf8a729b36fc7
[N28]: assets/stoch_adc_261214/원본경로_색인.md#source-778c3fb63c47aed8
[N29]: assets/stoch_adc_261214/원본경로_색인.md#source-e29179f199719603
[N30]: assets/stoch_adc_261214/원본경로_색인.md#source-a2fe7957401a4007
[N31]: assets/stoch_adc_261214/원본경로_색인.md#source-cf0b0246eec9ff51
[N32]: assets/stoch_adc_261214/원본경로_색인.md#source-a17362cc79e6ea45
[N33]: assets/stoch_adc_261214/원본경로_색인.md#source-f2fe028c8b6fa20f
[N34]: assets/stoch_adc_261214/원본경로_색인.md#source-dd579f7098eadbb0
[N35]: assets/stoch_adc_261214/원본경로_색인.md#source-a92c16472316407d
[N36]: assets/stoch_adc_261214/원본경로_색인.md#source-5ff455c64d9463ab
[N37]: assets/stoch_adc_261214/원본경로_색인.md#source-e951c2d64401e001
[N38]: assets/stoch_adc_261214/원본경로_색인.md#source-7a8214d259c4f496
[N39]: assets/stoch_adc_261214/원본경로_색인.md#source-e208ef85539c44dd
[N40]: assets/stoch_adc_261214/원본경로_색인.md#source-763cb483aded78ca
[N41]: assets/stoch_adc_261214/원본경로_색인.md#source-51a6a67064f90630
[N42]: assets/stoch_adc_261214/원본경로_색인.md#source-8736950c7210a2c3
[N43]: assets/stoch_adc_261214/원본경로_색인.md#source-8355b0f6544610be
[N44]: assets/stoch_adc_261214/원본경로_색인.md#source-0d05a03ff427a0a7
[N45]: assets/stoch_adc_261214/원본경로_색인.md#source-d0506ec864e20f5c
[N46]: assets/stoch_adc_261214/원본경로_색인.md#source-0b3a69a744a25495
[N47]: assets/stoch_adc_261214/원본경로_색인.md#source-d7dbbe5af54dd733
[N48]: assets/stoch_adc_261214/원본경로_색인.md#source-0f2c878a8411ead6
[N49]: assets/stoch_adc_261214/원본경로_색인.md#source-050160cd752e949d
[N50]: assets/stoch_adc_261214/원본경로_색인.md#source-7980419e5aa3db9a
[N51]: assets/stoch_adc_261214/원본경로_색인.md#source-58973fa6b6bd6c72
[N52]: assets/stoch_adc_261214/원본경로_색인.md#source-19aedbdccaa2f709
[N53]: assets/stoch_adc_261214/원본경로_색인.md#source-394c2f8fa978aadc
[N54]: assets/stoch_adc_261214/원본경로_색인.md#source-a376a525fc13f1d2
[N55]: assets/stoch_adc_261214/원본경로_색인.md#source-fcb98b0b4419404f
[N56]: assets/stoch_adc_261214/원본경로_색인.md#source-f17fbd79f11a8fac
[N57]: assets/stoch_adc_261214/원본경로_색인.md#source-cffdba618a47b786
[N58]: assets/stoch_adc_261214/원본경로_색인.md#source-a88d457963d60f25
[N59]: assets/stoch_adc_261214/원본경로_색인.md#source-100552ad3fab2859
[N60]: assets/stoch_adc_261214/원본경로_색인.md#source-8d316d4046bc3c0c
[N61]: assets/stoch_adc_261214/원본경로_색인.md#source-4ad0086b8ac9230b
[N62]: assets/stoch_adc_261214/원본경로_색인.md#source-92a85d3d1fa9f6b7
[N63]: assets/stoch_adc_261214/원본경로_색인.md#source-288df1876e359447
[N64]: assets/stoch_adc_261214/원본경로_색인.md#source-adb7ceef9a792816
[N65]: assets/stoch_adc_261214/원본경로_색인.md#source-66314b92fb8e3282
[N66]: assets/stoch_adc_261214/원본경로_색인.md#source-52b8aaa4eaf82f67
[N67]: assets/stoch_adc_261214/원본경로_색인.md#source-a73fde59b4cd23c6
[N68]: assets/stoch_adc_261214/원본경로_색인.md#source-89bd5315a1327947
[N69]: assets/stoch_adc_261214/원본경로_색인.md#source-ca28fa34717f8240
[N70]: assets/stoch_adc_261214/원본경로_색인.md#source-e9b9226d9e82b883
[N71]: assets/stoch_adc_261214/원본경로_색인.md#source-0f066fe14ec164fa
[N72]: assets/stoch_adc_261214/원본경로_색인.md#source-e4f8a15961016c0e
[N73]: assets/stoch_adc_261214/원본경로_색인.md#source-4e09c7d4a5e42e02
[N74]: assets/stoch_adc_261214/원본경로_색인.md#source-9bf5c57d5c6ead0b
[N75]: assets/stoch_adc_261214/원본경로_색인.md#source-36bb79d41899e582
[N76]: assets/stoch_adc_261214/원본경로_색인.md#source-68837b7326d6e7a9
[N77]: assets/stoch_adc_261214/원본경로_색인.md#source-16934fb29afcff1b
[N78]: assets/stoch_adc_261214/원본경로_색인.md#source-576808f6c6bc4f64
[N79]: assets/stoch_adc_261214/원본경로_색인.md#source-f72f387f67278a18
[N80]: assets/stoch_adc_261214/원본경로_색인.md#source-cdc4d29d277b3c13
[N81]: assets/stoch_adc_261214/원본경로_색인.md#source-89ed44219c843d64
[N82]: assets/stoch_adc_261214/원본경로_색인.md#source-93adcc157bb4d300
[N83]: assets/stoch_adc_261214/원본경로_색인.md#source-ab0404c577c3677b
[N84]: assets/stoch_adc_261214/원본경로_색인.md#source-9da88a6946972397
[N85]: assets/stoch_adc_261214/원본경로_색인.md#source-ffafb9bfe218ac3b
[N86]: assets/stoch_adc_261214/원본경로_색인.md#source-9f8fa2984c19cc15
[N87]: assets/stoch_adc_261214/원본경로_색인.md#source-d2ef636f6e13283f
[N88]: assets/stoch_adc_261214/원본경로_색인.md#source-92a29e80dcc5f99f
[N89]: assets/stoch_adc_261214/원본경로_색인.md#source-d239df23bbb94eda
[N90]: assets/stoch_adc_261214/원본경로_색인.md#source-2e1e336aeedcddb2
[N91]: assets/stoch_adc_261214/원본경로_색인.md#source-6a2bf312b3219202
[N92]: assets/stoch_adc_261214/원본경로_색인.md#source-0c119d06101f1680

파일 통합 후 검증은 [통합 검증 기록](assets/stoch_adc_261214/consolidation_validation.json)을 참고한다.
