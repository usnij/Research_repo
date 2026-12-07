# i3DGS 재현 및 SOLV3R → GUT·PERF-GS 실험 리포트

작성일: 2026-12-07 · 기존 완료 실행의 정량 기록과 저장된 테스트 렌더 기준

요청한 세 실험을 구분해 정리했다. 모든 PSNR 단위는 **dB**, 시간은 **초**다. PSNR·SSIM은 높을수록, LPIPS는 낮을수록 좋다. 평균은 별도 표시가 없으면 장면별 평균의 산술평균이다.

| 구분 | 완료 범위 | 현재 판단 |
|---|---|---|
| 1. i3DGS 공개 구현 재현 | 공식 스크립트의 17개 장면, 테스트 862장 | 품질은 대체로 논문과 비슷한 수준. 공개 코드의 구성 차이와 시간 측정 범위 때문에 엄밀한 동일 재현으로 단정하지 않음 |
| 2. SOLV3R 공식 export → GUT / 데모 | GUT 9/9장면, 데모 8/9장면 | **데모는 GUT가 아닌 native gsplat**. 테스트 카메라·노출 보정 여부가 달라 점수를 직접 순위로 해석할 수 없음 |
| 3. SOLV3R → PERF-GS | SOLV Quality/UltraFast 14/17장면 완료: 일반 11장면 및 TUM 3장면. StaticHikes 3장면 진행·대기 | 일반 11장면의 같은 옵션 COLMAP 대조와 TUM 등록뷰 대조 완료. 기존 3장면의 train pose+K 교체 진단은 COLMAP 대조에 약 0.13~0.25 dB 차이까지 접근 |

정성 비교는 실제 저장 렌더를 사용했다. i3DGS와 PERF의 새 비교 이미지는 각 장면의 **파일명순 테스트 목록 중간 뷰**를 선택했고, PERF의 GT·렌더 RGB는 평가 기록의 SHA256과 대조했다. 색·선명도·노출 보정이나 사후 정합은 적용하지 않았다. GUT는 당시 보존된 선택 뷰 진단을 사용했다.

> **카메라 평가 조건:** i3DGS는 테스트 RGB로 카메라를 추정·보정한다. 공식 export→GUT와 원본 PERF는 고정된 참조 테스트 카메라로 평가한다. 데모의 주 결과는 테스트 RGB로 pose·focal·exposure를 맞춘 뒤 평가한다. 따라서 세 섹션의 수치를 하나의 공정한 방법 순위표로 해석하면 안 된다.

---

## 1. instance1 i3DGS는 논문 결과를 어느 정도 재현했는가

**판정: 공개 구현의 공식 17개 장면 벤치마크는 완주했고, 렌더링 품질은 대체로 논문과 비슷한 범위를 재현했다. 다만 논문 구현 자체와 실행 시간을 엄밀히 동일하게 재현했다고 보기는 어렵다.** 수집된 [queue_status.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/queue_status.json)은 `complete`, 실패 0개이며, [summary.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/summary.json)에서 입력 **12,449장**, 예상 테스트 **862장**, 생성 **862장**, 누락 **0장**이다. 각 장면의 metadata에 기록된 테스트 keyframe 수도 이 예상 개수와 일치한다. 이 수치는 원격에서 파일 존재를 검사한 [summarize.py](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/summarize.py)의 결과를 기준으로 한다.

공식 [평가 스크립트](https://github.com/graphdeco-inria/i3dgs/blob/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42/scripts/train_eval_all.py)의 17개 목록과 이번 실행 목록이 일치한다. 따라서 여기서 “full benchmark”는 해당 스크립트가 제공하는 Table 1·2 범위를 뜻한다. 논문 Table 3의 대형 장면, 무작위 shuffle, fine-tuning 및 ablation 결과까지 검증했다는 의미는 아니다.

### 1.1 비교 기준과 재현 조건

이번 계산에는 `summary.json`의 **`official_saved_image_metrics`**를 사용했다. 장면 안에서는 모든 예정 테스트 영상의 평균, 데이터셋 간 집계에서는 **장면별 평균의 단순 산술평균**이다. 영상 개수로 가중하지 않았고, 저장 전 메모리상 렌더의 평가값과 섞지 않았다. 저장된 영상 평가값은 소수점 4자리로 기록되므로 마지막 자리의 미세한 차이에는 반올림 영향이 있다.

평가 코드는 RGB `[0,1]` 입력, `fused_ssim(train=False)`, VGG LPIPS를 사용하고 LPIPS 호출에 별도 `normalize=True`를 주지 않는다. TUM은 GT의 검은 영역을 제외하는 mask를 적용하며, 누락 렌더는 검은 영상으로 채점한다. 이번 기록에는 누락이 없다. 이는 다른 구현의 표준화된 LPIPS 결과와 바로 섞어 비교하지 않고 **공식 평가 코드의 수치**로 읽어야 한다. [공식 saved-image evaluator](https://github.com/graphdeco-inria/i3dgs/blob/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42/scripts/train_eval_all.py)

| 항목 | instance1에서 확인한 조건 | 해석 |
|---|---|---|
| 코드 | `cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42` | 고정된 공개 버전 |
| 입력 | 공식 archive 영상, `downsampling=1`, 파일명 정렬 | 원본 archive가 제공하는 해상도를 유지; 카메라 원본 해상도라는 뜻은 아님 |
| 테스트 간격 | MipNeRF360·T&T·DB: 8, TUM: 30, StaticHikes: 10 | 공식 스크립트와 일치 |
| 최적화 | keyframe당 30회, hierarchy 사용, active keyframe 최대 250, fine-tuning 없음 | 공개 기본 설정 |
| 입력 순서 | 추가 shuffle 없음 | 순차·비순차 원래 capture 순서 평가 |
| pose 초기화 | COLMAP pose 초기화 사용 안 함 | native pose-free 경로 |
| 테스트 RGB | 카메라 추정·refinement에는 사용, Gaussian appearance 최적화에서 제외 | geometry 단계까지 완전히 분리한 holdout은 아님 |
| VPR와 패치 | 공개 MegaLoc + aggregator core FP32 호환 패치, backbone/projection FP16 유지 | 논문의 MixVPR 구성과 차이 있음 |

근거: [queue_status.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/queue_status.json), [실행 manifest 예시](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/records/MipNeRF360/bonsai/run_manifest.json), [actual_code.patch](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/actual_code.patch), [공식 기본 인자](https://github.com/graphdeco-inria/i3dgs/blob/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42/args.py). 공개 코드에도 라이선스 사유로 MixVPR를 MegaLoc으로 교체했다는 주석이 있으므로, 재현 대상은 **논문의 설계에 기반한 공개 배포판**으로 명시하는 것이 정확하다. [공식 VPR 코드](https://github.com/graphdeco-inria/i3dgs/blob/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42/scene/vpr_model.py)

17개 중 counter와 TUM `fr1_desk`는 같은 코드·환경·입력·holdout 조건을 확인한 이전 완료 실행을 재사용했다. counter의 `images_2`라는 폴더명은 공식 archive 영상과 해상도가 다르다는 뜻이 아니며, 240장 모두 이름과 이미지 bytes가 일치했다. [counter 재사용 근거](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/records/MipNeRF360/counter/reused_from.json), [TUM 재사용 근거](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/records/TUM/rgbd_dataset_freiburg1_desk/reused_from.json), [original_vs_official_inputs.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/original_vs_official_inputs.json)

### 1.2 데이터셋별 품질과 논문 대비 차이

아래의 `논문 → instance1 (Δ)`에서 **Δ = instance1 − 논문**이다. PSNR·SSIM은 양수, LPIPS는 음수가 개선 방향이다. 논문 기준은 각 표의 `Ours` 행이며 fine-tuning 결과를 사용하지 않았다. [논문 Table 1·2](https://arxiv.org/html/2607.14481v1)

| 비교 집합 | 장면 수 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| TUM (Table 1) | 3 | 24.77 → 25.5986 (+0.8286) | 0.853 → 0.8621 (+0.0091) | 0.205 → 0.1852 (-0.0198) |
| MipNeRF360 순차 3개 (Table 1) | 3 | 26.29 → 26.5475 (+0.2575) | 0.839 → 0.8349 (-0.0041) | 0.241 → 0.2257 (-0.0153) |
| StaticHikes (Table 1) | 3 | 22.12 → 22.1956 (+0.0756) | 0.696 → 0.6984 (+0.0024) | 0.289 → 0.2686 (-0.0204) |
| MipNeRF360 전체 7개† (Table 2) | 7 | 25.60 → 25.8549 (+0.2549) | 0.772 → 0.7767 (+0.0047) | 0.270 → 0.2489 (-0.0211) |
| Tanks and Temples (Table 2) | 2 | 21.42 → 21.9996 (+0.5796) | 0.774 → 0.7809 (+0.0069) | 0.252 → 0.2332 (-0.0188) |
| Deep Blending (Table 2) | 2 | 23.83 → 26.7629 (+2.9329) | 0.813 → 0.8476 (+0.0346) | 0.290 → 0.2956 (+0.0056) |

† **Table 2의 MipNeRF360 집계 범위에는 확인 한계가 있다.** 본문 §8.2 및 부록 Table 13의 “비순차 장면을 포함”한다는 설명을 근거로, 여기서는 순차 3개와 추가 비순차 4개를 합친 **7개 평균으로 해석**했다. 논문 표 자체에는 개별 장면의 집계 목록이 없으므로 이 매핑은 명시적인 추론이다. 로컬 `MipNeRF360U` **4개만의 평균은 25.3354 / 0.7331 / 0.2664**이며, 확인된 별도 논문 기준값은 없다. 만약 Table 2가 4개만 집계한 값이라면 차이는 각각 **−0.2647 / −0.0389 / −0.0036**가 되므로, 이 항목의 우열은 집계 범위 확인 전 확정하지 않는다. [논문 §8.2·부록 B.2](https://arxiv.org/html/2607.14481v1)

범위가 비교적 명확한 Table 1에서는 PSNR 차이가 **+0.0756∼+0.8286 dB**, SSIM 차이가 **−0.0041∼+0.0091**, LPIPS 차이가 **−0.0204∼−0.0153**이다. 이 정도의 관측값은 “논문에 가까운 품질을 얻었다”는 판단을 뒷받침한다. T&T도 PSNR +0.5796 dB, SSIM +0.0069, LPIPS −0.0188로 비슷한 범위를 보인다.

Deep Blending은 **PSNR +2.9329 dB**로 가장 큰 차이를 보이고 SSIM도 높지만, LPIPS는 **+0.0056**으로 오히려 나쁘다. 큰 PSNR 개선을 완전한 재현의 증거로 쓰면 안 된다. VPR 변경, 평가 구현, 장면별 pose·registration 차이 등의 영향 가능성이 있으나, 현재 기록만으로 원인을 분리할 수 없다. 장면별 논문 기준값과 반복 실행 분산도 확인되지 않아 통계적 동등성이나 개선을 주장할 수 없다.

### 1.3 실행 시간은 측정 경계를 구분해야 한다

논문 장비는 i9-13900K, RAM 128 GB, RTX 4090이며, 다른 장비에서의 시간은 Garden 실행으로 보정했다고 설명한다. instance1은 RTX 4090, PyTorch 2.7.1+cu128, CUDA 12.8, driver 590.48.01이다. GPU 종류는 같지만 점검한 기록에 instance1의 CPU·RAM 사양과 동일한 보정 결과는 없어 완전히 같은 환경으로 판단할 수 없다. [논문 §8.1](https://arxiv.org/html/2607.14481v1), [launch_provenance.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/launch_provenance.json), [summary.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/summary.json)

| 비교 집합 | 논문 시간 (초/장면) | native reconstruction 평균 (초) | native Δ | wrapper wall 평균 (초) |
|---|---:|---:|---:|---:|
| TUM | 82 | 63.87 | -18.13 (-22.1%) | 92.97 |
| MipNeRF360 순차 3개 | 77 | 82.61 | +5.61 (+7.3%) | 117.44 |
| StaticHikes | 134 | 130.77 | -3.23 (-2.4%) | 174.95 |
| MipNeRF360 전체 7개† | 88 | 80.72 | -7.28 (-8.3%) | 110.66 |
| Tanks and Temples | 97 | 70.08 | -26.92 (-27.8%) | 95.15 |
| Deep Blending | 107 | 75.13 | -31.87 (-29.8%) | 103.04 |

native 값은 공식 코드의 `metadata.time`으로, 입력 처리 루프가 끝난 뒤 **최종 optimization worker의 join 이전**에 측정된다. 명시적인 CUDA 완료 동기화도 없어 최종 결과가 준비되기까지의 엄밀한 지연으로 취급할 수 없다. wrapper wall은 import·모델 초기화/JIT·최종 worker drain·저장·native 평가를 포함하며, 별도 saved-image 평가 작업은 제외한다. 따라서 위 표는 논문과 실행의 시간 규모를 보여주는 참고이며, native 값으로 계산한 개선율을 최종 산출물 생성의 speedup으로 주장하지 않는다. [공식 타이머와 finalize 순서](https://github.com/graphdeco-inria/i3dgs/blob/cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42/train.py), [타이밍 정의](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/records/MipNeRF360/bonsai/run_manifest.json)

### 1.4 17개 장면 원시 집계

논문에서 17개 장면 각각의 PSNR·SSIM·LPIPS를 확인하지 못했으므로 아래는 **instance1의 관측값만** 제시한다. 위 집계표와 같은 saved-image 지표이며, 마지막 두 열은 초 단위이다. 근거: [summary.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node1/fullbenchmark/summary.json).

| 데이터셋 | 장면 | 입력 | 테스트 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | native 초 | wall 초 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MipNeRF360 | garden | 185 | 24 | 25.3579 | 0.7701 | 0.2113 | 64.73 | 84.79 |
| MipNeRF360 | bonsai | 292 | 37 | 27.8057 | 0.8808 | 0.2374 | 94.63 | 123.06 |
| MipNeRF360 | counter | 240 | 30 | 26.4790 | 0.8539 | 0.2284 | 88.46 | 144.49 |
| MipNeRF360U | bicycle | 194 | 25 | 22.5426 | 0.6082 | 0.3121 | 70.51 | 95.79 |
| MipNeRF360U | kitchen | 279 | 35 | 26.8209 | 0.8513 | 0.1855 | 85.16 | 113.05 |
| MipNeRF360U | room | 311 | 39 | 28.4726 | 0.8787 | 0.2359 | 115.67 | 144.93 |
| MipNeRF360U | stump | 125 | 16 | 23.5053 | 0.5941 | 0.3320 | 45.87 | 68.52 |
| tandt | train | 301 | 38 | 20.6148 | 0.7381 | 0.2685 | 80.87 | 106.74 |
| tandt | truck | 251 | 32 | 23.3845 | 0.8236 | 0.1979 | 59.28 | 83.56 |
| db | drjohnson | 263 | 33 | 25.8786 | 0.8287 | 0.3167 | 87.14 | 116.07 |
| db | playroom | 225 | 29 | 27.6471 | 0.8664 | 0.2746 | 63.11 | 90.02 |
| TUM | fr1_desk | 613 | 21 | 23.6090 | 0.8397 | 0.2228 | 38.87 | 59.92 |
| TUM | fr2_xyz | 3,669 | 123 | 28.6086 | 0.8940 | 0.1316 | 74.70 | 111.44 |
| TUM | fr3_long_office_household | 2,585 | 87 | 24.5781 | 0.8527 | 0.2011 | 78.04 | 107.56 |
| StaticHikes | forest1 | 1,195 | 120 | 18.9392 | 0.5750 | 0.3340 | 165.80 | 221.40 |
| StaticHikes | forest2 | 1,000 | 100 | 24.4208 | 0.7457 | 0.2636 | 103.47 | 145.71 |
| StaticHikes | university2 | 721 | 73 | 23.2267 | 0.7745 | 0.2083 | 123.04 | 157.75 |

이 결과를 후속 비교의 기준으로 사용할 때는 **“i3DGS 공개 MegaLoc 구현, native appearance holdout, 공식 saved-image evaluator, 17개 장면 완료”**로 표기한다. 논문과의 정확한 일치, 엄격한 train-only geometry 평가, 반복 실행의 안정성, 대형 장면 확장성, 최종 완료 시간의 우월성은 이 실행만으로 입증하지 않았다.

### 1.5 정성 결과: 실제 테스트 렌더

**왼쪽 GT, 오른쪽 i3DGS.** 다음 여섯 장면은 파일명순 테스트 목록의 중간 뷰다. i3DGS의 native 테스트 카메라 refinement를 거친 결과이며, 참조 카메라를 고정한 PERF 평가와 조건이 다르다.

![i3DGS MipNeRF360 테스트 비교](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/i3dgs_mip.png)

Garden에서는 탁자의 방사형 틈과 화병 윤곽이 비교적 잘 유지된다. Bonsai에서도 화분·꽃·배경의 큰 형태가 유지된다. Bicycle은 자전거 프레임과 벤치가 복원되지만, 바퀴살과 배경 잎의 세부는 GT보다 흐리다. 좋은 결과에서도 미세 질감 손실이 남는다는 예시다.

![i3DGS T&T·Deep Blending·StaticHikes 테스트 비교](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/i3dgs_other.png)

Train에서는 기관차 표면과 난간, 바퀴 주변이 넓게 번지고 세부가 손실된다. Playroom은 전체 배치를 유지하지만 바닥 알파벳 매트 일부에 번짐과 색의 혼합이 보인다. Forest1은 길과 수목 배치는 유지하되 작은 잎과 가지의 경계가 뭉개진다. 데이터셋 평균의 재현 여부와 개별 뷰의 국소 아티팩트는 별도로 봐야 한다.

![i3DGS TUM desk 테스트 비교](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/i3dgs_tum.png)

TUM `fr1_desk`의 저장된 중간 테스트뷰 `1305031462.791943`도 함께 제시한다. 이 비교는 TUM에 적용된 공식 평가·마스킹 조건을 따른 결과다. [선택·원본 경로 기록](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/quality_review/panel_manifest.json)

---

## 2. SOLV3R 공식 COLMAP export→3DGUT와 solv3r-demo 파이프라인의 기존 9장면 결과

**보관된 결과는 서로 다른 두 파이프라인이다.** 공식 export를 입력으로 사용하는 3DGUT는 9장면·246 test view에서 30,000 step을 완료했다. `filliptm/solv3r-demo` 재현 실험은 실제로 gsplat 1.5.3의 기본 rasterization을 사용했고, NVIDIA 3DGUT를 호출하지 않았다. 이 실험은 Kitchen의 OOM으로 8장면·211 test view만 완료했다. 따라서 현재 증거를 “두 GUT 변형의 9장면 우열”로 제시할 수 없다. [공식 GUT 집계](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/records/completed_summary.json), [demo 집계](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/records/summary.json).

### 2.1 공식 export의 의미와 비교 조건

공식 SOLV3R `export_colmap`은 예측된 카메라와 점들을 COLMAP 파일 형식으로 직렬화하는 함수다. 예측 K를 원본 이미지 크기로 조정하고, 예측 c2w의 역행렬을 quaternion·translation으로 기록하며, 예측 point cloud를 제한 개수로 추출해 빈 track과 함께 쓴다. 이 단계에서 COLMAP SfM이나 bundle adjustment를 실행하지 않는다. 본 실험의 adapter도 `BA=false`를 기록했고, text/binary COLMAP 구조를 만들어 GUT에 전달했다. 따라서 “COLMAP export”를 “COLMAP으로 카메라를 다시 보정한 결과”라고 해석하면 안 된다. [공식 export 고정 commit](https://github.com/ubc-vision/solv3r/blob/c3851d30fa5c8574352d6b2e1144b5b25143640d/demo/engine.py#L883-L934), [실험 export manifest](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/records/node1/exports/counter/manifest.json).

| 항목 | 공식 SOLV3R export→3DGUT | filliptm/solv3r-demo 재현 |
|---|---|---|
| 렌더러 | NVIDIA 3dgrut `apps/colmap_3dgut` | gsplat 1.5.3 native rasterization, `with_ut=false`, `with_eval3d=false` |
| geometry 입력 | train RGB만 joint offline 16 calls | test를 포함한 전체 RGB로 joint offline 16 calls |
| 초기 Gaussian | 공식 point filter, 300,000점 cap | native SOLV3R points initializer; train 이미지에서 색상·seed 추출, geometry는 test RGB의 간접 영향 포함 |
| 좌표계 | train camera center로 단일 Sim(3), 예측 카메라·점 함께 변환 | 예측 SOLV3R 좌표계; reference COLMAP pose/K 미사용 |
| train camera | 예측 pose/K 고정 | pose·focal·exposure를 Gaussian과 함께 최적화, 첫 train pose만 anchor |
| 주 test 평가 | reference COLMAP pose/K 고정, RGB fitting 없음 | test RGB로 pose·focal·exposure fitting 후 평가 |
| 보조 test 평가 | clipped PSNR | 원래 예측 SOLV3R test camera, fitting 없음 |
| 분할·크기 | 정렬된 등록 파일 index%8=0; 실내 images_2, 실외 images_4 | 동일 canonical split·이미지, 모든 test view 평가 |
| 완료 | 9/9, 246 views | 8/9, 211 views; Kitchen 실패 |

demo의 test fitting은 각 view별 상태를 유지하면서 초기 50 step, 7,500/15,000/22,500/final에 각각 20 step씩 누적 130 step 수행했다. Gaussian을 고정하고 test RGB와의 L1로 rotation 3개, translation 3개, log-focal 2개, RGB gain/bias 6개를 최적화한다. 최종 점수는 보정한 카메라와 노출에서 얻은 clipped RGB로 계산한다. 이는 일반적인 test RGB 비접근 NVS 평가와 구분해야 한다. 보조 fixed 결과도 geometry 추정에는 test RGB가 사용되었으며, reference camera 평가가 아니라 원래 예측 test camera 평가다. [demo manifest](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/records/node1/runs/counter/manifest.json), [native evaluate/train 소스](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/demo_reference/demo/server/splats.py:619).

원본 demo의 holdout offset 4를 canonical offset 0으로 바꾸고, 12-view 평가 cap을 제거했으며, 첫 train pose를 anchor로 고정한 headless harness다. “upstream 무수정 결과”보다는 이 변경을 명시한 재현으로 표기하는 것이 정확하다. High preset은 initializer를 결정하지 않으므로 본 실행의 `init=points`도 함께 명시해야 한다. 렌더러 판별은 소스의 `g.rasterization(..., packed=False)`와 gsplat 기본 인자를 대조했다. [demo 코드](https://github.com/filliptm/solv3r-demo/blob/3d4e770e3cc8d1eb712a3fa805782f0e39f2561d/demo/server/splats.py), [보관된 gsplat 기본 인자](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/gsplat_reference/rendering.py:32).

### 2.2 정량 결과

각 셀은 **PSNR↑ / SSIM↑ / LPIPS↓**이며 PSNR 단위는 dB다. 각 장면은 test-view 산술평균, 평균 행은 장면별 동일 가중 평균이다. 공식 GUT는 unclipped RGB의 torchmetrics PSNR·SSIM, clipped RGB의 VGG LPIPS를 사용했다. demo는 clipped RGB PSNR 및 zero-padding Gaussian 11×11 native SSIM을 사용했으므로 SSIM 구현도 다르다. 보조 torchmetrics SSIM은 원본 JSON에 별도로 보존되어 있다.

| 장면 (train/test) | 공식 export→GUT, reference test camera | demo, test fitting | demo, fixed inferred camera |
|---|---:|---:|---:|
| bicycle (169/25) | 17.503 / 0.2615 / 0.5473 | 21.452 / 0.5321 / 0.3418 | 16.838 / 0.2244 / 0.4428 |
| bonsai (255/37) | 20.298 / 0.6291 / 0.5284 | 29.358 / 0.8904 / 0.2648 | 18.934 / 0.5728 / 0.4245 |
| counter (210/30) | 19.449 / 0.6238 / 0.5219 | 27.542 / 0.8821 / 0.2577 | 16.632 / 0.5286 / 0.4845 |
| flowers (151/22) | 15.843 / 0.2011 / 0.5726 | 21.682 / 0.6137 / 0.3031 | 15.262 / 0.1998 / 0.4777 |
| garden (161/24) | 18.972 / 0.2917 / 0.4891 | 26.475 / 0.8267 / 0.1521 | 18.016 / 0.2576 / 0.3568 |
| kitchen (244/35) | 19.983 / 0.4891 / 0.5172 | 미완료: OOM | — |
| room (272/39) | 20.960 / 0.7149 / 0.5197 | 28.576 / 0.8736 / 0.3430 | 16.289 / 0.6005 / 0.5231 |
| stump (109/16) | 18.912 / 0.2598 / 0.5524 | 26.035 / 0.7328 / 0.2538 | 18.319 / 0.2453 / 0.4599 |
| treehill (123/18) | 18.026 / 0.3020 / 0.5828 | 22.823 / 0.5953 / 0.3383 | 17.922 / 0.2881 / 0.4682 |
| 9장면 평균 | 18.883 / 0.4192 / 0.5368 | 산출 불가 | 산출 불가 |
| 공통 완료 8장면 평균 | 18.745 / 0.4105 / 0.5393 | 25.493 / 0.7433 / 0.2818 | 17.276 / 0.3646 / 0.4547 |

공통 8장면의 demo fitting PSNR은 25.4928 dB, fixed inferred-camera PSNR은 17.2765 dB다. 이 차이는 같은 최종 Gaussian에서 test-time camera/exposure fitting에 민감하다는 증거다. 공식 GUT와 demo 사이 차이는 geometry 입력, train/test camera 보정, renderer, 초기화·증식·손실, metric 구현이 함께 달라 생기므로 특정 요소의 우수성으로 분해할 수 없다. 공식 GUT의 8장면 평균은 보관된 scene mean을 Kitchen 제외 후 다시 평균한 값이다.

이번 기록 검증에서는 공식 9개 benchmark SHA256이 완료 집계와 일치했고, 모든 per-view metric 평균을 재계산했다. demo 완료 8장면은 동일한 canonical test 파일명을 포함하고, primary/fixed 평균이 per-view 값과 일치한다. [전체 값·검증 결과](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/report_gut_demo_evidence.json).

### 2.3 시간과 완료 상태

아래 값은 모두 초다. geometry는 모델 로드를 제외한 SOLV3R inference다. GUT loop는 image input/logging을 포함하지만 import/JIT/init·저장·평가를 제외한다. demo train 역시 평가 시간을 제외한 train 함수의 elapsed time이며 input/logging·optimizer·MCMC를 포함한다. demo aligned scoring은 초기·중간·최종의 누적 test alignment 및 scoring 시간이다. kernel-only 측정이 아니다.

| 장면 | GUT geometry | GUT loop | GUT 평가 | demo geometry | demo train | demo aligned 평가 |
|---|---:|---:|---:|---:|---:|---:|
| bicycle | 18.68 | 1063.40† | 2.39 | 20.69 | 1157.21 | 56.46 |
| bonsai | 31.38 | 720.15 | 4.75 | 38.45 | 1518.03 | 119.45 |
| counter | 24.05 | 697.42 | 3.87 | 27.76 | 1649.28 | 117.82 |
| flowers | 16.77 | 933.01 | 2.17 | 17.16 | 1169.25 | 51.68 |
| garden | 14.73 | 898.03† | 1.91 | 16.03 | 1137.66 | 56.63 |
| kitchen | 35.12 | 914.48† | 8.09 | — | 미완료 | — |
| room | 34.86 | 697.26† | 4.83 | 40.95 | 1628.64 | 151.33 |
| stump | 8.93 | 1109.31 | 1.31 | 9.70 | 1048.94 | 30.66 |
| treehill | 10.56 | 985.79 | 1.49 | 11.15 | 1082.29 | 37.37 |

† Garden·Room·Kitchen·Bicycle의 GUT run은 다른 checkpoint 진단이 GPU/CPU를 공유했다. 알려진 동시 실행이 없는 장면도 완전한 runtime audit을 뜻하지 않으며, 이 표로 clean speedup을 계산하지 않는다. 모델 로드·preprocessing·초기화·저장·평가·process wall은 장면별 benchmark/manifest에서 별도 확인할 수 있다. 특히 GUT model_load의 첫 weight download와 demo의 이미 캐시된 weight load는 같은 조건이 아니다. [시간 간섭 기록](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/records/diagnostic_timing_interference.json).

완료 8장면의 demo train 합은 10391.30초, aligned scoring 합은 621.40초, 기록된 total 합은 11263.45초다. 이는 장면별 작업시간 합이며 3개 node의 병렬 elapsed wall time이 아니다. 실패한 Kitchen 재시도 비용도 포함하지 않는다.

Kitchen은 native High 30k·3.3M cap·1558×1039 해상도에서 tile intersection 할당 OOM을 반복했다. buffer 해제, exact uint8 CPU image cache, 평가용 미사용 info 해제 등 계산을 보존하는 메모리 대응을 했지만 최종 benchmark는 없다. 마지막 native retry는 18,000 step까지 로그가 남았고 18,001–18,025 사이 training render에서 8.25 GiB 요청, 여유 7.38 GiB로 실패했다. 15k의 35-view 중간 평가 PSNR 13.1185 dB는 존재하지만 30k 완료 결과로 넣지 않는다. [마지막 native retry](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/records/node3/records/retry_kitchen_eval_info_release.json).

### 2.4 Kitchen noise ablation은 별도 진단

검증된 ABBA 실험은 공통 native 1,000-step 상태에서 분기한 뒤 3,000 step까지만 실행했다. A1/A2는 모든 step에 native position noise를 적용하고, B1/B2는 refinement가 없는 step의 noise만 억제하되 random draw를 유지했다. 후속 2,000 step 중 A는 noise 2,000회, B는 refinement step 20회만 적용했다. 여기서 “non-refinement”는 MCMC 증식·재배치 일정에 관한 말이며 카메라 refinement를 끈 것이 아니다.

| 조건 | 3,000-step 선택 train 3-view PSNR 범위 | photometric loss 범위 | dead Gaussian 비율 |
|---|---:|---:|---:|
| Native A1/A2 | 11.4392–13.3206 | 0.252974–0.303907 | 78.64–79.70% |
| Non-refinement noise 억제 B1/B2 | 18.5361–18.7439 | 0.171451–0.174326 | 4.85–5.41% |

두 조건 모두 3.3M Gaussian이며 세 선택 train view에서 기록된 두 지표의 범위가 분리되었다. 다만 단일 공통 prefix·조건당 두 continuation의 범위는 신뢰구간이 아니다. 각 branch의 현재 camera/exposure를 사용했고 test 성능, 30k 품질, 9장면 평균, OOM 해결을 입증하지 않는다. 앞선 단순 pair 실험은 shared-step dead-count 불일치로 validation_failed였으므로 위 ABBA 진단과 합쳐 쓰지 않는다. [검증된 ABBA 분석](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/records/node3/records/diagnostic_kitchen_noise_repeats/analysis.json), [실패한 pair 분석](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_demo_mip360_261204/records/node3/records/diagnostic_kitchen_noise_pair/analysis.json).

### 2.5 사용 가능한 정성 자료와 해석

기존 공식 export→GUT 진단에는 Counter·Stump·Flowers별 train_contact.jpg, test_contact.jpg, pose_fit/contact.jpg가 있다. 이는 benchmark 전체 결과를 대표하도록 새로 선별한 이미지가 아니라, 당시 저장한 선택 view 진단이다. 특히 pose_fit 패널은 동일 GT filename의 reference-camera 렌더와 test RGB로 pose만 보정한 렌더를 비교하므로 정합 오차의 영향을 보여주기 좋다. 정량 본표에는 해당 보정 결과를 포함하지 않는다.

| 자료 | 동일 view 구성 | 관찰·용도 |
|---|---|---|
| [Counter pose-fit contact](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/diagnostics/counter/pose_fit/contact.jpg) | DSCF5961 / DSCF5921 / DSCF6025 | GT–original camera–pose-fit. 경계 위치는 개선되지만 용기·식물·상판의 뭉개짐이 남음 |
| [Stump pose-fit contact](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/diagnostics/stump/pose_fit/contact.jpg) | _DSC9213 / _DSC9253 / _DSC9277 | GT–original camera–pose-fit. 바닥·잎의 세부 손실 및 시점 불일치 진단 |
| [Flowers pose-fit contact](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/diagnostics/flowers/pose_fit/contact.jpg) | _DSC9072 / _DSC9104 / _DSC9120 | GT–original camera–pose-fit. 풀의 늘어짐·잎 경계 뭉개짐 잔존 |

Counter pose-fit 패널을 이번에 직접 확인했다. 선택 3-view 평균은 19.5815→23.6330 dB이며, 구조적 blur가 남기 때문에 낮은 점수 전체를 camera mismatch 하나로 돌릴 수 없다. Stump와 Flowers의 당시 진단 기록도 동일한 제한을 명시한다. [진단 집계·관찰](/home/jinsu/Documents/Github/논문/research_resume_260918/solv3r_gut_mip360_261204/diagnostics/diagnostic_summary.json).

반면 native demo의 이 9장면 시도는 JSON/JSONL만 저장하고 RGB·depth·Gaussian checkpoint를 저장하지 않는 protocol이었다. 보관된 demo/docs의 JPG 3장은 upstream 설명용으로, 이 실험의 test render가 아니다. 따라서 현재 로컬 자료만으로 **공식 GUT 대 native demo의 동일 GT·동일 view 새 정성 패널은 구성할 수 없다.** 저장된 GUT 진단을 사용하고 demo 정성 칸은 “원본 render 미보존”으로 표기해야 한다. 별도 `streaming_controls_261207/quality_review`의 Counter PNG는 후속 다른 실험이므로 기존 demo 9장면 결과로 대체하지 않는다.

본 절은 기존 소스·manifest·benchmark·진단 이미지만 점검했다. 새로운 학습이나 모델·데이터 다운로드는 실행하지 않았다.

### 2.6 정성 결과: GUT의 카메라 fitting 전후

아래는 **왼쪽 GT / 가운데 고정 참조 카메라 / 오른쪽 동일 모델의 test pose fitting**이다. 오른쪽은 테스트 RGB를 사용한 사후 진단이며, §2.2의 주 벤치마크에 합산하지 않았다. 각 행의 수치는 해당 선택 뷰의 PSNR이다.

![GUT Counter pose fitting 진단](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/gut_counter_pose_fit.jpg)

Counter에서는 카메라 fitting으로 쟁반·계란 상자·과일 그릇의 위치 정합이 개선되지만, 식물·포장지 글자·상판 무늬의 흐림이 남는다. 선택 3뷰 평균은 **19.5815 → 23.6330 dB**다. 따라서 카메라 불일치가 점수 하락에 기여하지만, 화면의 모든 흐림이 사후 pose 수정만으로 사라지는 것은 아니다.

![GUT Stump pose fitting 진단](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/gut_stump_pose_fit.jpg)

![GUT Flowers pose fitting 진단](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/gut_flowers_pose_fit.jpg)

Stump는 그루터기의 큰 형태를 유지하지만, 나무껍질과 지면의 작은 잎이 뭉개지고 길게 늘어진 무늬가 남는다. Flowers는 전경 잔디가 큰 선·삼각형 모양으로 퍼지며, 카메라 pose를 맞춘 뒤에도 이 현상이 사라지지 않는다. 이는 선택 뷰에서 카메라 정합과 별도로 재구성 세부의 문제가 남는다는 관찰이다.

이 그림은 당시 선택한 일부 테스트뷰이므로 전체 분포를 대표하는 표본으로 간주하지 않는다. **데모 8개 완료 실행은 원본 렌더 이미지를 보존하지 않아, 데모의 실제 정성 결과는 추가하지 못했다.** 위 GUT 그림을 데모 결과로 대체하지 않는다.

---

## 3. SOLV3R → PERF-GS: instance 2 결과와 카메라 진단

현재 확인된 결과는 **4개 장면 × Quality/UltraFast의 원본 8개 실행**과 **Quality 기반 추가 진단 8개 실행**이다. Counter는 앞서 완료된 원본 결과를 유지했고, Garden·Bicycle·Bonsai의 6개 실행은 PERF 전용 후속 요약에서 완료를 확인했다. 오래된 `comparison_summary.json` 전체 상태는 `partial`이지만, 이를 후속 6개 실행의 미완료로 해석하면 안 된다. 이 절은 PERF-GS만 다룬다. [Counter 원본 요약](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node2/remote_records/comparison_summary.json), [후속 6개 완료 요약](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node2/remote_records/perf_only/summary.json)

### 3.1 비교 조건과 원본 결과

SOLV3R는 학습 영상 전체를 offline으로 공동 추론해 카메라와 초기 점 300,000개를 만들었다. 이름순 정렬의 8번째마다 test로 분리했으며, SOLV3R 추론에는 heldout RGB를 사용하지 않았다. 학습 카메라 중심만 이용한 단일 전역 Sim(3)로 참조 좌표계에 정렬하고, **test는 원본 COLMAP의 pose와 K를 고정**했다. Test pose·노출 fitting은 없다. 따라서 이 결과는 완전히 참조 정보가 없는 최종 서비스 조건이 아니라, 학습 중심 기반 gauge 정렬을 허용한 고정 참조 카메라 평가이다. PERF의 native Quality 3,500 iteration / UltraFast 3,000 iteration, seed 42를 사용했고 추가 stereo 초기화와 자동 lens fitting은 껐다.

아래 PSNR·SSIM·LPIPS는 전체 heldout view의 common RGB8 지표 산술평균이다. LPIPS는 **VGG v0.1 legacy RGB [0,1]** 입력 관례이므로 표준 [-1,1] 입력의 논문 수치와 직접 섞지 않는다. 학습 GPU 기록은 RTX 4090/Vulkan이며, 반복 seed 실험은 없다.

| 장면 (train/test; 평가 해상도) | 설정 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 학습 active (s) | 최종 Gaussian |
|---|---|---:|---:|---:|---:|---:|
| Counter (210/30; 1558×1038) | Quality · 3,500 | 19.7352 | 0.6325 | 0.4780 | 27.57 | 948,376 |
| Counter (210/30; 1558×1038) | UltraFast · 3,000 | 19.8163 | 0.6386 | 0.4856 | 15.06 | 1,077,900 |
| Garden (161/24; 1297×840) | Quality · 3,500 | 19.6249 | 0.3208 | 0.4714 | 22.98 | 1,868,271 |
| Garden (161/24; 1297×840) | UltraFast · 3,000 | 19.8865 | 0.3396 | 0.5224 | 9.74 | 1,187,052 |
| Bicycle (169/25; 1237×822) | Quality · 3,500 | 18.2284 | 0.2961 | 0.5537 | 18.28 | 1,988,190 |
| Bicycle (169/25; 1237×822) | UltraFast · 3,000 | 18.5995 | 0.3197 | 0.6075 | 7.99 | 1,186,724 |
| Bonsai (255/37; 1559×1039) | Quality · 3,500 | 20.6282 | 0.6390 | 0.4712 | 22.32 | 1,166,699 |
| Bonsai (255/37; 1559×1039) | UltraFast · 3,000 | 20.7092 | 0.6450 | 0.4834 | 11.41 | 1,005,346 |

UltraFast는 네 장면 모두 학습 active 시간이 더 짧고 PSNR·SSIM은 약간 높았지만, LPIPS는 Quality가 모두 낮았다. 따라서 preset 이름만으로 한 설정을 일괄적인 화질 우위로 정할 수 없다. 낮은 고정 참조 test 화질이 공통으로 남아 있으며, 뒤의 카메라 진단은 그 원인을 좁히기 위한 실험이다. 원본 수치는 각 장면의 [common_metrics.json 및 run_report.json](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node2/remote_records/results)에 보존되어 있다.

### 3.2 학습 시간과 SOLV3R 전처리 시간을 구분

학습 active는 초기화·최종 저장·평가를 제외한 동기화된 최적화 루프 시간이다. 아래 backend는 wrapper 진입부터 학습 종료까지이며 import/setup/초기화와 후처리 일부를 포함하되 입력 검증·모델 저장·평가는 제외한다. 각 셀의 Q/U는 Quality/UltraFast 순서이고 모든 시간 단위는 초이다.

| 장면 | SOLV 추론 | 기타 전처리 | 모델 load | 입력 freeze | Backend Q/U | 단계 합계 Q/U (load 포함) |
|---|---:|---:|---:|---:|---:|---:|
| Counter | 23.22 | 10.23 | 5.40 | 52.36 | 38.04 / 25.65 | 129.25 / 116.86 |
| Garden | 14.13 | 8.35 | 1.22 | 30.65 | 30.13 / 17.57 | 84.48 / 71.92 |
| Bicycle | 15.37 | 8.80 | 1.22 | 27.68 | 25.77 / 16.07 | 78.84 / 69.13 |
| Bonsai | 31.11 | 12.05 | 1.24 | 62.45 | 34.14 / 23.18 | 140.99 / 130.03 |

기타 전처리는 메타데이터·가중치 hash·점 필터링·전역 정렬·export 등을 포함한다. 전처리와 freeze는 장면마다 한 번 수행해 두 preset이 공유했다. 단계 합계는 독립적으로 측정한 항목의 합이며, 연속 streaming의 sensor-to-display 지연이나 전체 작업 wall time이 아니다. 데이터/환경 준비, 프로세스 사이 공백, 최종 PLY·영상 저장과 평가 시간은 포함하지 않는다. 모델 load 안에 발생할 수 있는 다운로드는 별도 계측되지 않았다.

**렌더링 FPS는 아직 보고할 수 없다.** 원본 8개 `run_report.json` 모두 `render.frames=0`, `fps=null`, `ms_per_frame=null`이다. 학습 중 render/loss/backward를 포함한 iteration 처리율을 추론 렌더 FPS로 대체하지 않는다.

### 3.3 Quality 8개 추가 진단: oracle 카메라 교체와 SOLV3R 복호화 변경

추가 진단 8개는 모두 완료되었고, 동일 seed·Quality 3,500 iteration·초기 점 개수·GT hash·test 이름·학습 진단 12개 view를 검증했다. 기준은 각 장면의 위 Quality 결과이며, 아래 ΔPSNR은 기준 대비 test 변화이다. `Train12`는 같은 학습 카메라 12개의 reconstruction PSNR로, heldout NVS 점수와 구별한다. [8개 진단과 검증 원본](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node2/quality_diagnostics/records/diagnostic_summary.json)

| 장면 | 변경한 입력 | Test PSNR ↑ | ΔPSNR | SSIM ↑ | LPIPS ↓ | Train12 PSNR |
|---|---|---:|---:|---:|---:|---:|
| Garden | 참조 train pose만 (oracle) | 19.3602 | -0.2647 | 0.3185 | 0.3557 | 25.1649 |
| Garden | 참조 train K만 (oracle) | 20.3947 | +0.7697 | 0.3663 | 0.4518 | 22.1162 |
| Garden | 참조 train pose+K (oracle) | 27.1845 | +7.5595 | 0.8607 | 0.1192 | 29.3920 |
| Garden | pose head + ray points 재실행 | 19.6312 | +0.0062 | 0.3209 | 0.4714 | 22.1963 |
| Garden | 공식 ray camera fit + ray points | 19.2292 | -0.3958 | 0.3020 | 0.4157 | 23.8871 |
| Garden | pose head + depth 역투영 | 19.6267 | +0.0018 | 0.3206 | 0.4718 | 22.1952 |
| Bicycle | 참조 train pose+K (oracle) | 25.2049 | +6.9765 | 0.7677 | 0.2178 | 25.3533 |
| Bonsai | 참조 train pose+K (oracle) | 31.0480 | +10.4198 | 0.9381 | 0.1989 | 31.9355 |

**참조 pose+K 교체는 oracle 민감도 진단이다.** 학습 카메라를 알려진 참조 pose/K로 바꿨으며, 원래 정렬된 SOLV3R 점과 영상은 byte-for-byte 유지하고 test 카메라·GT도 그대로 두었다. 이것은 학습 영상만으로 pose와 K를 추정·최적화하는 train-only joint BA를 수행한 결과가 아니다. 따라서 27.1845 / 25.2049 / 31.0480 dB를 현재의 참조 없는 SOLV3R→PERF 성능으로 쓰지 않는다.

그 조건에서도 Garden은 **+7.5595 dB (24/24 test 개선)**, Bicycle은 **+6.9765 dB (25/25)**, Bonsai는 **+10.4198 dB (37/37)**를 얻었다. Train12도 각각 22.1984→29.3920, 20.0347→25.3533, 23.0972→31.9355 dB로 상승했다. 기존 점 초기화를 유지한 상태에서 큰 품질 회복이 가능하므로, 학습 카메라의 pose/K와 좌표 일관성이 중요한 병목 후보라는 근거가 된다. 단독 원인을 모두 입증하거나 실제 보정 알고리즘의 성공을 증명한 것은 아니다.

Garden에서는 pose만 교체하면 test PSNR이 −0.2647 dB이고 8/24 view만 개선되지만 Train12는 +2.9665 dB이다. K만 교체하면 test +0.7697 dB, Train12 −0.0822 dB이다. pose+K 동시 교체의 +7.5595 dB는 각 단독 효과의 단순 합으로 설명되지 않는다. pose 또는 focal 한 항목만 문제라고 단정하기보다 두 카메라 요소의 결합된 일관성을 확인해야 한다.

카메라 교체는 native scene extent도 바꿀 수 있다. pose+K 진단의 기준 대비 extent 비율은 Garden 1.000000008, Bicycle 1.014145254, Bonsai 0.994397910이다. 위치 learning rate 및 일부 densify/prune 임계값은 extent에 연동되므로, 특히 Bicycle의 +1.4145%와 Bonsai의 −0.5602% 변화가 완전히 통제된 순수 카메라 효과라고 주장하면 안 된다. 점 좌표로 결정되는 kNN 초기 scale은 유지되었다. Garden의 extent는 수치 정밀도 수준으로 같아 해당 설명의 영향이 훨씬 작지만, 독립 반복실험은 없다.

### 3.4 공식 ray camera와 pose/depth 경로가 알려준 것

Garden의 `pose_ray`는 원래의 공식 pose head 카메라와 ray world points 경로를 재실행한 대조군이다. 원본과 카메라가 정확히 같고 점 XYZ/RGB/id도 동일한 것이 확인되었지만 test 변화는 +0.0062 dB였다. `pose_depth`는 같은 pose head 카메라로 depth를 역투영한 점을 사용하며 +0.0018 dB였다. 둘 다 단일 seed의 미세한 차이여서 실질적 개선 근거로 삼기 어렵다.

`ray_ray`는 **SOLV3R 공식 ray-fit 카메라와 ray world points**를 사용하는 경로이며, 참조 pose/K를 넣는 oracle 진단과 다르다. Train12는 +1.6888 dB로 높아졌지만 고정 참조 test는 −0.3958 dB, SSIM도 낮아졌고 LPIPS만 개선되었다. 따라서 현재 이 변경을 전체 화질 개선으로 채택할 근거는 없다.

세 새 variant는 동일한 source pixel 300,000개와 RGB를 공유했다. 자기 source pixel에 대한 full-resolution 재투영 RMSE는 `pose_ray` 6.9918 px, `ray_ray` 4.3626 px, `pose_depth` 0.000071 px였다. 수치상 자기 재투영 일관성을 개선해도 test NVS가 함께 개선되지 않았으므로, 이를 실제 다중시점 기하 정확도의 증거로 바꾸어 해석하지 않는다. 새 variant 사이의 source-pixel 대응은 저장되었지만, 원본 export는 그 ID를 보존하지 않아 원본과의 source-pixel provenance까지 입증한 것은 아니다. [frontend 입력·재투영 감사](/home/jinsu/Documents/Github/논문/research_resume_260918/streaming_controls_261207/node2/quality_diagnostics/records/frontend_input_audit.json)


### 3.5 정성 결과: 원본 PERF와 학습 카메라 교체 진단

각 그림의 열은 **GT → 원본 Quality → 원본 UltraFast → 참조 train pose+K를 넣은 Quality** 순서다. 네 열은 같은 테스트뷰·고정 참조 test 카메라를 사용한다. 상단은 전체뷰, 하단은 모든 방법에 동일하게 적용한 중앙 50% 영역이다. 표시된 PSNR은 crop 점수가 아닌 **해당 전체 테스트뷰 점수**다.

마지막 열은 기존 SOLV3R 초기 점을 유지하고 **학습 카메라를 참조값으로 교체한 oracle 진단**이다. 현재 구현된 참조 없는 보정 알고리즘의 결과가 아니다.

![Garden PERF 원본과 카메라 교체 진단](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/perf_garden.png)

**Garden — `DSC08052.JPG`.** 원본 Q/UF에서는 탁자 가장자리와 판자 사이 틈이 넓어지거나 겹쳐 보이고, 화병 주변도 흐리다. 참조 train pose+K를 사용하면 판자 경계와 화병 윤곽이 선명해진다. 같은 뷰의 Quality PSNR은 **19.91 → 27.15 dB**다.

![Bicycle PERF 원본과 카메라 교체 진단](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/perf_bicycle.png)

**Bicycle — `_DSC8776.JPG`.** 원본 Q/UF에서는 자전거 프레임이 두껍게 퍼지고, 벤치 가로대와 바퀴살이 겹쳐 보인다. 학습 카메라 교체 후 프레임·벤치의 위치와 얇은 윤곽이 크게 회복된다. 같은 뷰 Quality PSNR은 **17.81 → 26.23 dB**다.

![Bonsai PERF 원본과 카메라 교체 진단](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/perf_bonsai.png)

**Bonsai — `DSCF5709.JPG`.** 원본 Q/UF에서는 꽃과 가지, 화분 가장자리, 배경 물체가 넓게 번진다. 학습 카메라 교체 후 꽃·화분·받침대의 경계가 분리되고 천의 질감도 더 뚜렷해진다. 같은 뷰 Quality PSNR은 **19.94 → 30.88 dB**다.

세 장면의 공통 현상은 단순한 색 오차보다 **윤곽의 중첩, 얇은 구조의 두꺼워짐, 질감의 번짐**이다. 이를 카메라 오차의 고유한 증상이라고 단정할 수는 없지만, 같은 초기 점·같은 테스트 카메라에서 학습 pose+K 교체로 함께 완화된다는 점은 학습 카메라 일관성 문제를 뒷받침한다.

### 3.6 현재 도달한 결론과 다음 검증

1. **i3DGS는 실용적인 대조군을 확보했다.** 공개 배포판의 공식 17장면 실행을 완료했으며, 주요 데이터셋에서 논문에 가까운 품질을 얻었다. 다만 테스트 카메라 접근과 시간 측정 범위는 맞춰 비교해야 한다.
2. **SOLV3R 출력을 빠른 GS에 그대로 연결하는 것만으로는 현재 품질이 충분하지 않다.** PERF로 학습시간을 줄여도 고정 참조 test 카메라에서의 흐림이 남는다. 현재 결과는 모든 영상을 먼저 처리한 offline 파이프라인이며, 실시간 스트리밍 end-to-end가 완성된 것은 아니다.
3. **우선 검증할 것은 train-only pose·K 공동 보정이다.** 참조값 교체 실험은 개선 가능성을 보여주지만 해결책 자체를 구현한 결과는 아니다. 실제 보정은 참조 train pose/K와 test RGB를 쓰지 않고 수행한 뒤, 고정 test 카메라 평가와 native 카메라 평가를 구분해 확인해야 한다.

정성 그림의 선택·원본·해시·표시 연산은 [figure_manifest.json](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/figure_manifest.json)에 기록했다. 상세 정량 근거는 [i3DGS 검증](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/report_i3dgs_evidence.json), [GUT·데모 검증](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/report_gut_demo_evidence.json), [PERF 검증](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/report_perf_evidence.json)에 보관했다.


### 3.7 같은 데이터에서 COLMAP 입력과 SOLV3R 입력은 어떻게 다른가

여기서 **COLMAP 입력**은 데이터셋이 제공한 SfM 카메라·초기점을 뜻한다. §2의 **SOLV3R → COLMAP 형식 내보내기**는 SOLV 추정값을 파일 형식만 바꾼 것이므로, COLMAP으로 카메라를 다시 최적화한 결과와 구분한다.

**기존 4개 씬은 116개 테스트뷰의 이름·해상도·RGB 해시가 모두 같고, 고정 test pose·K도 원본 COLMAP과 일치한다.** 따라서 아래 차이는 다른 사진으로 평가해서 발생한 차이가 아니다. 다만 기존 COLMAP 실행과 SOLV3R 실행 사이에 초기화 옵션 차이가 있어, 우선 입력 파이프라인 전체의 참고 비교로 제시한다.

각 셀은 PSNR / SSIM / LPIPS이다. 모두 PERF Quality 3,500 iteration·seed 42다.

| 씬 | 기존 COLMAP → PERF | SOLV3R → PERF | PSNR 차이: SOLV−COLMAP | 같은 SOLV 점 + COLMAP 학습 pose·K |
|---|---:|---:|---:|---:|
| Counter | 28.7583 / 0.9084 / 0.1925 | 19.7352 / 0.6325 / 0.4780 | −9.0232 dB | 미실행 |
| Garden | 27.8132 / 0.8693 / 0.1110 | 19.6249 / 0.3208 / 0.4714 | −8.1882 dB | 27.1845 / 0.8607 / 0.1192 |
| Bicycle | 25.6220 / 0.7825 / 0.2001 | 18.2284 / 0.2961 / 0.5537 | −7.3935 dB | 25.2049 / 0.7677 / 0.2178 |
| Bonsai | 31.6166 / 0.9409 / 0.1901 | 20.6282 / 0.6390 / 0.4712 | −10.9885 dB | 31.0480 / 0.9381 / 0.1989 |

기존 COLMAP 실행은 stereo 초기화·자동 lens/vignetting 옵션이 켜져 있고, SOLV 및 oracle은 둘 다 꺼져 있다. 자동 lens 옵션은 여기서 초점거리 BA가 아닌 광도 보정이다. 또한 초기 점의 위치·수·track이 다르다. **위 PSNR 차이를 전부 카메라 오차의 효과로 계산하면 안 된다.** 이를 확인하기 위해 2번 인스턴스에서 같은 PERF 옵션으로 COLMAP 입력을 재실행했고, 완료된 직접 비교를 아래에 추가했다.

<!-- matched-benchmark-start -->
**추가 검증: 같은 PERF 옵션으로 맞춘 11개 씬의 직접 비교.** 인스턴스 2의 Mip-NeRF360 + U·T&T·Deep Blending에서 11개 씬 × 2개 입력 경로 × 2개 프리셋, **44개 결과가 완료**되었다. 기존 SOLV 4개 씬·8개 결과는 검증 후 재사용했다. 두 경로 모두 stereo 초기화·자동 lens 보정을 끄고 동일한 RGB·분할·test pose/K·seed·프리셋을 적용했다. Quality는 3,500 iteration, UltraFast는 3,000 iteration이다. 초기점은 각 frontend의 출력이므로 카메라만의 효과를 분리한 표는 아니다.

| 씬 | 프리셋 | COLMAP: PSNR / SSIM / LPIPS | SOLV3R: PSNR / SSIM / LPIPS | ΔPSNR |
|---|---|---:|---:|---:|
| Garden | Quality | 27.3892 / 0.8635 / 0.1169 | 19.6249 / 0.3208 / 0.4714 | -7.7643 dB |
| Garden | UltraFast | 26.5214 / 0.8238 / 0.1832 | 19.8865 / 0.3396 / 0.5224 | -6.6349 dB |
| Bonsai | Quality | 31.2981 / 0.9404 / 0.1952 | 20.6282 / 0.6390 / 0.4712 | -10.6699 dB |
| Bonsai | UltraFast | 30.4203 / 0.9326 / 0.2125 | 20.7092 / 0.6450 / 0.4834 | -9.7111 dB |
| Counter | Quality | 28.5731 / 0.9061 / 0.1973 | 19.7352 / 0.6325 / 0.4780 | -8.8379 dB |
| Counter | UltraFast | 27.9107 / 0.8943 / 0.2166 | 19.8163 / 0.6386 / 0.4856 | -8.0944 dB |
| Bicycle | Quality | 25.3366 / 0.7728 / 0.2099 | 18.2284 / 0.2961 / 0.5537 | -7.1081 dB |
| Bicycle | UltraFast | 24.3036 / 0.6855 / 0.3246 | 18.5995 / 0.3197 / 0.6075 | -5.7040 dB |
| Kitchen | Quality | 31.2961 / 0.9277 / 0.1277 | 20.5829 / 0.5099 / 0.5010 | -10.7131 dB |
| Kitchen | UltraFast | 30.3560 / 0.9184 / 0.1410 | 20.7029 / 0.5145 / 0.5163 | -9.6531 dB |
| Room | Quality | 31.3666 / 0.9234 / 0.2045 | 21.3819 / 0.7219 / 0.4550 | -9.9847 dB |
| Room | UltraFast | 30.7273 / 0.9125 / 0.2278 | 21.3891 / 0.7248 / 0.4630 | -9.3382 dB |
| Stump | Quality | 27.0557 / 0.7975 / 0.1959 | 19.5381 / 0.2972 / 0.5137 | -7.5177 dB |
| Stump | UltraFast | 26.4074 / 0.7562 / 0.2627 | 19.9339 / 0.3323 / 0.5405 | -6.4736 dB |
| Train | Quality | 21.0476 / 0.7906 / 0.2388 | 15.9578 / 0.4679 / 0.5279 | -5.0899 dB |
| Train | UltraFast | 20.6192 / 0.7636 / 0.2739 | 16.1097 / 0.4789 / 0.5406 | -4.5095 dB |
| Truck | Quality | 25.5321 / 0.8864 / 0.1343 | 19.1707 / 0.5843 / 0.4036 | -6.3614 dB |
| Truck | UltraFast | 25.0808 / 0.8697 / 0.1745 | 19.2364 / 0.5928 / 0.4306 | -5.8444 dB |
| DrJohnson | Quality | 29.5563 / 0.9077 / 0.2524 | 21.1975 / 0.7196 / 0.4719 | -8.3588 dB |
| DrJohnson | UltraFast | 29.1554 / 0.8985 / 0.2809 | 21.5357 / 0.7363 / 0.4777 | -7.6197 dB |
| Playroom | Quality | 30.4910 / 0.9144 / 0.2423 | 21.6565 / 0.7680 / 0.4474 | -8.8345 dB |
| Playroom | UltraFast | 30.2620 / 0.9098 / 0.2650 | 21.9136 / 0.7803 / 0.4598 | -8.3484 dB |

**11개 씬 산술평균.** 각 장면 평균에 같은 가중치를 주었다. 순수 학습 시간은 `training_active_s`의 장면 평균으로, §3.2와 같이 초기화·저장·평가를 제외한 동기화된 최적화 루프 시간이다. SOLV geometry 전처리나 COLMAP 전처리 시간을 포함한 end-to-end 시간은 아니다.

| 프리셋 | 입력 경로 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 순수 학습 초/씬 |
|---|---|---:|---:|---:|---:|
| Quality | COLMAP | 28.0857 | 0.8755 | 0.1923 | 20.32 |
| Quality | SOLV3R | 19.7911 | 0.5416 | 0.4813 | 20.09 |
| UltraFast | COLMAP | 27.4331 | 0.8514 | 0.2330 | 10.49 |
| UltraFast | SOLV3R | 19.9848 | 0.5548 | 0.5025 | 10.12 |

먼저 완료된 Counter·Garden·Bicycle·Bonsai 4개 씬에서 Quality의 SOLV−COLMAP 차이는 **−7.1081~−10.6699 dB**다. 옵션 차이를 제거해도 큰 격차가 남고, 같은 SOLV 초기점에 제공 train pose·K를 적용한 oracle은 이 COLMAP 대조에 Garden **−0.2048 dB**, Bicycle **−0.1317 dB**, Bonsai **−0.2501 dB**까지 접근한다. 따라서 이 세 씬에서는 **초기점만의 문제보다 학습 카메라·초점거리의 다중 뷰 일관성이 품질 손실의 주요 원인이라는 근거가 강하다.** 다만 oracle은 제공 카메라를 사용한 상한 진단이며, 자동 보정 방법을 구현해 달성한 성능이 아니다.

[동일 옵션 44개 결과](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/benchmark17_matched_summary.json) · [11개 씬 완료 상태](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/benchmark17_matched_status.json).
<!-- matched-benchmark-end -->

**학습 카메라에서의 재구성도 함께 비교했다.** 각 씬에서 파일명순 train 목록의 같은 12개 이미지를 선택하고, 각 방법이 실제 학습에 사용한 자기 카메라로 렌더했다. 아래는 Quality 결과다.

| 씬 | 초기점: COLMAP / SOLV | COLMAP train PSNR | SOLV train PSNR | 차이: SOLV−COLMAP |
|---|---:|---:|---:|---:|
| Counter | 155,767 / 300,000 | 29.8208 | 23.4799 | -6.3409 dB |
| Garden | 138,766 / 300,000 | 29.5184 | 22.1984 | -7.3201 dB |
| Bicycle | 54,275 / 300,000 | 25.5007 | 20.0347 | -5.4660 dB |
| Bonsai | 206,613 / 300,000 | 32.1863 | 23.0972 | -9.0891 dB |

Quality·UltraFast 각각에서 **선택 train 48/48장, 전체 test 116/116장 모두 COLMAP 입력이 우세**했다. 따라서 현재 품질 저하는 “학습 카메라에서는 정상인데 테스트 좌표계만 달라서 낮다”는 설명만으로 충분하지 않다. 학습 뷰를 동시에 일관되게 재구성하는 단계에서도 손실이 확인된다. SOLV 초기점은 오히려 더 많으므로 단순한 초기점 개수 부족으로도 설명되지 않는다. 다만 초기점의 위치·품질과 카메라가 함께 다르므로, 카메라 원인 판단에는 위 동일 초기점 oracle을 함께 사용한다.

이 train 값은 12장 진단이고 test 값은 전체 heldout 평균이므로, 두 집합 평균의 차이를 동일 뷰의 순수 camera 효과로 계산하지 않는다. [학습·테스트 뷰별 비교와 입력·설정 검증](assets/i3dgs_solv3r_261207/benchmark17_first4_analysis.json)

**카메라 자체의 차이.** train camera 중심만으로 전역 Sim(3)를 한 번 정렬한 뒤, 제공 COLMAP 카메라를 기준으로 계산했다. 아래 오차는 절대적인 ground truth 오차가 아닌 **두 추정 결과 간 차이**다.

| 씬 | 중심 RMSE / train 궤적 RMS 반경 | 회전 중앙값 | 회전 p95 | fx·fy 절대상대오차 중앙값 | 초점 오차 p95 |
|---|---:|---:|---:|---:|---:|
| Counter | 0.682% | 0.435° | 1.285° | 1.046% | 1.700% |
| Garden | 0.787% | 0.307° | 0.700° | 1.289% | 2.467% |
| Bicycle | 1.665% | 0.448° | 1.143° | 0.607% | 1.153% |
| Bonsai | 0.748% | 0.444° | 0.911° | 0.298% | 1.119% |

초점 오차는 train뷰의 fx·fy에 대해 `100 × abs(f_SOLV / f_COLMAP − 1)`로 계산했다. 주점 차이는 네 씬 모두 수치 정밀도 수준이다. 예를 들어 다른 조건이 같을 때, 주점에서 500px 떨어진 구조는 초점비 1% 차이만으로 약 5px의 투영 차이가 생길 수 있다. 이는 실제 평균 재투영 오차 측정값이 아닌 수식상의 예시다.

정성 그림에서 관측되는 윤곽 중첩·질감 번짐은 이런 다중 뷰 불일치와 양립한다. 특히 **초기 점을 그대로 두고 train pose+K만 교체했을 때 86/86 test뷰가 개선**된 것이 핵심 근거다. 하지만 전역 위치 오차, 회전, 초점 중 어느 하나만으로 원인을 확정할 수는 없으며, Garden의 pose-only·K-only 진단도 공동 일관성의 중요성을 보여준다.

COLMAP 카메라는 데이터셋이 제공한 재구성이고 전체 이미지의 정보를 이용했을 가능성이 있다. SOLV는 train RGB만 사용하므로 이 비교를 정보량까지 동일한 pose-free 방법 간 순위라고 부르지 않는다. COLMAP 전처리 실행시간도 이번 데이터에 대해 새로 측정하지 않았으므로 제공 카메라를 사용하는 PERF 시간에 임의의 COLMAP 비용을 더하지 않는다.

[동일 이미지·카메라 검증과 계산 원본](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/colmap_solv_comparison_audit.json)

### 3.8 17개 씬으로 확장하는 실행 범위와 평가 구분

2026-12-07 추가 요청에 따라 인스턴스 2에서 **SOLV3R → PERF Quality/UltraFast**를 인스턴스 1의 17개 씬으로 확장 중이다. 이미 완료된 4개 씬·8개 실행은 이미지·분할·설정 일치 검증 후 재사용한다. 바닐라 GS 학습은 추가하지 않는다.

| 집합 | 씬 수 | SOLV 입력 및 평가 계획 | COLMAP 대조의 제한 |
|---|---:|---|---|
| Mip-NeRF360 + U, T&T, Deep Blending | 11 | 원본 RGB·원래 hold8·해상도 유지, offline 16 calls; 제공 test camera 고정 | 모든 뷰에 카메라가 있어 같은 입력·분할·PERF 옵션으로 직접 대조 가능 |
| TUM | 3 | 전체 RGB와 hold30 유지, 긴 입력은 streaming L8 geometry; 모든 test camera는 제공됨 | 제공 train camera는 일부뿐. 전체 SOLV 결과와 등록뷰만 맞춘 별도 대조를 구분 |
| StaticHikes | 3 | 원래 hold10 유지, 두 경로에 공통 왜곡 보정 후 pinhole 입력; streaming L8 geometry | OPENCV 왜곡을 무시하지 않음. 보정된 GT는 기존 i3DGS raw RGB 평가와 다름; Forest1의 미등록 train 1장도 명시 |

TUM의 전체 train 수는 Desk 592 / XYZ 3,546 / Office 2,498장이지만, 제공 카메라가 있는 train은 각각 184 / 122 / 172장이다. 테스트 21 / 123 / 87장은 모두 카메라가 있다. Forest1은 전체 1,195장 중 `000616.jpg`라는 train 1장만 미등록이고, 테스트 120장은 모두 등록되어 있다.

동일 옵션 대조에서는 두 입력 경로 모두 stereo 초기화와 자동 lens 보정을 끈다. **COLMAP 점과 SOLV 점은 원래 입력 그대로 사용하므로 초기 점 개수의 차이도 결과와 함께 보고한다.** 이는 입력 파이프라인 비교이며, 카메라만 바꾸는 §3.3 oracle과 구분한다. 스트리밍 SOLV 전처리 뒤 PERF를 일괄 학습하는 실행은 아직 online GS end-to-end 구현이 아니다.

**실행 상태 (2026-12-07 14:09 KST): SOLV Quality/UltraFast는 14/17개 씬 완료**다. 일반 11개 씬의 44개 결과와 TUM 3개 씬의 18개 결과(등록 COLMAP·등록 SOLV·전체 SOLV × 2프리셋)가 완료되었다. 확장 큐에는 Forest1 COLMAP 2개 결과까지 총 20개 결과가 있으며, 현재 `StaticHikes/forest1/solv3r_full/export`가 실행 중이다. Forest1의 SOLV 학습과 Forest2·University2는 아직 완료되지 않았다. 두 큐의 실패 씬 기록은 모두 0개다.

**TUM 완료 결과 — Quality, 3,500 iteration·seed 42.** Desk·XYZ·Office는 각각 `fr1_desk`·`fr2_xyz`·`fr3_long_office_household`를 뜻하며, 각 씬의 세 경로는 동일한 테스트 21 / 123 / 87장과 고정 참조 test camera로 평가했다. 아래 등록뷰 대조의 train RGB 수는 같지만 학습 카메라와 초기점은 각 입력 경로에서 가져왔다.

| 씬 | 입력 경로·SOLV 모드 | train 수 | 초기점 수 | PSNR / SSIM / LPIPS |
|---|---|---:|---:|---:|
| Desk | COLMAP 등록뷰 | 184 | 23,031 | 15.1637 / 0.7220 / 0.3132 |
| Desk | SOLV 등록뷰 · offline 16 calls | 184 | 300,000 | 14.4030 / 0.6176 / 0.3832 |
| Desk | SOLV 전체뷰 · streaming L8 | 592 | 300,000 | 13.5769 / 0.5235 / 0.4632 |
| XYZ | COLMAP 등록뷰 | 122 | 19,640 | 18.2890 / 0.7964 / 0.2354 |
| XYZ | SOLV 등록뷰 · offline 16 calls | 122 | 300,000 | 15.2397 / 0.5322 / 0.3434 |
| XYZ | SOLV 전체뷰 · streaming L8 | 3,546 | 300,000 | 13.5752 / 0.4867 / 0.4462 |
| Office | COLMAP 등록뷰 | 172 | 30,851 | 19.3176 / 0.8053 / 0.2490 |
| Office | SOLV 등록뷰 · offline 16 calls | 172 | 300,000 | 17.0259 / 0.6271 / 0.3659 |
| Office | SOLV 전체뷰 · streaming L8 | 2,498 | 300,000 | 17.3537 / 0.6315 / 0.3885 |

[확장 큐 완료 결과: TUM 및 Forest1 COLMAP](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/benchmark17_extended_summary.json) · [확장 큐 상태](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/benchmark17_extended_status.json).

TUM의 등록 입력 SOLV 대조는 offline 16 calls, 전체 입력은 streaming L8·memory stride 16이다. **전체뷰와 등록뷰 비교는 입력 수와 solver 모드가 함께 달라지고, Quality 학습은 모두 3,500 iteration으로 고정되어 있으므로 뷰 수 증가의 인과 효과로 해석할 수 없다.** TUM 공통 지표는 검은 GT 경계를 마스킹하지 않은 전체 RGB 기준이며 test camera도 고정한다. 검은 경계를 마스킹하고 테스트 RGB로 카메라를 추정·보정하는 i3DGS 공식 평가와 직접 같은 조건의 비교가 아니다. Hikes는 두 입력 경로에 같은 왜곡 제거·유효 영역 crop을 적용한다.

추가 결과는 완료·해시 검증 후 반영한다. **17개 씬 전체 완료 상태는 아니다.**

실행 상태 스냅샷: **2026-12-07 14:09 KST** · [17개 씬 실행 목록과 상태](/home/jinsu/Documents/Github/논문/진짜논문/assets/i3dgs_solv3r_261207/benchmark17_execution_snapshot.json). 이 스냅샷은 일반 11개 씬 완료와 TUM 3개 씬 완료를 구분해 기록하며, StaticHikes 3개 씬은 진행·대기 중이다.
