# D4·D6·블록/3D 군집 실험 근거 자료

2026-12-25 실행, 12월 26일 보고. 네 문서의 첫 제출 및 후속 선별·진단 결과를 보존한다. 모든 예정 학습을 수행했다는 뜻은 아니다. D4 통합 0/4, D6 보정 오차 8.02% > 5%, 블록·군집 개수 오차 61~103% > 2%로 후속 확대 기준에 미달했다. Bicycle 원래 여백2 실패와 여백4 보강 결과를 별도로 보존한다.

## 자료 구성

| 파일 | 내용 |
|---|---|
| [d4.json](d4.json) | H/G/L/S 16경로 CSV·개입·입력 동등성 기록, 별도 100회 smoke |
| [d6.json](d6.json) | quick 및 개발4·검증8상태, 예측·전수 결과·반복별 시간/광선/메모리 |
| [block.json](block.json) | 투영 A~D, 실제 선택 수 일치 대조, 기존 sqrt ID 대조, 부분 검사 실패/보강, 블록/주기적 대조, 사후 정확도 진단 |
| [provenance.json](provenance.json) | 문서 식별 해시·요구사항·명령·상태·실패 로그·통합 CSV |
| [baseline.json](baseline.json) | 원본 30,000회 일정으로 생성한 조기 1,000회 모델의 전체 계획·기록 |
| [code.json](code.json) | 원본 키트·실행 스크립트·D4/D6 core·사용 렌더러 소스 |
| [summary.json](summary.json) | 보정 계수, 판정, 주요 집계 |
| [local_binary_manifest.json](local_binary_manifest.json) | Git에 올리지 않은 로컬 NPZ·체크포인트의 경로·SHA256·배열 이름/형태 |
| [validation.json](validation.json) | 원문 바이트 검증 및 주요 결과 재계산, 보고서 링크 검증 |

JSON 묶음은 ZIP이 아니다. `files[원경로]`에 원본 파일의 `text`, `bytes`, `sha256`을 저장했으며, 원래 CSV 줄바꿈과 수치 자릿수도 유지했다. 그림은 `report/report_image_모진수/261226`에 둔다. 대용량 모델·영상과 약 400MB의 개체별 진단 배열은 로컬에 보존한다. 공개 자료로 집계 수치는 검산할 수 있지만, 개체별 벡터의 새로운 분석에는 로컬 배열이 필요하다.

## CPU에서 복원·검산

Python 표준 라이브러리만 필요하다. 저장소를 clone한 후 이 폴더에서 실행한다.

```bash
python restore_evidence.py
python validate_submission.py
python restore_evidence.py --out restored
```

복원 폴더는 새 경로여야 하며 기존 자료를 덮어쓰지 않는다. `validate_submission.py`는 원문 SHA256, D4 끝5점 평균 및 통합 판정, D6 고정 보정과 검증 오차, 블록 반복별 오차, 주기적 대조의 집계, 시점별 투영 합집합 집계를 다시 계산한다. GPU 없이 보고 숫자를 확인하는 검사이며 GPU 실행 자체의 재현을 대신하지 않는다.

## 입력·재실행

원 작업 루트: `/home/jinsu/Documents/Github/논문/1225/d4_d6_reuse_block_261225`.

- 명령: 복원된 `queue_jobs.json`과 `queue_status.json`의 `command` 배열. 진단 원인 분리·사후 분석은 `runtime/diagnose_*.py`, `runtime/isolate_partial.py`, `runtime/cluster_oracle_analysis.py`에 있다.
- D4/D6 원래 3,000회 모델: `1219/gaussian_count_bases/MipNeRF360/{scene}/seed_777/ckpt_3000.pt`. D4 조기 모델은 `results/early_baselines/{scene}/ckpt_1000.pt`이며 원본 30,000회 일정에서 종료 회수만 1,000회로 제한했다.
- 블록/투영은 기존 비용 실험의 **1217 원본 7,000회** 모델이다. Room N=1,011,870, Bicycle N=487,592. 1219의 동명 모델로 대체하지 않는다. 각 manifest의 경로·SHA256·8뷰 목록을 기준으로 삼는다.
- 영상: `1219/gaussian_count_inputs/MipNeRF360/{scene}`. Room ds2, Bicycle ds4. D6 검증은 Counter/Garden/Truck/Playroom의 seed778 normal/limited를 사용했다.
- 복원 코드의 `--src`는 `restored/renderer`, `--core`는 D4의 경우 `restored/core_d4`, D6/블록의 경우 `restored/core_d6`로 바꾼다. checkpoint·데이터·job JSON 경로도 실제 로컬 경로에 맞춘다. `--out`은 새 폴더를 사용한다.
- 실행 환경: Python 환경 `/home/jinsu/miniconda3/envs/3dgrut`, PyTorch 2.1.2/CUDA11.8, RTX4070 SUPER12GB. CUDA/OptiX 및 외부 패키지·영상은 별도 준비가 필요하다.

## 원본 요구 문서

- [통합 계획](source_plan.txt)
- [Reuse/Grow v2](source_reuse_grow.txt)
- [D6 저해상도](source_d6.txt)
- [블록 SSIM·3D 군집](source_block.txt)

위 파일은 원 PDF의 추출 텍스트다. PDF 원본을 수정하거나 업로드한 것이 아니다. 원 ZIP/PDF는 사용자 제공 로컬 원본에 보존했고, `provenance.json`의 `intake.json`에 경로·크기·SHA256을 기록했다. 원문 레이아웃이 필요한 경우 해당 원본을 사용한다.

## 해석할 때 구분할 것

1. D4 제어의 준비100회는 자동 구조 변경을 끄지만 D6는 첫 재배치를 허용한다. 같은 3,100회여도 같은 모델이 아니다. 7,000회 블록 모델도 별개다.
2. D4 표의 `candidates`는 저-opacity **재사용 대상 수**다. D6/블록의 gradient 기반 증식 후보 수 K와 다르다.
3. 군집5%는 Gaussian5%가 아니다. 실제 검사율과 포함 확률 m/H를 따로 보존했다.
4. 원래 Bicycle 부분 검사는 4회에서 수치 기준 미달로 중단했다. 별도 margin4 보강 12회만 정확성을 통과했다.
5. periodic 대조는 고정 모델이다. 후보 수가 바뀌지 않아 0오차가 나올 수 있으며 학습 중 드리프트를 검증한 결과가 아니다.
6. 군집 방법 시간은 단계별 측정값 합산 참고치다. 캐시 최초 준비는 별도이며, 전체 버퍼/SSIM 합성곱이 남아 있어 최종 종단 간 속도 개선을 입증하지 않는다.
7. `cluster_oracle_analysis`는 전수 라벨로 한 사후 정확도 검사다. 1·2% 조건의 실제 부분 렌더링이나 저비용 실행으로 보고하지 않는다.
8. 국소 SSIM 최적화와 1,600회 후속 학습은 미실행이다. 정확도 기준 미달을 속도 최적화로 해결했다고 주장하지 않는다.
