# Gaussian Control 보고 근거 자료

이 폴더는 2026-12-24 보고서의 숫자·실행 설정·원자료·실패 기록을 함께 보존한다. 학습 결과 1,048행과 기본 진단 72행을 포함한다. 같은 실제 ADD 수의 실행 재사용과 시간 반복이 있으므로 행 수를 독립 실험 수로 해석하지 않는다.

## 먼저 볼 자료

- [상세 결과표](상세결과표.md): 조건별 결과와 동일 시간의 실제 update 수.
- [요구사항 대조](requirements.json): 가이드 페이지별 완료 범위. 조건부 joint는 미실행.
- [검증 영수증](validation.json): 원자료 해시·표의 행 수·링크·제출 ZIP 검증.
- [원자료 목차](evidence_index.json): `groups`는 14개 실험 묶음, `files`는 원 경로별 저장 위치·SHA256·원본 크기.
- [집계값](derived_summary.json): 본문 표·그림을 만든 dose/apply/pulse 차이.

## 파일을 합친 방식

| 묶음 | 내용 |
|---|---|
| [dose.json](dose.json) | 개발 777, 검증 778, 1k/2k, 추가 네 씬: 384개 결과 행, response, 실제 학습 곡선, pilot, 준비 상태 |
| [diagnose.json](diagnose.json) | 수정 사본에서 4상태 × 6방법 × 3회. 비용·광선·오차·재검사·99회 이력 |
| [apply.json](apply.json) | 여섯 씬 552개 결과 행, 각 묶음의 진단 자료, 같은 추가 수 비용 대조 480행 |
| [relocate_pulse.json](relocate_pulse.json) | 재배치 16분기/32구간, pulse 96분기, 반대 준비 조건, 미회복 기록 |
| [provenance.json](provenance.json) | 카메라 순서, 준비 이력, 실행 명령, 진단 실패·수정·재검사, 환경과 입력 해시 |
| [code.json](code.json) | 제공 키트, lowmem/evalcache 실행 사본, 기존/수정 렌더러 소스, 실행·집계 스크립트 |

각 묶음의 `files`는 원 경로에서 내용 해시로 연결되고, `objects`에 내용이 한 번 저장된다. JSON은 구조를 유지하고 원 직렬화 설정을 함께 기록했다. CSV·로그·소스는 원문 문자열을 보존했다. **소수 자릿수를 줄이거나 CSV 행을 생략한 요약 데이터가 아니다.** 아래 도구로 원본 바이트를 복원하고 SHA256을 확인할 수 있다. GitHub의 큰 JSON 미리보기가 제한되면 Raw 또는 다운로드를 이용한다.

PDF가 직접 요구한 첫 제출물은 별도로 유지했다: [REAL_dose_results.zip](REAL_dose_results.zip), [REAL_diagnose_results.zip](REAL_diagnose_results.zip). 가이드 8쪽의 실험별 원본 압축 제출 요구도 지키기 위해 후속 12묶음의 원본 ZIP은 `submissions/`에 함께 보존했다. 원자료를 읽고 분석하는 기본 형식은 위 JSON 묶음이다.

## GPU 없이 확인·복원

이 폴더에서 Python 3.9 이상으로 실행한다.

```bash
# 모든 파일의 해시 검증만 수행
python restore_evidence.py

# 모든 원자료와 소스를 별도 폴더에 복원
python restore_evidence.py --out restored

# 기본 진단만 선택해서 복원
python restore_evidence.py --prefix diagnose_tie_order_261224/ --out restored
```

서로 다른 기존 파일을 덮어쓰지 않는다. 복원되는 원 경로 예시는 다음과 같다.

```text
real_seed777_lowmem/dose/branches.csv
real_seed777_lowmem/dose/response.csv
diagnose_tie_order_261224/diagnostics.csv
diagnose_tie_order_261224/cost_summary.csv
remaining_pdf/apply778/branches.csv
remaining_pdf/apply778/matched_count.csv
real_followup/relocate/recovery.csv
real_followup/pulse/paired_recovery.csv
```

## 재실행 출처와 실행 사본

로컬 원 작업 루트는 `/home/jinsu/Documents/Github/논문/1222/mjs_gaussian_control_261222`다. 모든 묶음의 `plan.json`에는 명령 인자·상태 목록·소스 해시가, 각 상태의 `state.json`에는 입력 모델 해시·N·고정 8뷰·손실 설정·GPU/PyTorch/CUDA가 있다. `remaining_pdf/queue_status.json`의 `command` 배열은 후속 실행 명령을 보존한다. 첫 실행 명령은 `EXPERIMENT_PLAN.md` 및 실행 스크립트에 있다.

1. dose/대부분 apply/relocate/pulse는 기존 렌더러와 `gaussian_control_lowmem`을 사용했다. `runtime_original/`에서 기존 렌더러를 복원한다.
2. Truck/Playroom apply는 `gaussian_control_evalcache`의 평가 입력 캐시를 썼다. 동일 MSE/SSIM 및 이후 위치 검사를 보존했다. 평가·저장 시간은 학습 시간 예산에서 제외한다.
3. 기본 diagnose는 `runtime_tie_order_261224/`에서 같은 깊이 hit의 순서를 Gaussian ID로 고정했다. 첫 실행은 `run_tie_order_diagnostic_261224.py`, 나머지 상태는 `finish_tie_order_report_261224.py`다. 원 실패, diff, 사전 6회 검사와 최종 검사를 모두 보존했다. 이 수정으로 기존 학습 전부를 다시 실행한 것은 아니다.

재학습에는 입력 데이터와 체크포인트, CUDA/OptiX 런타임이 별도로 필요하다. 대용량 모델·이미지는 이번 커밋에 중복 업로드하지 않았다. 입력 위치는 각 `plan.json`, 모델 파일 해시는 `state.json`, 준비 카메라 순서·난수는 `training_manifest.json`으로 추적한다. 이 자료만으로 보고 표·그림을 재집계할 수 있지만 입력 모델 없이 GPU 실험 전체를 재학습할 수 있다고 주장하지 않는다.

복원된 `build_public_report.py`는 원 작업 루트 구조에서 표·집계·그림을 생성한 코드다. 실행 사본별 해시를 확인하고 기존 결과 폴더를 보존한 별도 출력 경로로 실행한다. `verify_followup.py`는 각 실험의 행 수·시작 step·최종 N·ZIP 일치성을 검사한 코드다.

## 주요 열과 비교의 의미

| 열 | 의미 |
|---|---|
| `N`, `K`, `added`, `n_final` | 시작 Gaussian 수, 고정 8뷰 진단 후보 수, 실제 추가 수, 최종 수 |
| `fixed`, `mean5` | 200회 결과와 160~200회 마지막 5점 평균 PSNR |
| `train_only_*`, `inclusive_*` | 진단 제외 / 진단 포함 시간 예산. `steps`는 실제 update 수 |
| `inclusive_avg_psnr` | 시간 축에서 평균한 PSNR; 마지막 점과 구분 |
| `clipped`, `no_update` | 5% 상한 적용 / 진단비 등으로 예산 내 학습하지 못한 조건 |
| `relative_pct`, `seconds`, `ratio_cost`, `ratio_rays` | D0 대비 후보 수 오차, 진단비, 시간비, 광선비 |
| `moved`, `drop10`, `worst_drop` | 재배치 수, 10회 후 PSNR 하락, 구간의 최대 하락 |
| `recovery_steps`, `recovery_s`, `censored` | 기준 화질을 처음 회복한 시점·시간. 미회복은 별도 표시하며 빈 회복 시간을 0으로 대체하지 않음 |

`matched_count.csv`는 같은 실제 추가 수의 D0 학습 경로에 다른 진단 비용을 부과한 **사후 비용 대조**다. 독립 학습 반복이 아니다. pulse의 3회도 학습 난수는 같고 시간 반복이다. 진단 제외/포함 예산의 서로 다른 update 수를 고정 200회 결과와 혼동하지 않는다.

## 후속 원본 제출 ZIP

- [apply_counter_garden_REAL_apply_results.zip](submissions/apply_counter_garden_REAL_apply_results.zip)
- [apply_room_bicycle_REAL_apply_results.zip](submissions/apply_room_bicycle_REAL_apply_results.zip)
- [apply_truck_playroom_REAL_apply_results.zip](submissions/apply_truck_playroom_REAL_apply_results.zip)
- [dose778_REAL_dose_results.zip](submissions/dose778_REAL_dose_results.zip)
- [dose_counter_garden_REAL_dose_results.zip](submissions/dose_counter_garden_REAL_dose_results.zip)
- [dose_truck_playroom_REAL_dose_results.zip](submissions/dose_truck_playroom_REAL_dose_results.zip)
- [early1000_REAL_dose_results.zip](submissions/early1000_REAL_dose_results.zip)
- [early2000_REAL_dose_results.zip](submissions/early2000_REAL_dose_results.zip)
- [pulse_REAL_pulse_results.zip](submissions/pulse_REAL_pulse_results.zip)
- [pulse_bicycle_opposite_REAL_pulse_results.zip](submissions/pulse_bicycle_opposite_REAL_pulse_results.zip)
- [pulse_room_opposite_REAL_pulse_results.zip](submissions/pulse_room_opposite_REAL_pulse_results.zip)
- [relocate_REAL_relocate_results.zip](submissions/relocate_REAL_relocate_results.zip)
