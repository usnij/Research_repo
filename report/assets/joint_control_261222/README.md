# 첫 24분기 제출 자료

대상은 **REAL / seed 777 / Room·Bicycle / normal·limited / A0~B2**다. 보고서 본문은 두 단계 위의 `[DIGLAB][261222][모진수]Joint_Control_24분기_실험결과.md`다.

## 파일과 근거

| 파일 | 내용 |
| --- | --- |
| results.csv | 24개 행동의 전체 지표·비용·차이. 원본 CSV 그대로 |
| signals.csv | 행동 전 진단 4행. 실제 진단 광선·시간 포함 |
| contrasts.csv | 자원 효과 및 상호작용 36행 |
| 상세결과표.md | 비용·시간 평가점·마지막 5점 변동·36개 비교를 읽기 쉬운 표로 표시 |
| REAL_results.zip | 제공 키트가 생성한 원본 제출물. 모델·영상 제외 |
| raw_records.json | 원본 CSV/JSON/로그를 논리 경로별로 묶은 텍스트 원자료와 SHA-256 |
| runtime_sources.json | 실제 런타임의 src 코드·설정. 파일별 원문·SHA-256 |
| DIGLAB_Joint_Control_Kit.zip | 사용한 원본 실험 코드·PDF |
| DIGLAB_Joint_Control_Guide.pdf | 보고 요구사항 원문 |
| restore_records.py | 통합 JSON을 새 폴더에 복원. 해시 검사 후 쓰기만 수행 |
| validation.json | 보고 데이터 점검, 코드 일치, 시작 모델의 로컬 보관 확인 |

CSV와 JSON의 정밀도는 유지했다. 보고서의 수치는 반올림한 표시값이다. JSON 내부 `text`는 BOM·CRLF까지 보존한다. 기준 모델의 `normal_start/*/steps.jsonl`만 **3,000 step까지의 원본 줄을 추출**했으며 원래 전체 파일의 해시도 함께 기록했다. `training_manifest.json`은 예정된 학습 순서 등의 설정 기록으로, 30,000 step 완료를 의미하지 않는다. 초기 모델의 3,000 step 뒤 학습 이력은 이번 보고 분석에 쓰지 않았다.

`results/<scene>/777/<level>/done.json`은 각 완료 파일 해시다. 같은 경로의 `A0.csv`~`B2.csv`는 모든 10 update 평가점, `pilot.csv`는 별도 예비 실행, `meta.json`은 실행 순서와 초기 체크포인트 해시, `signals.json`은 두 개별 추정값과 실제 처리량, `reference.json`은 추정 후 전수 채점이다.

`instance_1/`은 Room, `instance_2/`는 Bicycle이다. 각 `joint22_run.log`, `tests.log`, `input_validation.json`, `input_manifest.json`, `environment_receipt.json`에서 실행·입력·환경을 확인할 수 있다. 후속 seed 778 자료는 포함하지 않았다.

## 원자료 복원과 재집계 — GPU 불필요

이 폴더에서 실행한다. 목적지 폴더가 이미 있으면 복원 도구는 중단한다.

```bash
python restore_records.py raw_records.json ./restored_records
unzip DIGLAB_Joint_Control_Kit.zip -d ./original_kit
```

키트의 `joint.py`가 있는 폴더를 확인하여 아래 경로를 맞춘다. 원자료의 `results/` 안에는 네 상태별 완료 로그가 모두 들어 있다.

```bash
python ./original_kit/joint_control_261222/joint.py report --out ./restored_records/results
```

원본 집계에는 Python·NumPy가 필요하다. 재집계는 기존 결과 파일을 다시 쓰므로 **복원 사본에서만** 실행한다. 경로가 다른 압축 구성이라면 `joint.py` 위치에 맞춰 명령만 바꾼다.

## 실험 재실행 — 원본 데이터와 CUDA 환경 필요

실제 실행 환경은 PyTorch 2.1.2+cu118, CUDA 11.8, RTX 4090 24GB다. `instance_*/environment.sh`에 FP64 gradient 누적, 스레드 수, 확장 빌드 설정이 있다. JPEG 디코딩도 원본과 일치하도록 확인했다. 실행 의존성은 `requirements_actual.txt`와 환경 영수증에 보존했다.

런타임 코드는 다음과 같이 복원한다.

```bash
python restore_records.py runtime_sources.json ./restored_runtime
```

다음은 각 인스턴스에서 실제 사용한 명령 구조다. 각 경로를 자신의 환경에 맞추고, 기존 결과와 섞이지 않도록 새 OUT을 지정한다.

```bash
bash kit/run_24.sh /workspace/joint22/runtime_repo /workspace/joint22/data /workspace/joint22/bases /workspace/joint22/new_results --scenes room
bash kit/run_24.sh /workspace/joint22/runtime_repo /workspace/joint22/data /workspace/joint22/bases /workspace/joint22/new_bicycle_results --scenes bicycle
```

한 장비에서 두 씬을 모두 실행할 때는 `--scenes`를 생략한다. 키트의 단위 검사 `python kit/test_joint.py`를 먼저 실행한다. 원본 저장소를 덮어쓰지 않는다. `runtime_sources.json`은 사용한 소스 기록이며 설치된 Python 패키지·CUDA 툴킷·컴파일 결과를 포함하는 완전한 실행 환경 이미지가 아니다.

## 모델과 영상의 로컬 보관

큰 모델과 영상은 GitHub에 넣지 않고 아래 위치에 보관했다. **네 시작 체크포인트의 실제 파일 SHA-256이 보고 데이터와 일치하는지 검증했다.** 해시는 `validation.json`의 `local_models`에 있다.

- 원본 영상·카메라: `/home/jinsu/Documents/Github/논문/1219/gaussian_count_inputs/MipNeRF360/{room,bicycle}`
- 기준 시작 모델: `/home/jinsu/Documents/Github/논문/1219/gaussian_count_bases/MipNeRF360/{room,bicycle}/seed_777/ckpt_3000.pt`
- 이번 인스턴스에서 만든 축소 시작 모델: `/home/jinsu/Documents/Github/논문/1222/remote_joint_261222/model_archive/{room,bicycle}/seed_777/limited_ckpt_3000.pt`

실행은 키트 기본 설정(`save_models=false`)이므로 **24개 분기의 끝 모델은 별도 저장되지 않았다.** 보존한 시작 모델·설정·코드로 분기를 재실행할 수 있고, 측정된 모든 수치는 원자료에서 직접 확인할 수 있다. 같은 하드웨어라도 실행 시간 및 부동소수점 연산 결과가 완전히 동일함을 보장한다는 뜻은 아니다.
