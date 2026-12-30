# SSIM/Jensen 실험 자료 안내

실행 2026-12-28, 보고 2026-12-30. [보고서](../../[DIGLAB][261230][모진수]SSIM_Jensen_후보수_실험결과.md) · [원본 PDF](source_guide.pdf) · [PDF 추출문](source_guide.txt) · [첫 제출 상세표](pilot.md).

PDF에 지정된 pilot 2개·개발 4상태·평가 8상태를 완료했다. 실제 증식·재배치 제어 학습은 이 키트의 범위 밖이다. `native_full`과 `block_full`은 통합 기준 미달이며, 보조 비교군 `wide_jack`만 평균 기준을 통과했다. 주 방법을 사후 교체하지 않았다.

## 자료 구성

JSON은 ZIP이나 바이너리 압축이 아니다. 관련 실험을 한 파일에 묶었으며, 코드·로그는 UTF-8 문자열과 원본 바이트 수·SHA256을 함께 저장했다.

| 파일 | 내용과 탐색 위치 |
|---|---|
| [results.json](results.json) | `protocol`, `states_config`, `frozen`, `overall`, `states`, `contrasts`, `gap_subset_analysis`, `pdf_completion_audit` 및 `pilot/dev/test` |
| [overall.csv](overall.csv) | 36방법 평균 오차·최악 상태·시간·F1·통합 판정 |
| [states.csv](states.csv) | 8상태 × 36방법 = 288행 |
| [contrasts.csv](contrasts.csv) | 사전 비교 11개 × 4씬 = 44행 |
| [frozen.json](frozen.json) | 개발 4상태로 학습하고 평가 전에 고정한 보정기 |
| [provenance.json](provenance.json) | `files`: 요구사항 점검·프로토콜·원본 해시·전체 실행 로그·환경; `input_jobs`: 12상태의 시작 모델/데이터/학습 설정 |
| [code.json](code.json) | `files`: `MJS_SSIM_Jensen/` 원본 키트, `renderer/` 해시가 일치하는 렌더러, `reporting/` 보고·검증 코드 |
| [local_binary_manifest.json](local_binary_manifest.json) | 로컬에 유지한 477개 NPY/NPZ, 총 2,487,392,967바이트(약 2.32GiB)의 경로·크기·SHA256 및 시작 상태 정보 |
| [verify.py](verify.py) · [validation.json](validation.json) | 업로드 자료 검산 스크립트와 실행 결과 |

예: 주 방법의 최악 상태는 `results.json → test → garden_normal → scores.csv`에서 `method == native_full`인 5행이다. 같은 상태의 `D0_time.csv`에 전수 대조군 시간이 있고, `predictions.json`에 채점 전 예측·특징 파일 해시가 있다. 원인 분해 18행은 `pilot → room_normal/bicycle_normal → mechanism.csv`에 있다. PDF의 최악 상태 scores.csv 요구는 이 묶음 안에 모든 반복을 보존하는 방식으로 충족한다.

## GPU 없이 수치 확인

저장소를 내려받은 뒤 이 폴더에서 실행한다. Python 표준 라이브러리만 사용한다.

```bash
python3 verify.py
```

포함된 코드·로그 해시, 실험 행 수, CSV/JSON 일치, 36방법 평균·최악 상태 오차, 통합 통과 방법, 보고서 링크를 검사한다. 실험 단계에서는 별도로 전체 예측 NPZ·D0 및 원본 소스 해시를 검사했다. 그 결과는 `results.json → integrity`와 `provenance.json → files → integrity.json`에 있다. 이 스크립트는 GPU 실험을 다시 실행하지 않는다.

## 원본 파일 복원

`code.json`의 키는 복원 상대 경로, 값의 `text`는 정확한 원문이다. 새 빈 폴더에만 복원하는 예시는 다음과 같다.

```python
import json
from pathlib import Path
root = Path('restored_ssim_jensen')
root.mkdir(exist_ok=False)
for name, entry in json.loads(Path('code.json').read_text())['files'].items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(entry['text'].encode('utf-8'))
```

새 환경에서 GPU 재실행하려면 원본 키트 README와 본문 재실행 명령을 따른다. `run.py --root`가 가리키는 실험 루트 아래에 `input_jobs`의 상대 경로로 작업 JSON을 복원하고, 렌더러는 `runtime_tie_order_261224/`에 둔다. 작업 JSON의 데이터·체크포인트 경로를 실제 환경에 맞추되 체크포인트 해시는 유지해야 한다. 원본 PDF는 키트 루트에 해당 원래 파일명으로 복사할 수 있다. Python/PyTorch/CUDA/OptiX 환경과 학습 이미지·시작 모델은 별도로 필요하며 이 작은 자료 묶음에 포함하지 않았다.

## 보존 범위와 해석

- 전체 개별 Gaussian 특징·확률·D0 배열은 `/home/jinsu/Documents/Github/논문/1228/ssim_jensen_261228/MJS_SSIM_Jensen/sj_runs/`에 보존했다. 삭제하거나 압축으로 대체하지 않았다.
- GitHub 자료만으로 반복별·방법별 보고 수치는 검산할 수 있다. 임의의 새 개별 Gaussian 분석에는 로컬 배열 또는 재실행이 필요하다.
- 후보 기준은 step 3,100 고정 모델의 8뷰 dense 점수이다. 학습 중 100스텝 누적 후보나 최적 Gaussian 개수의 정답이 아니다.
- 시간은 진단의 실제 샘플링·렌더링·미분·통계·전송·예측 비용이며, 준비학습·개발 적합·전수 채점·저장은 제외했다. 실제 학습에 연결한 속도나 최적화 성과로 해석하지 않는다.
