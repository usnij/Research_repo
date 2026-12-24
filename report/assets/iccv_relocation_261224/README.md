# ICCV Relocation 실험 근거 자료

첫 16분기 + STOP 후 추가 원인 분석 8분기의 원문을 보존한다. 추가 8분기에는 동일 off/native를 재실행한 4분기가 포함된다. 24개의 독립 seed 실험이 아니다. PDF의 현재 판정에서 필요한 절차는 완료했으나 후속 144분기/장기/최종 105학습은 통과 조건 미충족으로 미실행이다.

## 묶음과 원문

| 파일 | 내용 |
|---|---|
| [data.json](data.json) | stage1_probe와 causal_freeze10, 씬별 complete.json/scores.csv/24개 원곡선/6개 이동량 CSV/4개 고정 감사 JSON. 원 CSV의 줄바꿈까지 유지 |
| [provenance.json](provenance.json) | 실행 명령, 체크포인트 SHA256, 환경·입력 키, 실행 전 계획, 감사·단위검사·실패 로그, 한 줄 수정 diff, 기존 K 자료의 출처 |
| [code.json](code.json) | 원본 키트/수정 실행 사본/core/renderer/실행·집계 스크립트. 파일별 원문·SHA256 |
| [summary.json](summary.json) | 첫 단계·원인 분석 집계, 사전 통과 기준별 정확한 수치·판정 |
| [validation.json](validation.json) | 원본 바이트 복원·곡선 수·점수 재계산·보고 링크 검증 |
| [설계 PDF](DIGLAB_MJS_ICCV_Research_Design_20261224.pdf) | 사용자가 제공한 원본 연구 설계안 |

각 JSON의 `files[원경로]`는 `text`, `bytes`, `sha256`을 갖는다. ZIP 압축이나 자리수 축약이 아니다. 작은 JSON/CSV도 원 직렬화 그대로 문자열로 보존했으므로 완전히 같은 원본을 복원할 수 있다. GPU 없이 아래 명령으로 확인한다.

```bash
python restore_evidence.py
python restore_evidence.py --out restored
python restored/runtime_kit/decide.py restored/stage1_probe/room restored/stage1_probe/bicycle
python restored/runtime_kit/score.py restored/causal_freeze10/room
python restored/runtime_kit/score.py restored/causal_freeze10/bicycle
```

`decide.py`는 각 씬의 scores.csv를 재생성하고 원래의 STOP 사유 4개를 출력한다. 복원된 원본보다 수정된 runtime_kit/replay.py를 실행에 사용했다. 기존 결과 폴더를 덮어쓰지 않는다.

## 재실행에 필요한 외부 입력

원 작업 루트: `/home/jinsu/Documents/Github/논문/1224/iccv_relocation_261224`.

- 정확한 최초 실행 명령은 `queue_status.json`, 원인 분석은 `causal_status.json`의 `command` 배열에 있다.
- Adam 포함 checkpoint는 `1219/gaussian_count_bases/MipNeRF360/{room,bicycle}/seed_777/ckpt_3000.pt`다. `execution_manifest.json`과 각 complete.json에 내용 해시가 있다. checkpoint_preflight.json에 step/N/Adam 상태/일정을 보존했다.
- 영상 위치는 `1219/gaussian_count_inputs/MipNeRF360/{room,bicycle}`이며 Room ds2, Bicycle ds4를 사용했다.
- 코드 복원 후 원 명령의 `--src`를 `restored/renderer`, `--core`를 `restored/core_261224`로 바꾼다. `--out`은 존재하지 않는 새 폴더여야 한다. 데이터·checkpoint는 실제 로컬 경로를 지정한다.
- Python은 `/home/jinsu/miniconda3/envs/3dgrut/bin/python`, PyTorch 2.1.2/CUDA 11.8, RTX 4070 SUPER 12GB였다. `execution_manifest.json`의 빌드 환경을 사용한다. CUDA/OptiX와 나머지 외부 의존성은 별도 설치가 필요하다.

대용량 모델·학습 이미지를 GitHub에 중복 업로드하지 않았다. 이 묶음으로 보고 수치를 다시 계산할 수 있으나, 입력 모델·영상 없이 GPU 학습 자체를 재실행할 수 있다는 의미는 아니다.

## 지표·개입 정의

- `stage`: initial/pre/post/end. `end,k=0`은 재배치·위치 잡음·SH 활성화까지 완료한 사건 회차이며 기존 보고서의 +1회와 대응한다.
- `gap=PSNR_off−PSNR_arm`. `D100`은 양수 격차, `signed100`은 음수도 포함한 격차를 실제 측정 간격으로 적분/100한 값이다.
- `recovery`: 최대 격차 뒤 0.02dB 이하 두 평가점 연속의 첫 시점. `NA`는 해당 없음, `censored`는 미회복이며 0이 아니다.
- `common/target/correction/relative`: 보정 전 평균 이동/목표 이동/실제 보정량/구성원의 평균 대비 상대 이동 크기. 공간상의 실제 궤적이 아니다.
- `pairs`: 부모와 대상의 순서 포함 해시. `moved`는 실제 이동 Gaussian 수, `groups`는 묶음 수다.
- freeze는 첫 10회 선택 파라미터의 Adam 변위만 되돌린다. Adam 이력·위치 잡음·회전은 유지하며 11회부터 정상 갱신한다.

원본 replay.py는 첫 off 이후 빈 배열 np.ptp에서 실패했다. 실행 사본의 길이 검사 한 줄만 고쳤다. 원 실패와 회귀검사를 provenance.json에 남겼다. 원인 실험은 native 기반이며 PDF의 P 통과 여부를 재정의하지 않는다.
