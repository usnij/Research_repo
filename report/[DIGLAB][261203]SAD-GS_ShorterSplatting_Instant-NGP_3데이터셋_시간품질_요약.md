# SAD-GS · ShorterSplatting · Instant-NGP · PERF-GS (Quality) 시간·품질 통합 비교

> **2026-12-03 · 13씬 × 4방법, 총 52개 학습·평가 완료.** 실측 품질은 공통 평가 결과이며, 모든 시간은 **씬당 평균 초(s)**다.

## 1. 실험 조건

| 데이터셋 | 씬 수·구성 | 입력 | SAD-GS 종료 step |
|---|---|---|---:|
| Mip-NeRF360 | 9씬 · 실내 4 + 실외 5 | 실내 DS2 · 실외 DS4 | 
| Deep Blending | 2씬 · DrJohnson, Playroom | 배포본 `images` | 
| Tanks & Temples | 2씬 · Train, Truck | 배포본 `images` | 

ShorterSplatting은 모든 씬 **30,000 step**, Instant-NGP는 **35,000 step**이다. 기존 세 방법은 별도 RTX 4090 48GB 서버에서 방법별로 순차 실행했으며 설정당 1회다. PERF-GS는 **Quality 3,500 step**이며 기존 NGP 서버에서 Linux/Vulkan으로 실행했다. 장치 초기화 우회만 적용하고 공식 학습 코드·셰이더는 유지했다. 모델·렌더 파일 저장은 생략했다.

## 2. 품질·학습 시간과 논문 보고값

**품질 칸은 `이번 실측 / 논문` 순서**다. 시간은 모두 **초(s)/씬**이며, 학습 완료까지 경과‡와 내부 타이머의 순수 학습†을 함께 표시했다. 평가용 렌더링·품질 평가는 두 실측 시간에서 제외한다. 굵은 값은 같은 데이터셋의 실측 중 가장 좋은 기록이며, 시간의 계측 범위 차이는 아래에 명시했다.

| 데이터셋 | 방법 | PSNR ↑ 실측 / 논문 | SSIM ↑ 실측 / 논문 | LPIPS ↓ 실측 / 논문 | 학습 완료까지 경과‡ (s) ↓ | 순수 학습† (s) ↓ | 논문 학습 (s) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Mip-NeRF360 | Vanilla 3DGS · 30k | — / 27.21 | — / 0.815 | — / 0.214 | — | — | 2,493 |
| Mip-NeRF360 | SAD-GS | 27.220 / 27.25 | 0.8209 / 0.821 | **0.1977** / 0.197 | 103.3 | 67.1 | 52.96 |
| Mip-NeRF360 | ShorterSplatting | 27.300 / 27.28 | 0.8120 / 0.810 | 0.2229 / 0.224 | 187.5 | 175.8 | 99.58 |
| Mip-NeRF360 | Instant-NGP | 25.623 / — | 0.6921 / — | 0.3546 / — | 128.2 | 122.4 | — |
| Mip-NeRF360 | PERF-GS (Quality) | **27.901** / — | **0.8285** / — | 0.1994 / — | **34.4** | **24.9** | — |
| Deep Blending | Vanilla 3DGS · 30k | — / 29.41 | — / 0.903 | — / 0.243 | — | — | 2,162 |
| Deep Blending | SAD-GS | 29.900 / 29.89 | 0.9097 / 0.910 | **0.2377** / 0.238 | 76.0 | 51.4 | 41.22 |
| Deep Blending | ShorterSplatting | 29.409 / 29.41 | 0.8974 / 0.897 | 0.2454 / 0.249 | 176.2 | 165.9 | 80.68 |
| Deep Blending | Instant-NGP | 23.709 / — | 0.8037 / — | 0.4211 / — | 168.8 | 159.7 | — |
| Deep Blending | PERF-GS (Quality) | **30.195** / — | **0.9115** / — | 0.2450 / — | **22.5** | **15.8** | — |
| Tanks & Temples | Vanilla 3DGS · 30k | — / 23.14 | — / 0.841 | — / 0.183 | — | — | 1,614 |
| Tanks & Temples | SAD-GS | 23.493 / 23.60 | **0.8561** / 0.857 | **0.1470** / 0.147 | 135.0 | 107.2 | 84.44 |
| Tanks & Temples | ShorterSplatting | 23.389 / 23.34 | 0.8464 / 0.843 | 0.1710 / 0.172 | 194.0 | 183.3 | 106.06 |
| Tanks & Temples | Instant-NGP | 21.709 / — | 0.7306 / — | 0.3185 / — | 134.6 | 128.1 | — |
| Tanks & Temples | PERF-GS (Quality) | **23.947** / — | 0.8430 / — | 0.1771 / — | **27.3** | **20.3** | — |

**논문 출처·GPU:** [SAD-GS Table 1](https://vcai.mpi-inf.mpg.de/projects/SAD-GS/pdf/main.pdf#page=6)은 **H100**, [ShorterSplatting Table 1 · Ours 30k](https://arxiv.org/pdf/2603.09277v1#page=6)은 **RTX 5090 D**다. 실측은 RTX 4090이므로 논문 시간과 직접적인 속도 배율 비교는 어렵다. 품질도 실측은 공통 평가, 논문은 저자 평가이며 품질면에서는 유사하게 측정되었으므로 재현성은 높다고 판단할 수 있다.

**Vanilla 3DGS:** [원논문 Table 1 · Ours-30K](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_high.pdf#page=8)의 **A6000** 결과만 추가했다. Mip 9씬·DB 2씬·T&T 2씬이며 이번에 새로 학습한 결과가 아니다. 논문 시간 41분 33초 / 36분 2초 / 26분 54초를 각각 **2,493 / 2,162 / 1,614초**로 환산했다.

**—:** 이 표에 수록한 대응 기록이 없음을 뜻한다. Vanilla 3DGS는 이번 실측이 없고, [Instant-NGP 원논문 Table 2](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=10)는 합성 NeRF 8씬 평가여서 위 세 데이터셋·동일 조건의 대응 논문 수치가 없다. PERF-GS의 공개 보고 수치는 이번 표에 추가하지 않았다.

## 3. 시간 계측 범위

**학습 완료까지 경과‡:** SAD-GS·ShorterSplatting은 학습 프로세스 시작부터 최종 저장·종료까지, NGP는 데이터 로딩 직전부터 최종 snapshot 저장까지다. NGP의 Python import·사전 COLMAP 변환은 제외한다. PERF-GS는 실행 함수 진입부터 최종 평가 직전까지로, 장면 로딩·초기화·학습을 포함하고 별도 입력 검증·함수 진입 전 Python 시작/import는 제외한다. **PERF-GS는 모델을 저장하지 않았으므로 저장 비용도 포함되지 않는다.**

**순수 학습†:** 초기화·최종 저장을 제외한 기존 내부 타이머 값이다. SAD-GS는 렌더·backward와 ADC·optimizer의 CUDA event 구간 합계, ShorterSplatting은 epoch 루프 경과 시간(시작·끝의 명시적 CUDA 동기화 없음), NGP는 매 frame을 동기화한 학습 루프 시간이다. PERF-GS는 마지막 step 뒤 GPU를 동기화하고 루프 내 관측 시간을 뺀 `train_active_s`다. 루프 안에서 발생한 최초 실행 비용은 포함한다. **타이머 범위가 완전히 같지는 않으므로 정밀한 속도 배율 비교에는 공통 계측이 필요하다.**

## 4. 결과 해석

- **학습 시간:** PERF-GS가 세 데이터셋 모두에서 가장 짧게 기록됐다. 
- **Mip-NeRF360:** 실측 PSNR·SSIM은 PERF-GS (Quality), LPIPS는 SAD-GS가 가장 좋다.
- **Deep Blending:** 실측 PSNR·SSIM은 PERF-GS (Quality), LPIPS는 SAD-GS가 가장 좋다.
- **Tanks & Temples:** 실측 PSNR은 PERF-GS (Quality), SSIM·LPIPS는 SAD-GS가 가장 좋다.


공통 LPIPS는 3DGS/SAD 참조 코드의 RGB `[0,1]` 입력 규약이다. SAD-GS의 Mip 입력은 공통 비교용 DS2/DS4로 맞췄으며, 논문 조건과 완전히 동일하다고 볼 수 없다. 
