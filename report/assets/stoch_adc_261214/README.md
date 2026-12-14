# Stochastic ADC REV.2 보고 자료

[교수님 보고서](../../[DIGLAB][261214][모진수]Stochastic_ADC_REV2_실험보고.md)

개별 JSON·로그를 **유사 실험별 JSON**으로 합쳤다. 새 ZIP·tar 압축파일은 만들지 않았다. 각 JSON의 `records`는 원본 경로 → 원 기록으로 구성된다. 원 JSON 내용은 `data`, 로그·설정·소스 원문은 `text`에 있다. 원본 형식 정보와 SHA256도 남겨 바이트 단위 복원이 가능하다.

- [상세결과표](상세결과표.md) · [요구사항 대조표](요구사항_대조표.md)
- [새 측정 출처](출처색인.md) · [기존 측정 출처](기존측정_출처색인.md)
- [원본 경로별 위치](원본경로_색인.md) · [전체 원본 manifest](source_manifest.json)
- [통합 검증](consolidation_validation.json) · [검증·원본 복원·CPU 재생성](../../code/stoch_adc_261214/README.md)

`data/`의 분류:

- `legacy_A_*`, `legacy_BCD_*`, `legacy_C_kernel_*`, `legacy_G_*`: 기존 측정. 동일 실험의 여러 씬을 하나로 묶고 원본 경로로 구분한다.
- `new_BCD_<backend>`: 새 B/C/D 공동 측정. 같은 원 결과에 들어 있는 B·C·D는 공통 provenance와 함께 보존한다.
- `training_baseline`, `training_MCMC`, `training_new_checkpoints`: 기준선·MCMC·checkpoint 생성 학습 기록.
- `execution_logs_and_diagnostics`: 실행 로그 및 실패·smoke·pilot 진단. 본 실험과 구분한다.
- `D_decision_verification`, `provenance_and_implementation_audit`: 판정 검증·해시·구현 점검.
- `report_aggregates`, `previous_validation_and_tables`, `documents_requirements_and_code`, `execution_metadata`: 보고용 집계·원문·재생성 코드·이전 검증 기록.

`binary/`는 JSON으로 바꿀 수 없는 원 NPZ 판정 비트, 기존 소스 압축파일, 그림 등이다. 압축 없이 바이트를 이어 붙인 두 파일로 묶고, 원본별 위치·길이·해시를 manifest에 보존했다. 동일 해시의 중복만 합쳤다. 데이터셋·checkpoint·모든 반복 gradient를 새로 보존했다는 뜻은 아니다. 통합 전 보고서·README 역시 과거 원문으로 JSON에 남겼으며, 현재 안내는 이 문서를 따른다.
