# 한국어 발화 의도 분류와 간접 표현 강건성 분석

자연언어처리 기말 프로젝트 · 2023039095 송용휘

음성비서·대화형 에이전트에 들어오는 한국어 발화 한 문장의 의도(진술, 질문, 명령 등 7종)를 분류하고, 같은 요청을 돌려 말했을 때 분류기가 얼마나 놓치는지 측정한다. 학습·평가 데이터는 공개 말뭉치 3i4K이고, 간접 표현 평가용 160문장은 직접 작성한다.

## 진행 상황

- [x] 사전 등록: 평가 규칙과 가설 ([docs/preregistration.md](docs/preregistration.md), 변경은 맨 아래 '기획 대비 변경' 표)
- [x] 데이터 내려받기와 검증 ([results/data/verification.md](results/data/verification.md))
- [x] 탐색적 분석 ([results/eda/eda.md](results/eda/eda.md), 요청 표현 집계 [results/eda/request_forms.md](results/eda/request_forms.md))
- [x] 정제·분할 고정과 근접 중복 점검 ([results/data/split_summary.md](results/data/split_summary.md))
- [x] 전이 평가 세트 2판 ([docs/transfer_set.md](docs/transfer_set.md), [개정 내역](docs/transfer_set_changes.md))과 블라인드 검수 ([검수 결과](results/transfer/review_agreement.md))
- [x] 실험 1: 전처리 5조건 비교 ([results/exp1/summary.md](results/exp1/summary.md)), 사후 비교 ([results/exp1/posthoc.md](results/exp1/posthoc.md))
- [x] 실험 2~4의 Validation 단계: 기준선과 klue/bert-base 비교, 학습량, 확신도와 판단 보류 ([exp2](results/exp2/validation_summary.md), [exp3](results/exp3/summary.md), [exp4](results/exp4/validation_summary.md))
- [x] 오류 분석: 표본 뽑기 ([summary.md](results/error_analysis/summary.md))와 작성자의 '라벨 의심' 판단 ([final.md](results/error_analysis/final.md))
- [x] Test·전이 세트 1회 평가 (실험 2, 4, 5와 가설 판정 열 개): [판정](results/final/judgments.md), [exp2](results/final/exp2_test.md), [exp4](results/final/exp4_test.md), [exp5](results/final/exp5_transfer.md). 코드 커밋 `e07f672`, 플래그 [TEST_EVALUATED.json](results/final/TEST_EVALUATED.json). 이후 실험은 사후 실험이며 Test를 쓰지 않는다.
- [x] 사후 실험 1: '좀'·보조용언 '주-'를 뺀 변형 문장으로 전이 세트 천장의 원인 확인 ([cue_ablation.md](results/posthoc/cue_ablation.md)), CPU 추론 비용 ([inference_cost.md](results/exp4/inference_cost.md))
- [x] 시연([src/demo.py](src/demo.py))과 실행 노트북([notebooks/final_demo.ipynb](notebooks/final_demo.ipynb), 결과 요약과 시연)
- [x] 보고서 (PDF로 따로 제출, 발표는 없음)

## Test·전이 세트 결과 (1회 평가)

- 실험 2: Test macro-F1은 klue/bert-base 0.846 ± 0.002(시드 3개, 정확도 0.910), 기준선 0.740, 공백 토큰 LR 0.545다. 시드 42 BERT − 기준선은 +0.106 [+0.087, +0.127]이고, 근접 중복 791문장을 빼면 +0.124 [+0.099, +0.149]로 더 벌어진다. McNemar는 기준선만 맞힘 222, BERT만 맞힘 504다.
- 가설 2는 확인하지 못했다. 오류 감소율 기준 통계량이 −0.048 [−0.120, +0.023]이다. F1 개선 폭 자체는 수사의문 +0.245, 수사명령 +0.184, 억양 의존 +0.111로 세 목표 클래스가 크지만, 오를 여지 대비 비율은 조각(0.80)이 가장 크다.
- 실험 4: 보정 전 기준선은 과소확신(평균 확신도 − 정확도 −0.070), BERT는 과확신(+0.058)이다(가설 4a: 기준선 반대 방향, BERT 지지). 온도 보정 뒤 ECE는 0.070 → 0.015, 0.058 → 0.023이다. 확률 보류는 억양 의존·수사 표현에 몰렸다(BERT +21.5%p [+17.8, +25.4], 가설 4b 지지).
- 명령 여부만 보는 비용으로는 되묻기 정책(BERT 1,000발화당 303)이 '보류 없음'(282)보다 낮아지지 않았다. 억양 의존 예측을 모두 되묻는 규칙이 비용을 올린다.
- 실험 5: 희망·가능 간접 요청 40쌍은 두 모델 모두 직접 요청과 똑같이 100% 명령으로 분류했다. 하락 폭이 0이라 가설 5a·5b·5c는 '확인하지 못함(차이 0)'이다. 학습 데이터에서 '면 좋겠' 문장의 76%가 진술인데도 희망 간접 문장을 진술로 분류한 경우는 없었다.
- 암시 간접 문장 20개는 두 모델 모두 명령으로 분류하지 않았다(진술 19~20). 통제 40문장의 오탐률은 0%다. BERT는 '-어(요)'로 끝나는 통제 진술 8문장을 억양 의존으로 분류했다. 검수자도 그중 2문장에 '끝을 올리면 질문으로 읽힌다'는 메모를 달았다.
- 사후 실험 1(탐색, 판정 없음): 쌍 안에서 같게 둔 보조용언 '주-'를 빼면 직접 요청은 그대로 명령이고 간접 요청만 놓치기 시작한다. '직접 − 간접' 하락 폭은 기준선 +25.0%p [+12.5, +40.0], BERT +20.0%p [+7.5, +32.5]다. '좀'까지 빼면 희망 간접 요청의 명령 분류율이 기준선 18%, BERT 64%로 떨어진다.
- Train도 같은 방향이다. '주-'가 있는 문장의 명령 비율은 55%, 없는 문장은 11%이고, '주-' 없는 '면 좋겠' 문장은 77%가 진술이다. 동결한 되묻기 정책을 적용하면 BERT는 실행하지 않은 간접 요청을 모두 되묻고(놓침 0%), 기준선은 10~27%를 놓친다.
- 추론 비용(Apple M2 CPU, 한 문장씩): 기준선 1.3ms(Kiwi 형태소 분석 포함), BERT 40.9ms로 BERT가 약 31배 느리다. 모델 파일은 7.2MB(Kiwi 모델 104MB 별도) 대 422MB다.

## Validation 단계와 데이터의 주요 결과

- 내려받은 3i4K(61,255문장)는 원저자 저장소와 Hugging Face 사본이 한 줄도 다르지 않았고, 클래스별 문장 수가 논문과 같았다. 구두점이 들어간 문장은 없다.
- 공식 Train에서 라벨 충돌 466행과 완전 중복 3,059행을 지운 뒤 Train 43,867, Validation 7,742문장으로 나눴다. 근접 중복은 Validation 253문장(3.3%), 공식 Test 791문장(12.9%)이다.
- 문장 끝 어미 '-어'는 공식 Train 17,293문장에 쓰이며 명령 40%, 질문 30%, 진술 17%로 갈린다. 구두점이 없어 Kiwi는 문장 끝 어미의 20%를 연결어미(EC)로 분석하므로, 태그와 관계없이 마지막 어미를 썼다.
- 실험 1: 형태소 전체 조건이 Validation macro-F1 0.728로 가장 높아 기준선이 됐다. 명사만 0.435로 가장 낮고 어미·조사만 0.610이다(가설 1 지지). 사후 비교에서 어미·조사만 빼면 0.648로 −0.079 [−0.096, −0.061] 낮아진다.
- 실험 2 (Validation): klue/bert-base는 macro-F1 0.840 ± 0.003(시드 3개)으로 기준선보다 0.111 [0.093, 0.131] 높다. 클래스별 F1 개선 폭은 수사명령(+0.29)과 수사의문(+0.15)이 크지만, 오류 감소율로 보면 조각(0.80)이 가장 크고 세 목표 클래스 평균이 나머지보다 낮다(가설 2의 판정은 Test에서).
- 실험 3 (Validation 뒤 절반): BERT − 기준선 차이는 1% +0.377, 10% +0.222, 100% +0.108로 Train이 작을수록 크다(가설 3 지지). 단, 1%를 3 에포크로만 학습하면 차이가 +0.171로 줄어, 1% 조건의 이점에는 에포크 수의 영향이 섞여 있다.
- 실험 4 (Validation): 보정 전 기준선은 과소확신(평균 확신도 − 정확도 −0.066), BERT는 과확신(+0.051)이다. 확률로만 보류하면 두 모델 모두 억양 의존·수사 표현 문장의 보류율이 나머지보다 20%p 이상 높다. 최종 ECE와 기대 비용은 Test에서 낸다.
- 전이 세트 검수: 작성자와 검수자의 4분류 Cohen's κ는 0.808, 요청 여부 일치율은 91.9%다. 라벨이 다른 16문장은 모두 암시 간접 문장으로, 작성자는 '문맥 의존'으로 두었고 검수자는 요청 13, 진술 3, 판단 불가 4로 봤다. 희망·가능 40쌍과 통제 40문장은 모두 일치해 주 분석에서 빠지는 쌍이 없다.
- 오류 분석 (Validation): 작성자가 주석 지침과 대조해 3i4K 라벨이 의심된다고 본 비율은 BERT 오류의 35.7% [29.6%, 41.7%], 기준선 오류의 18.4% [13.4%, 23.9%]다. BERT가 남긴 오류일수록 라벨 문제의 비중이 크고(+17.2%p [+9.3, +25.2]), BERT의 라벨 의심 71문장 가운데 60문장은 지침상 라벨에 모델 예측이 들어 있다. 가장 많은 경우는 3i4K가 진술로 단 문장이 지침상 억양 의존으로 보이는 경우다(27문장).

## 저장소 구조

```
docs/            사전 등록, 전이 세트 문서
notebooks/       결과 요약과 시연 노트북 (src/make_notebook.py가 만들고 실행)
src/             데이터 준비, 실험, 분석 코드 (실행 순서는 아래)
kaggle/          BERT 실험용 Kaggle 커널·데이터셋 설정 (kaggle/README.md)
data/splits/     분할과 학습량 표본 (문장 ID와 라벨만, 문장 원문 없음)
data/transfer/   직접 작성한 전이 평가 세트와 검수 라벨 (검수자 이름 없음)
results/         단계별 지표와 요약 (data, eda, exp1~4, baseline, transfer, error_analysis, final, posthoc, figures)
```

## 실행 방법

```bash
conda create -n nlp-final python=3.13
conda activate nlp-final
pip install -r requirements.txt          # 정확한 버전은 requirements-lock.txt

python -I src/download_data.py           # 3i4K를 고정 리비전으로 내려받음 (data/raw/, git 제외)
python -I src/verify_data.py             # 원본·사본·논문 수치 대조
python -I src/eda.py                     # 탐색적 분석 (공식 Train만 사용)
python -I src/eda_request_forms.py       # 전이 세트 설계에 쓴 요청 표현 집계
python -I src/prepare_splits.py          # 정제, Train/Validation 분할, 근접 중복 점검
python -I src/check_transfer_set.py      # 전이 평가 세트 규칙 점검, docs/transfer_set.md 생성
python -I src/make_reviewer_sheet.py     # 검수자용 블라인드 시트 (문장 순서 섞음, 정답 없음)
python -I src/review_agreement.py        # 검수 일치도 (회수한 시트는 --import로 한 번만 읽고 이름은 옮기지 않음)
python -I src/exp1_preprocessing.py      # 실험 1 (CPU, 약 1~2분)
python -I src/exp1_posthoc.py            # 실험 1 사후 비교 (어미·조사 제외, NB alpha)
python -I src/make_subsamples.py         # 실험 3의 1%·10% 표본 고정
python -I src/baseline_runs.py           # 기준선: 전체 Train과 표본마다 학습, Validation 확률 저장
# BERT(실험 2·3)는 Kaggle T4에서 실행: kaggle/README.md
python -I src/exp2_validation.py         # 실험 2 Validation 단계
python -I src/exp3_learning_curve.py     # 실험 3 (Validation 절반으로 에포크 선택, 나머지 절반으로 평가)
python -I src/exp4_calibration.py        # 실험 4 Validation 단계 (온도, ECE, 보류, 비용)
python -I src/error_sample.py            # 오류 분석 표본 (문장이 든 검토 시트는 저장소 밖에 저장)
python -I src/error_review.py            # 작성자의 라벨 의심 판단으로 최종 유형 집계 (완료 시트는 --import로 한 번만 읽음)
python -I src/error_compare.py           # BERT가 고친 기준선 오류와 둘 다 틀린 문장 비교, 학습 안정성
# Test·전이 세트 BERT 로짓은 Kaggle 커널에서 계산: kaggle/README.md ('Test 1회 추론')
python -I src/final_eval.py              # Test·전이 세트 1회 채점과 가설 판정 (이미 평가함: 다시 계산은 --rescore --reason)
python -I src/posthoc_cue_variants.py    # 사후 실험 1: '좀'·'주-'를 뺀 변형 문장 (Test 미사용)
python -I src/posthoc_cue_eval.py        # 사후 실험 1 분석과 CPU 추론 비용 (BERT 체크포인트: kaggle/README.md)
python -I src/posthoc_cost_reference.py  # 비용 민감도의 '보류 없음' 참고치 (저장된 Test 혼동행렬에서)
python -I src/report_figures.py          # 보고서 그림 1·2 (저장된 결과 파일에서 그림, results/figures/)
python -I src/demo.py "거실 불 좀 꺼줄 수 있어"   # 시연: 동결한 모델과 되묻기 정책으로 문장 판정
python -I src/make_notebook.py           # 결과 요약과 시연 노트북을 만들고 실행
```

모든 결과 파일에는 분할 지문과 결과 지문(SHA-256 앞 16자리)을 남긴다. 분할 지문은 `d1cfefdff50a8fb5`, 학습량 표본 지문은 `f95a072cc9ebe0f3`, 실험 1의 결과 지문은 `e4c0708b684ebdeb`(재실행 일치), BERT 실행의 결과 지문은 `f860fe1f597c866a`다. BERT 체크포인트는 Kaggle 커널 출력(비공개)에 두고, 에포크별 예측과 최고 에포크의 Validation 로짓은 `results/exp2/raw/`에 있다.

## 데이터 안내

- 3i4K: Cho 외(2018). 원저자 저장소 [warnikchow/3i4k](https://github.com/warnikchow/3i4k)의 `data/train_val_test/` 파일을 커밋 `cfa90c1`로 고정해 내려받는다. 원본은 이 저장소에 올리지 않고, `data/splits/`에는 줄 번호 기반 ID와 라벨만 둔다.
- 전이 평가 세트(`data/transfer/`): 이 프로젝트에서 직접 작성한 문장이다. 개인정보는 없다.
- 개인정보 점검: 3i4K 전체에서 전화번호·이메일·URL 패턴에 걸린 문장은 0개였다.

## 사용한 데이터·모델·도구와 라이선스

| 이름 | 용도 | 라이선스 |
| --- | --- | --- |
| [3i4K](https://github.com/warnikchow/3i4k) | 학습·평가 데이터 | CC BY-SA 4.0 (원저자 저장소 기준. Hugging Face 사본 카드는 상단 태그 CC BY 4.0, 본문 CC BY-SA 4.0으로 서로 달라 원저자 표기를 따름) |
| `data/splits/`의 라벨 | 3i4K에서 온 분할 라벨 | CC BY-SA 4.0 (3i4K를 따름) |
| [klue/bert-base](https://huggingface.co/klue/bert-base) (리비전 `77c8b3d`) | 실험 2~4 사전학습 모델 | CC BY-SA 4.0 |
| kiwipiepy 0.25.1 | 형태소 분석 | Apache-2.0 |
| scikit-learn 1.6.1, pandas 2.3.3, numpy | 기준선 모델과 데이터 처리 | BSD-3-Clause |
| PyTorch 2.11, Transformers 5.20 (Kaggle 환경) | BERT 학습 | BSD-3-Clause, Apache-2.0 |
| 이 저장소의 코드와 전이 평가 세트 | | MIT ([LICENSE](LICENSE)) |

## 생성형 AI 사용 기록

사용 범위와 검증 과정을 단계별로 기록한다. 최종 보고서에 같은 내용을 옮긴다.

| 단계 | 도구 | 사용 범위 | 검증 |
| --- | --- | --- | --- |
| 기획 | Claude (Anthropic) | 주제 후보 검토, 기획서 초안 | 작성자가 원 출처를 직접 확인 |
| 데이터 준비·실험 1 | Claude (Anthropic) | 코드 작성과 실행, 결과 요약 문서 생성 | 모든 수치는 스크립트가 결과 파일로 남기고, 다시 실행해 결과 지문이 같은지 확인. 작성자가 코드 확인 네 가지(처리 순서 읽기, Validation 50문장의 Kiwi 분석 보기, 혼동행렬 하나로 macro-F1 손계산, 새 환경 재실행)를 했다 |
| 기획서 검증 (2회) | Claude (Opus·Haiku 검토자) | 교수님 채점 방식을 흉내 낸 기획서 검토, 사실 확인 | 지적마다 원 출처와 데이터로 다시 확인한 뒤 반영 ([사전 등록의 변경 표](docs/preregistration.md#기획-대비-변경)). 재현 안 되던 집계는 스크립트로 바꿈 |
| 전이 평가 세트 | Claude (Anthropic) | 160문장 초안 작성, 기획서 검증 지적에 따른 2판 개정, 검수 시트 생성 | 작성자가 1판을 확인했고 2판을 재확인한다. 검수자 1명이 정답을 보지 않고 독립적으로 라벨링했다(4분류 κ 0.808, [검수 결과](results/transfer/review_agreement.md)) |
| 실험 2~4 (Validation 단계) | Claude (Anthropic) | Kaggle 커널과 분석 코드 작성·실행 | 시험 실행으로 분할·표본 지문 일치를 확인한 뒤 본 실행. 분석 규칙은 BERT 결과를 받기 전에 변경 표에 커밋. 작성자가 코드를 확인했다 |
| 오류 분석 | Claude (Anthropic) | 표본 추출, 자동 유형, 검토 시트와 집계 코드 | '라벨 의심'은 작성자가 생성형 AI 없이 주석 지침과 대조해 400문장을 판단. 두 모델 표본에 함께 뽑힌 22문장에서 판단이 모두 같음 |
| Test·전이 세트 평가 | Claude (Anthropic) | 추론 커널과 채점 코드 작성·실행 | 판정 규칙, 추론 코드, 채점 코드를 차례로 커밋한 뒤 예측을 내려받음. Validation을 Test 대신 넣은 리허설이 Validation 단계 수치를 그대로 재현했고, 체크포인트로 다시 계산한 Validation 로짓이 저장된 값과 비트 단위로 같았다. 작성자가 코드를 확인했다 |
| 사후 실험 1, 추론 비용 | Claude (Anthropic) | 변형 문장 생성(Kiwi 형태소 결합), 분석·측정 코드 작성과 실행 | 분석 계획을 모델 실행 전에 변경 표에 커밋했다. 계획 밖 분석은 표시하고 계획한 수치가 바뀌지 않음을 확인했다. 로컬 CPU 예측이 Kaggle 예측과 160문장 모두 같았다. 변형 문장 160개의 문법은 Claude가 확인한 뒤 작성자가 다시 확인했다 |
| 오류 비교 (고친 문장 대 둘 다 틀림) | Claude (Anthropic) | 분석 코드 작성과 실행 | 자동 유형 규칙은 오류 표본과 같은 코드를 썼다. 라벨 의심은 작성자 판단을 그대로 썼다 |
| 보고서 | Claude (Anthropic, Haiku 검토자) | 보고서 초안 작성, 문장 다듬기, 그림 코드, 교수님 채점 방식을 흉내 낸 검토와 검표 시험 | 수치는 결과 파일에서 옮겼고, 그림은 저장된 결과 파일에서 스크립트로 그렸다. 검토 지적은 결과 파일과 대조한 뒤 반영했다. 작성자가 검토한다 |

## 역할 분담

| 역할 | 담당 | 내용 |
| --- | --- | --- |
| 기획, 문장·라벨 확정, 결과 해석 | 송용휘 | 연구 질문과 가설 결정, 전이 세트 확정, 오류 유형 판단, 결론 |
| 전이 세트 검수 | 이하서 (기재 동의) | 정답을 보지 않고 문장만 보고 독립적으로 라벨링 |
| 코드·문서 초안 | Claude (생성형 AI) | 위 'AI 사용 기록'의 범위 |
