# 한국어 발화 의도 분류와 간접 표현 강건성 분석

자연언어처리 기말 프로젝트 · 2023039095 송용휘

음성비서·대화형 에이전트에 들어오는 한국어 발화 한 문장의 의도(진술, 질문, 명령 등 7종)를 분류하고, 같은 요청을 돌려 말했을 때 분류기가 얼마나 놓치는지 측정한다. 학습·평가 데이터는 공개 말뭉치 3i4K이고, 간접 표현 평가용 160문장은 직접 작성한다.

## 진행 상황

- [x] 사전 등록: 평가 규칙과 가설 ([docs/preregistration.md](docs/preregistration.md))
- [x] 데이터 내려받기와 검증 ([results/data/verification.md](results/data/verification.md))
- [x] 탐색적 분석 ([results/eda/eda.md](results/eda/eda.md))
- [x] 정제·분할 고정과 근접 중복 점검 ([results/data/split_summary.md](results/data/split_summary.md))
- [x] 전이 평가 세트 2판 ([docs/transfer_set.md](docs/transfer_set.md), [개정 내역](docs/transfer_set_changes.md)) — 작성자 재확인과 검수 대기
- [x] 실험 1: 전처리 5조건 비교 ([results/exp1/summary.md](results/exp1/summary.md))
- [ ] 실험 2~4: klue/bert-base, 학습량, 확신도와 판단 보류
- [ ] Test·전이 세트 최종 평가 (실험 2, 4, 5)
- [ ] 보고서와 발표 자료

## 지금까지의 주요 결과

- 내려받은 3i4K(61,255문장)는 원저자 저장소와 Hugging Face 사본이 한 줄도 다르지 않았고, 클래스별 문장 수가 논문과 같았다. 구두점이 들어간 문장은 없다.
- 공식 Train에서 완전 중복 3,059행과 라벨 충돌 466행을 지운 뒤 Train 43,867, Validation 7,742문장으로 나눴다. 공식 Test 6,121문장 가운데 791문장(12.9%)은 학습 데이터와 근접 중복이라, Test 점수는 이 문장을 뺀 부분집합으로도 보고한다.
- 문장 끝 어미 '-어'는 공식 Train 17,293문장에 쓰이며 명령 40%, 질문 30%, 진술 17%로 갈린다. 글자만으로는 의도가 정해지지 않는 문장이 많다는 뜻이다. 구두점이 없어 Kiwi는 문장 끝 어미의 20%를 연결어미(EC)로 분석하므로, 태그와 관계없이 마지막 어미를 썼다.
- 실험 1에서는 형태소 전체 조건이 Validation macro-F1 0.728로 가장 높아 기준선이 됐다. 명사만 남기면 0.435로 가장 낮았고, 어미·조사만 남겨도 0.610이었다(가설 1 지지).

## 저장소 구조

```
docs/            사전 등록, 전이 세트 검토 문서
src/             데이터 준비와 실험 코드 (실행 순서는 아래)
data/splits/     분할 결과 (문장 ID와 라벨만 저장, 문장 원문 없음)
data/transfer/   직접 작성한 전이 평가 세트
results/         단계별 지표와 요약 (data, eda, exp1, …)
```

## 실행 방법

```bash
conda create -n nlp-final python=3.13
conda activate nlp-final
pip install -r requirements.txt          # 정확한 버전은 requirements-lock.txt

python -I src/download_data.py           # 3i4K를 고정 리비전으로 내려받음 (data/raw/, git 제외)
python -I src/verify_data.py             # 원본·사본·논문 수치 대조
python -I src/eda.py                     # 탐색적 분석 (공식 Train만 사용)
python -I src/prepare_splits.py          # 정제, Train/Validation 분할, 근접 중복 점검
python -I src/check_transfer_set.py      # 전이 평가 세트 규칙 점검, docs/transfer_set.md 생성
python -I src/make_reviewer_sheet.py     # 검수자용 블라인드 시트 (문장 순서 섞음, 정답 없음)
python -I src/exp1_preprocessing.py      # 실험 1 (CPU, 약 1~2분)
```

모든 결과 파일에는 분할 지문과 결과 지문(SHA-256 앞 16자리)을 남긴다. 실험 1의 결과 지문은 `e4c0708b684ebdeb`이며, 같은 환경에서 다시 실행해 같은 값이 나오는 것을 확인했다.

## 데이터 안내

- 3i4K: Cho 외(2018). 원저자 저장소 [warnikchow/3i4k](https://github.com/warnikchow/3i4k)의 `data/train_val_test/` 파일을 커밋 `cfa90c1`로 고정해 내려받는다. 원본은 이 저장소에 올리지 않고, `data/splits/`에는 줄 번호 기반 ID와 라벨만 둔다.
- 전이 평가 세트(`data/transfer/`): 이 프로젝트에서 직접 작성한 문장이다. 개인정보는 없다.
- 개인정보 점검: 3i4K 전체에서 전화번호·이메일·URL 패턴에 걸린 문장은 0개였다.

## 사용한 데이터·모델·도구와 라이선스

| 이름 | 용도 | 라이선스 |
| --- | --- | --- |
| [3i4K](https://github.com/warnikchow/3i4k) | 학습·평가 데이터 | CC BY-SA 4.0 (원저자 저장소 기준. Hugging Face 사본 카드는 상단 태그 CC BY 4.0, 본문 CC BY-SA 4.0으로 서로 달라 원저자 표기를 따름) |
| [klue/bert-base](https://huggingface.co/klue/bert-base) | 실험 2~4 사전학습 모델 | CC BY-SA 4.0 |
| kiwipiepy 0.25.1 | 형태소 분석 | Apache-2.0 |
| scikit-learn 1.6.1, pandas 2.3.3, numpy | 기준선 모델과 데이터 처리 | BSD-3-Clause |
| 이 저장소의 코드와 전이 평가 세트 | | MIT ([LICENSE](LICENSE)) |

## 생성형 AI 사용 기록

사용 범위와 검증 과정을 단계별로 기록한다. 최종 보고서에 같은 내용을 옮긴다.

| 단계 | 도구 | 사용 범위 | 검증 |
| --- | --- | --- | --- |
| 기획 | Claude (Anthropic) | 주제 후보 검토, 기획서 초안 | 작성자가 원 출처를 직접 확인 |
| 데이터 준비·실험 1 | Claude (Anthropic) | 코드 작성과 실행, 결과 요약 문서 생성 | 모든 수치는 스크립트가 결과 파일로 남기고, 다시 실행해 결과 지문이 같은지 확인. 작성자 검토 예정 |
| 기획서 검증 | Claude (Opus·Haiku 검토자) | 교수님 채점 방식을 흉내 낸 기획서 검토, 사실 확인 | 지적마다 원 출처와 데이터로 다시 확인한 뒤 반영 ([사전 등록의 변경 표](docs/preregistration.md#기획-대비-변경)) |
| 전이 평가 세트 | Claude (Anthropic) | 160문장 초안 작성, 기획서 검증 지적에 따른 2판 개정, 검수 시트 생성 | 작성자가 1판을 확인했고 2판을 재확인한다. 검수자 1명이 정답을 보지 않고 독립적으로 라벨링 (예정) |

## 역할 분담

| 역할 | 담당 | 내용 |
| --- | --- | --- |
| 기획, 문장·라벨 확정, 결과 해석 | 송용휘 | 연구 질문과 가설 결정, 전이 세트 확정, 오류 유형 판단, 결론 |
| 전이 세트 검수 | 검수자 1명 (동의 후 기재) | 문장만 보고 독립적으로 라벨링 |
| 코드·문서 초안 | Claude (생성형 AI) | 위 'AI 사용 기록'의 범위 |
