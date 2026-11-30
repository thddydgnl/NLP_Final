# Kaggle에서 BERT 실험 돌리기 (실험 2·3)

BERT 학습은 Kaggle 노트북(T4 GPU)에서 한다. 커널은 비공개이고, 인증 정보는 코드에 넣지 않는다(Kaggle CLI가 로컬 설정에서 읽는다).

## 올리는 것

| 경로 | 내용 |
| --- | --- |
| `kaggle/inputs/` | 비공개 데이터셋 `songyonghwi/nlp-final-inputs`. `split_ids_kaggle.csv`(Test 라벨은 -1로 지움, 문장 원문 없음), `subsamples.csv`, `common.py` |
| `kaggle/exp2_bert/` | 커널 `songyonghwi/nlp-final-exp2-bert`. `exp2_bert.py`는 `src/exp2_bert.py`의 사본 |

커널은 공식 Train 파일만 원저자 저장소의 고정 커밋에서 내려받아 SHA-256을 확인한다. 공식 Test 파일은 내려받지 않는다.

## 순서

```bash
python -I src/make_subsamples.py                 # 1%·10% 표본 고정 (data/splits/subsamples.csv)
python -I src/build_kaggle_inputs.py --mode smoke # 작은 시험 실행용 사본
kaggle datasets create -p kaggle/inputs           # 처음 한 번 (이후에는 datasets version)
kaggle kernels push -p kaggle/exp2_bert           # 시험 실행: 600문장, 1 에포크
python -I src/build_kaggle_inputs.py --mode all   # 본 실행용 사본
kaggle kernels push -p kaggle/exp2_bert           # 본 실행
kaggle kernels status songyonghwi/nlp-final-exp2-bert
kaggle kernels output songyonghwi/nlp-final-exp2-bert -p results/exp2 --file-pattern '^(?!.*ckpt).*$'
mv results/exp2/exp2_bert results/exp2/raw          # 분석 스크립트가 읽는 위치
```

`kernels output`은 체크포인트(`ckpt/`)를 빼고 결과와 실행 로그만 받는다. 체크포인트는 Kaggle 커널 출력(비공개)에 남겨 두고, Test를 한 번 평가할 때 그 출력을 커널 입력으로 붙여 다시 불러온다.

## Test 1회 추론 (실험 2, 4, 5)

커널 `songyonghwi/nlp-final-test-infer`(`kaggle/test_infer/`, `src/final_infer_bert.py`의 사본)는 학습 커널의 출력(체크포인트)을 입력으로 붙여 시드 42·43·44 모델의 Validation·Test·전이 세트 로짓을 계산한다. 공식 Test 파일은 고정 커밋에서 내려받아 SHA-256을 확인하고 라벨 열은 읽자마자 버린다. 전이 세트는 문장 ID와 문장만 올린다(`transfer_texts.csv`). 채점은 로컬 `src/final_eval.py`만 한다.

```bash
python -I src/build_kaggle_inputs.py              # transfer_texts.csv와 추론 스크립트 사본
kaggle datasets version -p kaggle/inputs -m "..."
kaggle kernels push -p kaggle/test_infer
kaggle kernels output songyonghwi/nlp-final-test-infer -p results/final
mv results/final/final_infer results/final/raw
python -I src/final_eval.py                       # 한 번만 (TEST_EVALUATED 플래그)
```

`results/final/raw/check.json`에서 다시 계산한 Validation 로짓이 학습 때 저장한 값과 같은지 본다(이번 실행은 세 시드 모두 최대 차이 0.0).

## 로컬 CPU 추론용 체크포인트 (사후 실험, 추론 비용)

```bash
kaggle kernels output songyonghwi/nlp-final-exp2-bert -p models/bert --file-pattern '.*ckpt/full_s4[234]/.*'
```

`models/`는 저장소에 올리지 않는다(약 1.3GB). 로컬 fp32 예측은 Kaggle fp16 예측과 전이 세트 160문장에서 모두 같았다(`results/posthoc/cue_ablation.json`의 `kaggle_check`).

## 확인할 것

- `run.json`의 `split_fingerprint`가 `d1cfefdff50a8fb5`, `subsample_fingerprint`가 `f95a072cc9ebe0f3`인지(로컬 분할·표본과 같은지).
- `max_length.json`: 잘리는 Train 문장이 0.1% 이하가 되는 가장 작은 8의 배수.
