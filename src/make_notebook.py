"""Build and execute notebooks/final_demo.ipynb: the saved results at a glance and the demo.

Usage:  python -I src/make_notebook.py

The notebook trains nothing and does not read Test labels: it loads the result files written by the
scripts (results/), shows the ten judgments, the Test scores, the transfer-set and post-hoc tables, and
runs src/demo.py on example sentences with the frozen models. Needs the models listed in src/demo.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "final_demo.ipynb"

CELLS = [
    ("md", "# 한국어 발화 의도 분류: 결과 요약과 시연\n\n"
           "이 노트북은 모델을 다시 학습하지 않는다. 스크립트가 남긴 결과 파일(`results/`)을 읽어 표로 보여 주고, "
           "동결한 모델과 되묻기 정책으로 문장을 판정한다. 전체 실행 순서는 README의 '실행 방법'에 있다."),
    ("code", "import json, sys\nfrom pathlib import Path\nimport pandas as pd\n"
             "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "sys.path.insert(0, str(ROOT / 'src'))\nR = ROOT / 'results'\npd.set_option('display.max_colwidth', 80)"),
    ("md", "## 가설 판정 10개 (`results/final/judgments.json`)"),
    ("code", "pd.DataFrame(json.loads((R / 'final' / 'judgments.json').read_text()))[['id', 'claim', 'model', 'data', 'stat', 'verdict']]"),
    ("md", "## 실험 2: Test macro-F1과 accuracy (`results/final/exp2_test.json`)"),
    ("code", "e2 = json.loads((R / 'final' / 'exp2_test.json').read_text())\n"
             "pd.DataFrame({k: {'macro-F1': v['macro_f1'], 'accuracy': v['accuracy'], 'macro-F1 (근접 중복 제외)': e2['scores_without_near_dup'][k]['macro_f1']}\n"
             "              for k, v in e2['scores'].items()}).T.round(3)"),
    ("md", "## 실험 5와 사후 실험 1: 간접 문장의 명령 분류율 (`results/posthoc/cue_ablation.json`)"),
    ("code", "c = json.loads((R / 'posthoc' / 'cue_ablation.json').read_text())['cells']\n"
             "rows = {(m, cell): v['command'] for m, cells in c.items() for cell, v in cells.items() if '/indirect/' in cell}\n"
             "s = pd.Series(rows).unstack(0)[['baseline', 'full_s42']]\n"
             "s.index = pd.MultiIndex.from_tuples([tuple(i.split('/')[::2]) for i in s.index], names=['유형', '조건'])\n"
             "s.sort_index().round(2)"),
    ("md", "## 시연: 동결한 모델과 되묻기 정책\n\n명령은 실행, 질문은 답변, 억양 의존이거나 보정 확률이 임계값보다 낮으면 되묻기, 그 밖은 무행동이다."),
    ("code", "import logging, os, warnings\nwarnings.filterwarnings('ignore')\nos.environ['TRANSFORMERS_VERBOSITY'] = 'error'\n"
             "logging.getLogger('torch.distributed.elastic.multiprocessing.redirects').setLevel(logging.ERROR)\n"
             "from transformers.utils import logging as hf_logging\nhf_logging.disable_progress_bar()\n"
             "from demo import Judge, show\nfrom IPython.display import Markdown\njudge = Judge()\n"
             "examples = ['거실 불 좀 꺼줄 수 있어', '거실 불 끄면 좋겠어', '방이 너무 춥네요', '내일 회의 몇 시야', '주말 내내 영화만 봤어', '13일 쪽이 더 좋겠어요']\n"
             "Markdown(show(judge.judge(examples)))"),
]


def main() -> None:
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src) for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
    nbformat.write(nb, OUT)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    print(f"{OUT.relative_to(ROOT)}: {len(nb.cells)} cells, errors {len(errors)}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
