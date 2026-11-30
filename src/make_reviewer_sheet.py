"""Build the blind labeling workbook for the independent reviewer of the transfer set.

Usage:  python -I src/make_reviewer_sheet.py [OUT.xlsx]

The 160 confirmed sentences are shuffled (seed 42) and shown without item ids,
types or gold labels. The reviewer picks one of four labels from a dropdown.
data/transfer/reviewer_key.csv maps the sheet's row numbers back to item ids.
Default output: ../검수/전이세트_검수시트.xlsx (outside the repository).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SEED, TRANSFER  # noqa: E402

CHOICES = ["요청", "질문", "진술", "판단 불가"]
FONT = "Arial"
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")   # light yellow: cells the reviewer fills in
HEAD_FILL = PatternFill("solid", fgColor="D9D9D9")
EXAMPLE_FILL = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def font(size: int = 11, bold: bool = False, italic: bool = False, color: str = "000000") -> Font:
    return Font(name=FONT, size=size, bold=bold, italic=italic, color=color)


def build_guide(ws) -> None:
    ws.title = "안내"
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 62
    ws.column_dimensions["C"].width = 42
    rows = [
        ("AI 비서에게 한 말 160문장: 의도 라벨 붙이기", None, None, "title"),
        (None, None, None, None),
        ("하실 일", None, None, "section"),
        ("'라벨링' 시트의 노란 칸(C열)에서 문장마다 라벨을 하나 고르세요. 160문장을 모두 고르면 끝입니다(약 30분).", None, None, "text"),
        ("확신이 없는 문장은 라벨을 고른 뒤 D열(메모)에 짧게 이유를 남겨 주세요.", None, None, "text"),
        (None, None, None, None),
        ("판단 기준", None, None, "section"),
        ("말의 겉모양(평서문·의문문·명령문)이 아니라, 말하는 사람이 듣는 사람(여기서는 AI 비서)에게 무엇을 바라는지로 고릅니다. "
         "각 문장은 앞뒤 대화 없이 혼자 한 말이라고 생각하세요.", None, None, "text"),
        ("라벨", "뜻", "예시", "header"),
        ("요청", "듣는 사람이 답이 아니라 어떤 행동을 해 주길 바란다. 3i4K 지침은 '~해줄 수 있니' 같은 의문형 부탁을 요청에 넣고, 듣는 사람의 행동을 바라는 소망 표현도 요청에 넣을 수 있다고 본다.", "오늘 온 메일 모두 지워줄 수 있니", "row"),
        ("질문", "듣는 사람이 정보를 알려 주길(답해 주길) 바란다.", "경부 고속도로 지체구간은 어디지", "row"),
        ("진술", "답이나 행동을 바라지 않고 사실, 생각, 감정을 전한다.", "내일 회의는 아침 아홉시에 있을 예정입니다", "row"),
        ("판단 불가", "문장만으로는 위 셋 가운데 하나로 정할 수 없고, 상황을 알아야 정할 수 있다.", "(예시 없음)", "row"),
        ("예시 문장은 3i4K 말뭉치 주석 지침(조원익 외)에 실린 문장이며, 라벨링할 문장에는 들어 있지 않습니다.", None, None, "note"),
        (None, None, None, None),
        ("주의", None, None, "section"),
        ("- 구두점이 없는 것은 일부러 뺀 것입니다.", None, None, "text"),
        ("- 다른 사람과 상의하거나 검색하지 말고, 처음 읽었을 때의 판단으로 고르세요.", None, None, "text"),
        ("- 다 끝나면 파일을 그대로 돌려주세요.", None, None, "text"),
        (None, None, None, None),
        ("검수자 정보", None, None, "section"),
        ("이름", "", None, "input"),
        ("역할표 기재", "", "보고서·README 역할표에 이름을 적어도 될까요? (예/아니오)", "input"),
    ]
    for r, (a, b, c, kind) in enumerate(rows, start=1):
        if kind == "title":
            ws.cell(r, 1, a).font = font(14, bold=True)
        elif kind == "section":
            ws.cell(r, 1, a).font = font(11, bold=True)
        elif kind in ("text", "note"):
            cell = ws.cell(r, 1, a)
            cell.font = font(10, italic=(kind == "note"), color="595959" if kind == "note" else "000000")
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 30 if len(a) > 60 else 16
        elif kind in ("header", "row"):
            for col, v in enumerate((a, b, c), start=1):
                cell = ws.cell(r, col, v)
                cell.font = font(10, bold=(kind == "header"))
                cell.border = BOX
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if kind == "header":
                    cell.fill = HEAD_FILL
            ws.row_dimensions[r].height = 30 if kind == "row" else 16
        elif kind == "input":
            ws.cell(r, 1, a).font = font(10, bold=True)
            inp = ws.cell(r, 2, b)
            inp.fill, inp.border, inp.font = INPUT_FILL, BOX, font(10)
            if c:
                ws.cell(r, 3, c).font = font(9, color="595959")
                dv = DataValidation(type="list", formula1='"예,아니오"', allow_blank=True)
                ws.add_data_validation(dv)
                dv.add(inp)


def build_sheet(ws, items: list[str]) -> None:
    ws.title = "라벨링"
    for col, w in zip("ABCD", (7, 46, 13, 36)):
        ws.column_dimensions[col].width = w
    ws.cell(1, 1, "노란 칸(C열)에서 라벨을 고르세요: 요청 / 질문 / 진술 / 판단 불가. 메모(D열)는 선택입니다. 기준은 '안내' 시트에 있습니다.").font = font(10, bold=True)
    for col, h in enumerate(("번호", "문장", "라벨", "메모 (선택)"), start=1):
        c = ws.cell(3, col, h)
        c.font, c.fill, c.border = font(10, bold=True), HEAD_FILL, BOX
    for col, v in enumerate(("예시", "오늘 온 메일 모두 지워줄 수 있니", "요청", "작성 예시입니다. 라벨링 대상이 아닙니다."), start=1):
        c = ws.cell(4, col, v)
        c.font, c.fill, c.border = font(10, italic=True, color="7F7F7F"), EXAMPLE_FILL, BOX
    first = 5
    for i, text in enumerate(items):
        r = first + i
        ws.cell(r, 1, i + 1).font = font(10)
        ws.cell(r, 2, text).font = font(11)
        lab = ws.cell(r, 3)
        lab.fill = INPUT_FILL
        for col in range(1, 5):
            ws.cell(r, col).border = BOX
    last = first + len(items) - 1
    dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="라벨", error="목록에서 고르세요: " + " / ".join(CHOICES))
    ws.add_data_validation(dv)
    dv.add(f"C{first}:C{last}")
    ws.freeze_panes = ws.cell(first, 1)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "검수" / "전이세트_검수시트.xlsx"
    df = pd.read_csv(TRANSFER / "transfer_set.csv", dtype=str)
    order = df["item_id"].tolist()
    random.Random(SEED).shuffle(order)
    text = dict(zip(df["item_id"], df["text"]))
    pd.DataFrame({"번호": range(1, len(order) + 1), "item_id": order}).to_csv(TRANSFER / "reviewer_key.csv", index=False)

    wb = Workbook()
    build_guide(wb.active)
    build_sheet(wb.create_sheet(), [text[i] for i in order])
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"{len(order)}문장 -> {out}")


if __name__ == "__main__":
    main()
