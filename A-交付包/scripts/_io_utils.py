# -*- coding: utf-8 -*-
"""统一读表辅助：CSMAR 的 xlsx 前 3 行为表头（英文字段/中文/单位），统一按字符串读入再到下游强转。

说明：CSMAR xlsx 前 3 行为表头说明，统一按字符串读入、由下游显式 cast 类型，
避免自动推断导致前导零丢失或口径错误。
"""
import polars as pl
from openpyxl import load_workbook


def _s(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else str(v)
    return str(v).strip()


def read_xlsx_str(path):
    """读取 CSMAR xlsx：第 0 行为字段名，第 1–2 行为中文/单位说明，数据从第 3 行开始，全部转字符串。"""
    wb = load_workbook(path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    cols = [str(c) for c in rows[0]]
    data = []
    for r in rows[3:]:
        r = list(r)[: len(cols)] + [None] * max(0, len(cols) - len(r))
        data.append([_s(v) for v in r])
    return pl.DataFrame(data, schema=cols, orient="row", strict=False)
