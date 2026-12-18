# -*- coding: utf-8 -*-
"""14 Top-K Recall 扩展：给出 recall 的理论上限（min(1, k/正样本数)）与多个 K 的对照。

背景：测试集正样本率 52.81% 时，Top10%（338 个公司-年）理论上最多覆盖
      338/1787 = 18.91% 的正样本，该指标在温和不平衡下区分度有限。
做法：读已落盘 predictions（{model}_full_t1_{split}.parquet），不重训；
      对每个模型/切分算 top frac（5%/10%/20%/30%/50%）的 recall、precision
      与理论上限 min(1, k/n_pos)
产出：outputs/tables/metrics_topk_extended.csv；logs/14_recall_topk_extended.log
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import OUT_PRED, OUT_TABLES, LOGS  # noqa: E402


def main():
    rows = []
    for m in ["lr", "xgb", "lgbm"]:
        for split in ["val", "test"]:
            d = pl.read_parquet(OUT_PRED / f"{m}_full_t1_{split}.parquet").to_pandas()
            y, p = d["label"].values.astype(int), d["prob"].values.astype(float)
            n, npos = len(y), int(y.sum())
            for frac in (0.05, 0.10, 0.20, 0.30, 0.50):
                k = max(1, int(round(frac * n)))
                idx = np.argsort(-p)[:k]
                rows.append({"model": m, "split": split, "top_frac": frac, "k": k,
                             "n_pos": npos,
                             "recall": round(float(y[idx].sum() / max(npos, 1)), 5),
                             "recall_ceiling": round(min(1.0, k / max(npos, 1)), 5),
                             "precision": round(float(y[idx].mean()), 5)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "metrics_topk_extended.csv", index=False)
    print(out.to_string(index=False))
    (LOGS / "14_recall_topk_extended.log").write_text(out.to_string(index=False), encoding="utf-8")


if __name__ == "__main__":
    main()
