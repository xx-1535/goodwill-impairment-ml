# -*- coding: utf-8 -*-
"""10 LGBM 学习率敏感性：主设定 learning_rate=0.05 与 0.03 的对照。

做法：
  - 读取 features_t1_tree.parquet（与 05 一致的树模型输入）
  - 沿用 05 中选择的 num_leaves 与其余固定超参，只改 learning_rate（0.05 / 0.03）
  - 早停 50 轮（val average_precision），比较最佳迭代轮数与 val/test 指标，
    检查主模型早停轮数偏少是否由学习率设定导致
产出：
  - outputs/tables/metrics_lgbm_lr_sensitivity.csv
  - logs/10_lgbm_lr_sensitivity.log
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_PROCESSED, OUT_TABLES, LOGS, SEED  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def metrics(y, p, top_frac=0.10):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    n = len(y); npos = int(y.sum())
    k = max(1, int(round(top_frac * n)))
    idx = np.argsort(-p)[:k]
    rec = float(y[idx].sum() / max(npos, 1))
    prec = float(y[idx].mean())
    return {"n": n, "pos": npos, "pos_rate": round(npos / n, 4),
            "auc": round(float(roc_auc_score(y, p)), 5),
            "pr_auc": round(float(average_precision_score(y, p)), 5),
            "recall_top10": round(rec, 5), "precision_top10": round(prec, 5),
            "lift_top10": round(prec / max(npos / n, 1e-9), 3)}


def main():
    log("=" * 70); log("10 LGBM 学习率敏感性（0.05 vs 0.03）"); log("=" * 70)
    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    row = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["model"] == "lgbm") & (sel["chosen"] == True)].iloc[0]
    leaves = json.loads(row["params"])["num_leaves"]
    log(f"沿用已选 num_leaves={leaves}")

    df = pl.read_parquet(DATA_PROCESSED / "features_t1_tree.parquet").to_pandas()
    meta = ["firm_id", "year", "label", "split"]
    cols = [c for c in df.columns if c not in meta]
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    ytr, yva, yte = (x["label"].values.astype(int) for x in (tr, va, te))
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

    rows = []
    for lr in (0.05, 0.03):
        clf = lgb.LGBMClassifier(n_estimators=2000, num_leaves=leaves, learning_rate=lr,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 min_child_samples=20, scale_pos_weight=spw, objective="binary",
                                 random_state=SEED, n_jobs=4, verbose=-1)
        clf.fit(tr[cols], ytr, eval_set=[(va[cols], yva)], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iter = int(clf.best_iteration_)
        log(f"lr={lr}: best_iteration={best_iter}")
        for split_name, X, y in [("val", va[cols], yva), ("test", te[cols], yte)]:
            r = {"learning_rate": lr, "num_leaves": leaves, "n_estimators_best": best_iter,
                 "split": split_name}
            r.update(metrics(y, clf.predict_proba(X)[:, 1]))
            rows.append(r)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "metrics_lgbm_lr_sensitivity.csv", index=False)
    log("\n学习率敏感性（metrics_lgbm_lr_sensitivity）:\n", out.to_string(index=False))
    (LOGS / "10_lgbm_lr_sensitivity.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
