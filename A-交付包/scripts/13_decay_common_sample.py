# -*- coding: utf-8 -*-
"""13 时间衰减共同样本对照：剔除 t-2 特征不可得的训练年（2016/2017）后重训 t-2 模型。

背景：06 的 metrics_decay.csv 中 t-2 模型的训练集为 2016–2020，但 2016/2017
      两行的 t-2 特征（需 2014 及以前数据，3 年滚动窗更早）不可得，t-2 模型
      实际可用训练行数少于 t-1 模型，t-1 相对 t-2 的领先可能部分来自训练样本量差。
做法：
  - 读 features_t{k}_{flavor}.parquet，两套特征的训练均限定 2018–2020（共同样本）
  - 沿用 model_selection.csv 已选超参（LR 的 C/class_weight、XGB 的 max_depth、
    LGBM 的 num_leaves）；树模型 val 早停照旧（n_estimators=1000, patience=50，同 05）
  - val 2021 / test 2022–2023 评价，比较 t-1 vs t-2 的 PR-AUC
  - 注：LR 的标准化参数沿用 04 在训练年（full）上拟合的结果，不随本对照重拟合
产出：outputs/tables/metrics_decay_common_sample.csv；logs/13_decay_common_sample.log
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_PROCESSED, OUT_TABLES, LOGS, SEED  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def metrics(y, p):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    return {"n": len(y), "pos": int(y.sum()),
            "auc": round(float(roc_auc_score(y, p)), 5),
            "pr_auc": round(float(average_precision_score(y, p)), 5)}


def main():
    log("=" * 70)
    log("13 时间衰减共同样本对照（train 2018–2020，t-1 vs t-2）")
    log("=" * 70)
    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")

    def chosen(m):
        r = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["model"] == m) & (sel["chosen"] == True)].iloc[0]
        return json.loads(r["params"])

    P = {m: chosen(m) for m in ("lr", "xgb", "lgbm")}
    log("已选超参:", {m: {k: v for k, v in P[m].items() if k in ("C", "class_weight", "max_depth", "num_leaves")}
                    for m in P})

    rows = []
    for name in ("lr", "xgb", "lgbm"):
        flavor = "lr" if name == "lr" else "tree"
        for k in (1, 2):
            d = pl.read_parquet(DATA_PROCESSED / f"features_t{k}_{flavor}.parquet").to_pandas()
            meta = {"firm_id", "year", "label", "split"}
            cols = [c for c in d.columns if c not in meta]
            tr = d[(d["split"] == "train") & (d["year"] >= 2018)]
            va = d[d["split"] == "val"]; te = d[d["split"] == "test"]
            Xtr, ytr = tr[cols], tr["label"].values.astype(int)
            yva, yte = va["label"].values.astype(int), te["label"].values.astype(int)
            spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
            log(f"\n{name} t-{k}: train(2018–2020)={len(tr)} 行, 正样本 {int(ytr.sum())} ({ytr.mean():.2%}), "
                f"val={len(va)}, test={len(te)}")

            if name == "lr":
                clf = LogisticRegression(C=P[name]["C"], max_iter=1000,
                                         class_weight=P[name]["class_weight"],
                                         random_state=SEED, solver="lbfgs")
                clf.fit(Xtr, ytr)
            elif name == "xgb":
                clf = XGBClassifier(n_estimators=1000, max_depth=P[name]["max_depth"], learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                    scale_pos_weight=spw, objective="binary:logistic",
                                    eval_metric="aucpr", tree_method="hist",
                                    random_state=SEED, n_jobs=4, early_stopping_rounds=50)
                clf.fit(Xtr, ytr, eval_set=[(va[cols], yva)], verbose=False)
                log(f"  XGB best_iter={int(clf.best_iteration) + 1}")
            else:
                clf = lgb.LGBMClassifier(n_estimators=1000, num_leaves=P[name]["num_leaves"],
                                         learning_rate=0.05, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.8, min_child_samples=20,
                                         scale_pos_weight=spw, objective="binary",
                                         random_state=SEED, n_jobs=4, verbose=-1)
                clf.fit(Xtr, ytr, eval_set=[(va[cols], yva)], eval_metric="average_precision",
                        callbacks=[lgb.early_stopping(50, verbose=False)])
                log(f"  LGBM best_iter={int(clf.best_iteration_)}")

            for sname, part, y in (("val", va, yva), ("test", te, yte)):
                r = {"model": name, "k": k, "split": sname, "train_rows": len(tr)}
                r.update(metrics(y, clf.predict_proba(part[cols])[:, 1]))
                rows.append(r)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "metrics_decay_common_sample.csv", index=False)
    log("\n共同样本下的时间衰减（metrics_decay_common_sample）:\n", out.to_string(index=False))
    (LOGS / "13_decay_common_sample.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
