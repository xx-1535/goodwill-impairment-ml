# -*- coding: utf-8 -*-
"""11 未核实样本严格敏感性分析：剔除 t-1 年报公告日未匹配样本后重训。

做法（终审任务5，方案 B 的严格版）：
  - 以 09 产出的 panel_announce_dates.parquet 中 `ann_available_lag1` 为是否已核实标记
  - 严格核实样本 = 原始建模样本中 t-1 年报公告日可匹配的样本（剔除未匹配的 lag1_missing 条）
  - 剔除后**重新按年切分**（train 2016-2020 / val 2021 / test 2022-2023，不随机），
    并**重新在训练年拟合**缩尾 1%/99%、LR 中位数填补与 z-score 标准化（不沿用原预处理参数）
  - 三个模型沿用 05 已选超参（LR C、XGB max_depth、LGBM num_leaves），不重新调参
  - 输出与主样本同口径的 val/test 指标，对比剔除前后差异
产出：
  - outputs/tables/metrics_unverified_sensitivity.csv
  - logs/11_unverified_sensitivity.log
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
from _config import (DATA_PROCESSED, DATA_INTERIM, OUT_TABLES, LOGS, SEED,
                     TRAIN_YEARS, VAL_YEARS, TEST_YEARS, WINSOR_LOW, WINSOR_HIGH)  # noqa: E402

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
    log("=" * 70)
    log("11 未核实样本严格敏感性分析（剔除 t-1 公告日未匹配样本后重训）")
    log("=" * 70)

    # ---- 1. 读取 t-1 公告日核实标记与特征表 ----
    ann = pl.read_parquet(DATA_INTERIM / "panel_announce_dates.parquet")
    feat = pl.read_parquet(DATA_PROCESSED / "features_t1.parquet")
    n0 = feat.shape[0]
    # 标记：ann_available_lag1 为 True 表示 t-1 年报公告日可匹配（已核实）
    key = ["firm_id", "year"]
    ann_k = ann.select(key + ["ann_available_lag1"])
    merged = feat.join(ann_k, on=key, how="left")
    n_unverified = int(merged.filter(~pl.col("ann_available_lag1")).height)
    verified = merged.filter(pl.col("ann_available_lag1") == True)
    log(f"原始建模样本 {n0} 行；t-1 公告日未核实 {n_unverified} 行；"
        f"严格核实样本 {verified.shape[0]} 行（剔除未核实后）")

    # ---- 2. 重新按年切分 ----
    df = verified.with_columns(
        pl.when(pl.col("year").is_in(TRAIN_YEARS)).then(pl.lit("train"))
          .when(pl.col("year").is_in(VAL_YEARS)).then(pl.lit("val"))
          .when(pl.col("year").is_in(TEST_YEARS)).then(pl.lit("test"))
          .otherwise(pl.lit("drop")).alias("split")
    ).filter(pl.col("split") != "drop")

    feat_cols = [c for c in df.columns if c not in ("firm_id", "year", "label", "split", "ann_available_lag1")]
    log(f"特征列 {len(feat_cols)} 个")

    train = df.filter(pl.col("split") == "train")
    val = df.filter(pl.col("split") == "val")
    test = df.filter(pl.col("split") == "test")
    log(f"重切分: train {train.shape[0]} / val {val.shape[0]} / test {test.shape[0]}")
    for s, d in [("train", train), ("val", val), ("test", test)]:
        log(f"  {s}: 正样本 {int(d['label'].sum())} ({d['label'].mean():.2%})")

    # ---- 3. 重新在训练年拟合预处理参数 ----
    params = {}
    for c in feat_cols:
        s = train[c].drop_nulls()
        lo = float(s.quantile(WINSOR_LOW, interpolation="linear")) if s.len() > 0 else None
        hi = float(s.quantile(WINSOR_HIGH, interpolation="linear")) if s.len() > 0 else None
        med = float(s.median()) if s.len() > 0 else 0.0
        s_filled = train[c].fill_null(med).clip(lo, hi)
        mu = float(s_filled.mean()); sd = float(s_filled.std(ddof=0)) or 1.0
        params[c] = (lo, hi, med, mu, sd)

    # ---- 4. 读取已选超参（05 model_selection.csv） ----
    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    full = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["chosen"] == True)]
    def p_of(model):
        return json.loads(full[full["model"] == model]["params"].iloc[0])
    p_lr, p_xgb, p_lgb = p_of("lr"), p_of("xgb"), p_of("lgbm")
    C_lr, d_xgb, l_lgb = p_lr["C"], p_xgb["max_depth"], p_lgb["num_leaves"]
    log(f"沿用已选超参: LR C={C_lr} | XGB max_depth={d_xgb} | LGBM num_leaves={l_lgb}")

    # ---- 5. 构造输入矩阵（缩尾 + 中位数填补 + 标准化，仅训练年拟合参数） ----
    def build_X(d):
        out = d.to_pandas()
        X = np.zeros((out.shape[0], len(feat_cols)))
        for j, c in enumerate(feat_cols):
            lo, hi, med, mu, sd = params[c]
            col = out[c].to_numpy(dtype=float)
            col = np.nan_to_num(col, nan=med)
            col = np.clip(col, lo, hi) if lo is not None else col
            X[:, j] = (col - mu) / sd
        return X

    Xtr = build_X(train); ytr = train["label"].to_numpy().astype(int)
    Xva = build_X(val);  yva = val["label"].to_numpy().astype(int)
    Xte = build_X(test); yte = test["label"].to_numpy().astype(int)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    log(f"scale_pos_weight={spw:.3f}")

    # ---- 6. 重训三模型并评估 ----
    rows = []
    # LR（balanced，主口径）
    lr = LogisticRegression(C=C_lr, max_iter=1000, class_weight="balanced", random_state=SEED, solver="lbfgs")
    lr.fit(Xtr, ytr)
    for split, (y, X) in [("val", (yva, Xva)), ("test", (yte, Xte))]:
        p = lr.predict_proba(X)[:, 1]
        r = {"model": "lr", "split": split, "sample": "verified"}; r.update(metrics(y, p)); rows.append(r)

    # XGB
    xgb = XGBClassifier(n_estimators=500, max_depth=d_xgb, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                        scale_pos_weight=spw, objective="binary:logistic", eval_metric="aucpr",
                        tree_method="hist", random_state=SEED, n_jobs=4, early_stopping_rounds=50)
    xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    for split, (y, X) in [("val", (yva, Xva)), ("test", (yte, Xte))]:
        p = xgb.predict_proba(X)[:, 1]
        r = {"model": "xgb", "split": split, "sample": "verified"}; r.update(metrics(y, p)); rows.append(r)

    # LGBM
    gbm = lgb.LGBMClassifier(n_estimators=500, num_leaves=l_lgb, learning_rate=0.05,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                             scale_pos_weight=spw, objective="binary", random_state=SEED, n_jobs=4, verbose=-1)
    gbm.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    for split, (y, X) in [("val", (yva, Xva)), ("test", (yte, Xte))]:
        p = gbm.predict_proba(X)[:, 1]
        r = {"model": "lgbm", "split": split, "sample": "verified"}; r.update(metrics(y, p)); rows.append(r)

    res = pd.DataFrame(rows)
    res.to_csv(OUT_TABLES / "metrics_unverified_sensitivity.csv", index=False)

    # ---- 7. 与主样本指标对比 ----
    main = pd.read_csv(OUT_TABLES / "metrics_main.csv")
    log("\n严格核实样本敏感性（对比主样本 test PR-AUC）:")
    cmp = []
    for m in ["lr", "xgb", "lgbm"]:
        main_test = float(main[(main["model"] == m) & (main["split"] == "test")]["pr_auc"].iloc[0])
        ver_test = float(res[(res["model"] == m) & (res["split"] == "test")]["pr_auc"].iloc[0])
        cmp.append({"model": m, "main_test_pr_auc": main_test, "verified_test_pr_auc": ver_test,
                    "delta": round(ver_test - main_test, 5)})
        log(f"  {m}: 主样本 {main_test:.5f} → 核实样本 {ver_test:.5f} (差 {ver_test - main_test:+.5f})")
    pd.DataFrame(cmp).to_csv(OUT_TABLES / "metrics_unverified_sensitivity_compare.csv", index=False)

    # 排序变化说明：主样本与严格核实样本下，两种树模型的相对排序可能反转，须如实报告
    def _rank(df, m):
        return df[df["model"] == m].iloc[0]["test_pr_auc"]
    main_order = sorted(["lr", "xgb", "lgbm"], key=lambda m: -float(main[(main["model"] == m) & (main["split"] == "test")]["pr_auc"].iloc[0]))
    ver_order = sorted(["lr", "xgb", "lgbm"], key=lambda m: -float(res[(res["model"] == m) & (res["split"] == "test")]["pr_auc"].iloc[0]))
    log(f"  主样本 test PR-AUC 排序: {' > '.join(main_order)}")
    log(f"  核实样本 test PR-AUC 排序: {' > '.join(ver_order)}")
    log(f"  排序是否一致: {main_order == ver_order}（若不一致，说明树模型间相对排序对未核实样本敏感）")

    log(f"\n产出: outputs/tables/metrics_unverified_sensitivity.csv")
    (LOGS / "11_unverified_sensitivity.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
