# -*- coding: utf-8 -*-
"""11 未核实样本严格敏感性分析：剔除 t-1 年报公告日未匹配样本后重训。

做法（终审修正：模型输入与主模型一致）：
  - 以 09 产出的 panel_announce_dates.parquet 中 `timing_ok_lag1` 为是否已核实标记
    （真正表示公告时点已核实的标记；已匹配样本中无晚于决策日记录）
  - 严格核实样本 = 原始建模样本中 t-1 年报公告日已核实的样本（剔除未核实的样本）
  - 剔除后**重新按年切分**（train 2016-2020 / val 2021 / test 2022-2023，不随机），
    并**重新在训练年拟合**缩尾 1%/99%、LR 中位数填补与 z-score 标准化（不沿用原预处理参数）
  - 模型输入与主模型完全一致：
      LR：40 连续特征（中位数填补 + 标准化）+ 40 缺失指示列
      XGB / LightGBM：40 连续特征（缩尾但保留缺失）+ 40 缺失指示列
  - 三个模型沿用 05 已选超参（LR C、XGB max_depth、LGBM num_leaves），不重新调参；
    scale_pos_weight 重新按核实样本训练集计算
  - 输出与主样本同口径的 val/test 指标，对比剔除前后差异
产出：
  - outputs/tables/metrics_unverified_sensitivity.csv
  - outputs/tables/metrics_unverified_sensitivity_compare.csv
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
    log("11 未核实样本严格敏感性分析（剔除 t-1 公告日未核实样本后重训；输入与主模型一致）")
    log("=" * 70)

    # ---- 1. 读取公告日核实标记与原始特征表（40 连续特征，未预处理） ----
    ann = pl.read_parquet(DATA_INTERIM / "panel_announce_dates.parquet")
    feat = pl.read_parquet(DATA_PROCESSED / "features_t1.parquet")
    n0 = feat.shape[0]
    key = ["firm_id", "year"]
    # 优先用 timing_ok_lag1（真正表示"公告日早于决策日"已核实）；无该列时退回 ann_available_lag1
    use_col = "timing_ok_lag1" if "timing_ok_lag1" in ann.columns else "ann_available_lag1"
    ann_k = ann.select(key + [use_col]).rename({use_col: "_ok"})
    merged = feat.join(ann_k, on=key, how="left")
    n_unverified = int(merged.filter(pl.col("_ok") != True).height)
    verified = merged.filter(pl.col("_ok") == True)
    log(f"原始建模样本 {n0} 行；t-1 公告日未核实 {n_unverified} 行；"
        f"严格核实样本 {verified.height} 行（标记列 {use_col}）")

    # ---- 2. 重新按年切分 ----
    df = verified.with_columns(
        pl.when(pl.col("year").is_in(TRAIN_YEARS)).then(pl.lit("train"))
          .when(pl.col("year").is_in(VAL_YEARS)).then(pl.lit("val"))
          .when(pl.col("year").is_in(TEST_YEARS)).then(pl.lit("test"))
          .otherwise(pl.lit("drop")).alias("split")
    ).filter(pl.col("split") != "drop").drop("_ok")

    feat_cols = [c for c in df.columns if c not in ("firm_id", "year", "label", "split")]
    log(f"连续特征列 {len(feat_cols)} 个")

    train = df.filter(pl.col("split") == "train")
    val = df.filter(pl.col("split") == "val")
    test = df.filter(pl.col("split") == "test")
    log(f"重切分: train {train.shape[0]} / val {val.shape[0]} / test {test.shape[0]}")
    for s, d in [("train", train), ("val", val), ("test", test)]:
        log(f"  {s}: 正样本 {int(d['label'].sum())} ({d['label'].mean():.2%})")

    # ---- 3. 重新在训练年拟合预处理参数（缩尾/中位数/标准化），生成缺失指示列 ----
    params = {}
    for c in feat_cols:
        s = train[c].drop_nulls()
        lo = float(s.quantile(WINSOR_LOW, interpolation="linear")) if s.len() > 0 else None
        hi = float(s.quantile(WINSOR_HIGH, interpolation="linear")) if s.len() > 0 else None
        med = float(s.median()) if s.len() > 0 else 0.0
        s_filled = train[c].fill_null(med).clip(lo, hi)
        mu = float(s_filled.mean()); sd = float(s_filled.std(ddof=0)) or 1.0
        params[c] = (lo, hi, med, mu, sd)

    ind_cols = [f"{c}_isna" for c in feat_cols]

    def build_inputs(d):
        """返回 (tree_X, lr_X)：tree_X 保留缺失+缩尾+指示列；lr_X 填补标准化+指示列。"""
        out = d.to_pandas()
        # 树输入：缩尾但保留 NaN（原生处理缺失）+ 缺失指示列
        tree_arr = []
        for c in feat_cols:
            lo, hi, med, mu, sd = params[c]
            col = out[c].to_numpy(dtype=float)
            if lo is not None:
                col = np.clip(col, lo, hi)
            tree_arr.append(col)
        # lr 输入：中位数填补 + 标准化
        lr_arr = []
        for c in feat_cols:
            lo, hi, med, mu, sd = params[c]
            col = out[c].to_numpy(dtype=float)
            col = np.nan_to_num(col, nan=med)
            col = np.clip(col, lo, hi) if lo is not None else col
            lr_arr.append((col - mu) / sd)
        tree_arr = np.column_stack(tree_arr)
        lr_arr = np.column_stack(lr_arr)
        # 缺失指示列（对缩尾前的原始缺失标记）
        ind_arr = np.column_stack([out[c].isna().astype(float).to_numpy() for c in feat_cols])
        tree_X = np.hstack([tree_arr, ind_arr])
        lr_X = np.hstack([lr_arr, ind_arr])
        return tree_X, lr_X

    Xtr_tree, Xtr_lr = build_inputs(train)
    Xva_tree, Xva_lr = build_inputs(val)
    Xte_tree, Xte_lr = build_inputs(test)
    ytr = train["label"].to_numpy().astype(int)
    yva = val["label"].to_numpy().astype(int)
    yte = test["label"].to_numpy().astype(int)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    log(f"树输入维度 {Xtr_tree.shape[1]}（{len(feat_cols)} 连续 + {len(ind_cols)} 指示）")
    log(f"LR 输入维度 {Xtr_lr.shape[1]}（填补标准化 + 指示）")
    log(f"scale_pos_weight={spw:.3f}")

    # ---- 4. 读取已选超参（05 model_selection.csv） ----
    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    full = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["chosen"] == True)]
    def p_of(model):
        return json.loads(full[full["model"] == model]["params"].iloc[0])
    p_lr, p_xgb, p_lgb = p_of("lr"), p_of("xgb"), p_of("lgbm")
    C_lr, d_xgb, l_lgb = p_lr["C"], p_xgb["max_depth"], p_lgb["num_leaves"]
    log(f"沿用已选超参: LR C={C_lr} | XGB max_depth={d_xgb} | LGBM num_leaves={l_lgb}")

    # ---- 5. 重训三模型并评估（输入与主模型一致） ----
    rows = []
    # LR：用 lr 输入（填补标准化 + 指示列）
    lr = LogisticRegression(C=C_lr, max_iter=1000, class_weight="balanced", random_state=SEED, solver="lbfgs")
    lr.fit(Xtr_lr, ytr)
    for split, (y, X) in [("val", (yva, Xva_lr)), ("test", (yte, Xte_lr))]:
        p = lr.predict_proba(X)[:, 1]
        r = {"model": "lr", "split": split, "sample": "verified"}; r.update(metrics(y, p)); rows.append(r)

    # XGB：用 tree 输入（保留缺失 + 指示列）
    xgb = XGBClassifier(n_estimators=1000, max_depth=d_xgb, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                        scale_pos_weight=spw, objective="binary:logistic", eval_metric="aucpr",
                        tree_method="hist", random_state=SEED, n_jobs=4, early_stopping_rounds=50)
    xgb.fit(Xtr_tree, ytr, eval_set=[(Xva_tree, yva)], verbose=False)
    for split, (y, X) in [("val", (yva, Xva_tree)), ("test", (yte, Xte_tree))]:
        p = xgb.predict_proba(X)[:, 1]
        r = {"model": "xgb", "split": split, "sample": "verified"}; r.update(metrics(y, p)); rows.append(r)

    # LGBM：用 tree 输入
    gbm = lgb.LGBMClassifier(n_estimators=1000, num_leaves=l_lgb, learning_rate=0.05,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                             scale_pos_weight=spw, objective="binary", random_state=SEED, n_jobs=4, verbose=-1)
    gbm.fit(Xtr_tree, ytr, eval_set=[(Xva_tree, yva)], eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    for split, (y, X) in [("val", (yva, Xva_tree)), ("test", (yte, Xte_tree))]:
        p = gbm.predict_proba(X)[:, 1]
        r = {"model": "lgbm", "split": split, "sample": "verified"}; r.update(metrics(y, p)); rows.append(r)

    res = pd.DataFrame(rows)
    res.to_csv(OUT_TABLES / "metrics_unverified_sensitivity.csv", index=False)

    # ---- 6. 与主样本指标对比 ----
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
    main_order = sorted(["lr", "xgb", "lgbm"], key=lambda m: -float(main[(main["model"] == m) & (main["split"] == "test")]["pr_auc"].iloc[0]))
    ver_order = sorted(["lr", "xgb", "lgbm"], key=lambda m: -float(res[(res["model"] == m) & (res["split"] == "test")]["pr_auc"].iloc[0]))
    log(f"  主样本 test PR-AUC 排序: {' > '.join(main_order)}")
    log(f"  核实样本 test PR-AUC 排序: {' > '.join(ver_order)}")
    log(f"  排序是否一致: {main_order == ver_order}（若不一致，说明树模型间相对排序对未核实样本敏感）")

    log(f"\n产出: outputs/tables/metrics_unverified_sensitivity.csv")
    (LOGS / "11_unverified_sensitivity.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
