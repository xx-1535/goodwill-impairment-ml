# -*- coding: utf-8 -*-
"""08 敏感性分析：把 vam_completion（业绩承诺完成率）加回特征集后重新训练，检验其影响。

背景（终审修正）：vam_completion 因①原始 ActPerform 缺失被误当 0、②披露时点未验证，
不作为主模型正式特征。本脚本把 vam_completion 的 t-1 单年值与 3 年滚动值（及其缺失指示列）
加回到主模型特征集，重训三模型，与主模型（不含 vam_completion）对比，证明其影响很小。

做法：
  - 从 panel_base 构造 vam_completion_t1 / vam_completion_t1_3yr（与 03 相同对齐规则：
    单年 shift(1) 且 gap==1；滚动 rolling(3,min_samples=3) 再 shift(1)）
  - join 到已保存的 features_t1_tree / features_t1_lr，得到"含 vam_completion"的特征集
  - 沿用 05 选出的超参（LR C、XGB max_depth、LGBM num_leaves），不重新调参、不改切分与预处理
  - 输出 val/test 的 AUC、PR-AUC 等，与主模型（05 主结果，无 vam_completion）对比
产出：
  - outputs/tables/metrics_sensitivity_vam.csv
  - logs/08_sensitivity_vam.log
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
from _config import DATA_INTERIM, DATA_PROCESSED, OUT_TABLES, LOGS, SEED  # noqa: E402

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


def build_vam_features():
    """从 panel_base 构造 vam_completion 的 t-1 特征（单年 + 3 年滚动）。"""
    base = pl.read_parquet(DATA_INTERIM / "panel_base.parquet").sort(["firm_id", "year"])
    base = base.with_columns([
        pl.col("year").shift(1).over("firm_id").alias("_yp"),
        pl.col("year").shift(2).over("firm_id").alias("_yp2"),
        pl.col("year").shift(3).over("firm_id").alias("_yp3"),
    ])
    # 单年 t-1：要求 year-1 相邻（gap==1）
    base = base.with_columns(
        pl.when(pl.col("_yp") == pl.col("year") - 1)
          .then(pl.col("vam_completion").shift(1).over("firm_id"))
          .otherwise(None).alias("vam_completion_t1")
    )
    # 3 年滚动：rolling(3, min_samples=3) 再 shift(1)；要求 year-1..year-3 连续
    roll = pl.col("vam_completion").rolling_mean(window_size=3, min_samples=3).over("firm_id")
    base = base.with_columns(
        pl.when((pl.col("_yp") == pl.col("year") - 1)
                & (pl.col("_yp2") == pl.col("year") - 2)
                & (pl.col("_yp3") == pl.col("year") - 3))
          .then(roll.shift(1).over("firm_id"))
          .otherwise(None).alias("vam_completion_t1_3yr")
    )
    return base.select(["firm_id", "year", "vam_completion_t1", "vam_completion_t1_3yr"])


def main():
    log("=" * 70); log("08 敏感性分析：加回 vam_completion 特征后重训（对照主模型无此特征）"); log("=" * 70)

    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    full = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["chosen"] == True)]

    def params_of(model):
        return json.loads(full[full["model"] == model]["params"].iloc[0])

    p_lr, p_xgb, p_lgb = params_of("lr"), params_of("xgb"), params_of("lgbm")
    C_lr, d_xgb, l_lgb = p_lr["C"], p_xgb["max_depth"], p_lgb["num_leaves"]
    log(f"沿用已选超参: LR C={C_lr} | XGB max_depth={d_xgb} | LGBM num_leaves={l_lgb}")

    vam_feats = build_vam_features()
    new_cols = ["vam_completion_t1", "vam_completion_t1_3yr"]
    n_vam_avail = int(vam_feats.filter(pl.col("vam_completion_t1").is_not_null()).height)
    log(f"vam_completion t-1 非空样本 {n_vam_avail} 条（其余保留缺失+指示列）")

    rows = []
    for flavor in ("tree", "lr"):
        df = pl.read_parquet(DATA_PROCESSED / f"features_t1_{flavor}.parquet")
        # 加回 vam_completion 两列 + 缺失指示列
        df = df.join(vam_feats, on=["firm_id", "year"], how="left")
        df = df.with_columns([
            pl.col("vam_completion_t1").is_null().cast(pl.Int8).alias("vam_completion_t1_isna"),
            pl.col("vam_completion_t1_3yr").is_null().cast(pl.Int8).alias("vam_completion_t1_3yr_isna"),
        ])
        df = df.to_pandas()
        meta = {"firm_id", "year", "label", "split"}
        # 主模型特征（不含 vam_completion 三列）；new_cols 及其指示列是"加回"的对象，须从 base 中排除
        feat_base = [c for c in df.columns if c not in meta and not c.endswith("_isna") and c not in new_cols]
        ind_base = [c for c in df.columns if c.endswith("_isna") and c not in ("vam_completion_t1_isna", "vam_completion_t1_3yr_isna")]
        feat_with = feat_base + new_cols
        ind_with = ind_base + ["vam_completion_t1_isna", "vam_completion_t1_3yr_isna"]
        log(f"[{flavor}] 主特征 {len(feat_base)} + 指示 {len(ind_base)}；加回后 {len(feat_with)} + {len(ind_with)}")

        tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
        ytr = tr["label"].values.astype(int)
        yva = va["label"].values.astype(int)
        yte = te["label"].values.astype(int)
        spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

        for variant, cols in [("main_no_vam", feat_base + ind_base), ("add_vam_completion", feat_with + ind_with)]:
            Xtr, Xva, Xte = tr[cols], va[cols], te[cols]
            if flavor == "lr":
                # LR 需无缺失：加回的 vam_completion 列用训练年中位数填补 + 标准化（仅训练年拟合）
                if variant == "add_vam_completion":
                    for c in new_cols:
                        med = float(tr[c].median())
                        mu = float(tr[c].mean())
                        sd = float(tr[c].std(ddof=0)) or 1.0
                        for X in (Xtr, Xva, Xte):
                            X[c] = (X[c].fillna(med) - mu) / sd
                m = LogisticRegression(C=C_lr, max_iter=1000, class_weight="balanced",
                                       random_state=SEED, solver="lbfgs").fit(Xtr, ytr)
                fitted = {"lr": m}
            else:
                mx = XGBClassifier(n_estimators=1000, max_depth=d_xgb, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                   scale_pos_weight=spw, objective="binary:logistic",
                                   eval_metric="aucpr", tree_method="hist", random_state=SEED,
                                   n_jobs=4, early_stopping_rounds=50)
                mx.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
                ml = lgb.LGBMClassifier(n_estimators=1000, num_leaves=l_lgb, learning_rate=0.05,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                        min_child_samples=20, scale_pos_weight=spw, objective="binary",
                                        random_state=SEED, n_jobs=4, verbose=-1)
                ml.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                       callbacks=[lgb.early_stopping(50, verbose=False)])
                fitted = {"xgb": mx, "lgbm": ml}

            for mtype, mm in fitted.items():
                for split_name, XX, yy in [("val", Xva, yva), ("test", Xte, yte)]:
                    r = {"model": mtype, "variant": variant, "split": split_name}
                    r.update(metrics(yy, mm.predict_proba(XX)[:, 1]))
                    rows.append(r)

    out = pd.DataFrame(rows)
    order_m = {"lr": 0, "xgb": 1, "lgbm": 2}
    order_s = {"val": 0, "test": 1}
    out["_m"] = out["model"].map(order_m); out["_s"] = out["split"].map(order_s)
    out = out.sort_values(["_m", "variant", "_s"]).drop(columns=["_m", "_s"])
    out.to_csv(OUT_TABLES / "metrics_sensitivity_vam.csv", index=False)
    log("\n敏感性分析（metrics_sensitivity_vam）:\n", out.to_string(index=False))

    for (m, s), g in out.groupby(["model", "split"]):
        a = float(g[g["variant"] == "main_no_vam"]["pr_auc"].iloc[0])
        b = float(g[g["variant"] == "add_vam_completion"]["pr_auc"].iloc[0])
        log(f"  {m}/{s}: PR-AUC main(无vam)={a:.4f} → 加回vam={b:.4f} (差 {b - a:+.4f})")
    (LOGS / "08_sensitivity_vam.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
