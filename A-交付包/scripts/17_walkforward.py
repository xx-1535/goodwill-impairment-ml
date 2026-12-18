# -*- coding: utf-8 -*-
"""17 滚动起点检验（walk-forward）：train 2016–2019 / val 2020 / test 2021。

背景：主结果只有一次时间外测试（2022–2023）。本脚本用 2021（原 pipeline 中的
      验证年，从未当过测试集）做一次真正的样本外检验，考察跨期稳定性。
做法（严谨版）：
  - 读 features_t1.parquet（原始尺度），新切分；缩尾 1%/99%、中位数填补、
    z-score 全部只在新的训练年（2016–2019）内重新拟合，不沿用 04 的参数
    （04 的参数拟合含 2020 年，直接用于本切分会把 val 年信息泄进预处理）
  - 超参沿用 model_selection.csv 已选值；树模型在 val 2020 上早停
  - 与主结果（test 2022–2023）并表，观察排名与量级是否稳定
参考：scripts/04_split_preprocess.py（预处理逻辑）、05（训练函数）
产出：
  - outputs/tables/metrics_walkforward.csv
  - outputs/tables/walkforward_preprocess_params.csv
  - outputs/predictions/{m}_wf_t1_2021.parquet
  - logs/17_walkforward.log
"""
import sys
import json
import warnings
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_PROCESSED, OUT_TABLES, OUT_PRED, LOGS, SEED, WINSOR_LOW, WINSOR_HIGH  # noqa: E402

warnings.filterwarnings("ignore")
LOG = []

WF_TRAIN = list(range(2016, 2020))   # 2016-2019
WF_VAL = [2020]
WF_TEST = [2021]


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


_spec = importlib.util.spec_from_file_location("m05", Path(__file__).parent / "05_train_models.py")
m05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m05)


def metrics(y, p):
    return {"auc": round(float(roc_auc_score(y, p)), 5),
            "pr_auc": round(float(average_precision_score(y, p)), 5)}


def main():
    log("=" * 70)
    log("17 滚动起点检验（train 2016–2019 / val 2020 / test 2021）")
    log("=" * 70)

    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    P = {}
    for m in ("lr", "xgb", "lgbm"):
        r = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["model"] == m) & (sel["chosen"] == True)].iloc[0]
        P[m] = json.loads(r["params"])
    log("沿用已选超参:", {m: {k: v for k, v in P[m].items() if k in ("C", "class_weight", "max_depth", "num_leaves")}
                        for m in P})

    # ---- 切分 + 训练年内重新拟合预处理（缩尾/填补/标准化，同 04 逻辑） ----
    df = pl.read_parquet(DATA_PROCESSED / "features_t1.parquet")
    df = df.with_columns(
        pl.when(pl.col("year").is_in(WF_TRAIN)).then(pl.lit("train"))
          .when(pl.col("year").is_in(WF_VAL)).then(pl.lit("val"))
          .when(pl.col("year").is_in(WF_TEST)).then(pl.lit("test"))
          .otherwise(pl.lit("drop")).alias("split"))
    df = df.filter(pl.col("split") != "drop")
    feat_cols = [c for c in df.columns if c not in ("firm_id", "year", "label", "split")]
    df = df.with_columns([(pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_isna")) for c in feat_cols])
    ind_cols = [f"{c}_isna" for c in feat_cols]
    train = df.filter(pl.col("split") == "train")
    log(f"切分：train {train.shape[0]} 行（{WF_TRAIN}）/ val 2020 / test 2021；{len(feat_cols)} 特征")

    params = []
    for c in feat_cols:
        s = train[c].drop_nulls()
        lo = float(s.quantile(WINSOR_LOW, interpolation="linear")) if s.len() > 0 else None
        hi = float(s.quantile(WINSOR_HIGH, interpolation="linear")) if s.len() > 0 else None
        med = float(s.median()) if s.len() > 0 else 0.0
        s_f = train[c].fill_null(med).clip(lo, hi)
        mu = float(s_f.mean()); sd = float(s_f.std(ddof=0))
        if not sd or sd == 0:
            sd = 1.0
        params.append({"feature": c, "winsor_lo": lo, "winsor_hi": hi, "train_median": med,
                       "train_mean": mu, "train_std": sd})
    pl.DataFrame(params).write_csv(OUT_TABLES / "walkforward_preprocess_params.csv")

    clip = [pl.col(p["feature"]).clip(p["winsor_lo"], p["winsor_hi"]).alias(p["feature"])
            for p in params if p["winsor_lo"] is not None]
    df = df.with_columns(clip)
    keep = ["firm_id", "year", "label", "split"]
    tree_df = df.select(keep + feat_cols + ind_cols)
    lr_df = df.with_columns([(((pl.col(p["feature"]).fill_null(p["train_median"]) - p["train_mean"]) / p["train_std"])
                              ).alias(p["feature"]) for p in params]).select(keep + feat_cols + ind_cols)

    def split_xy(d):
        dd = d.to_pandas()
        cols = [c for c in dd.columns if c not in keep]
        tr = dd[dd["split"] == "train"]; va = dd[dd["split"] == "val"]; te = dd[dd["split"] == "test"]
        return (tr[cols], tr["label"].values.astype(int), va[cols], va["label"].values.astype(int),
                te[cols], te["label"].values.astype(int), te[["firm_id", "year"]])

    Xtr, ytr, Xva, yva, Xte, yte, mte = split_xy(tree_df)
    Xtr_l, ytr_l, Xva_l, yva_l, Xte_l, yte_l, mte_l = split_xy(lr_df)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    log(f"train {len(ytr)} 行 正样本 {ytr.mean():.2%}；val {len(yva)} 正 {yva.mean():.2%}；"
        f"test {len(yte)} 正 {yte.mean():.2%}；scale_pos_weight={spw:.3f}")

    rows = []
    # LR
    c, _ = m05.fit_lr(Xtr_l, ytr_l, Xva_l, yva_l, C=P["lr"]["C"],
                      balanced=(P["lr"]["class_weight"] == "balanced"))
    p = c.predict_proba(Xte_l)[:, 1]
    rows.append({"model": "lr", "split_scheme": "walkforward", "test_years": "2021",
                 "n": len(yte), "pos": int(yte.sum()), **metrics(yte, p)})
    m05.save_preds(mte_l, yte_l, p, OUT_PRED / "lr_wf_t1_2021.parquet")
    log(f"LR test2021 PR-AUC={rows[-1]['pr_auc']:.4f} AUC={rows[-1]['auc']:.4f}")

    # XGB
    c, prm = m05.fit_xgb(Xtr, ytr, Xva, yva, max_depth=P["xgb"]["max_depth"], spw=spw)
    p = c.predict_proba(Xte)[:, 1]
    rows.append({"model": "xgb", "split_scheme": "walkforward", "test_years": "2021",
                 "n": len(yte), "pos": int(yte.sum()), "best_iter": prm["n_estimators"], **metrics(yte, p)})
    m05.save_preds(mte, yte, p, OUT_PRED / "xgb_wf_t1_2021.parquet")
    log(f"XGB best_iter={prm['n_estimators']} test2021 PR-AUC={rows[-1]['pr_auc']:.4f} AUC={rows[-1]['auc']:.4f}")

    # LGBM
    c, prm = m05.fit_lgbm(Xtr, ytr, Xva, yva, num_leaves=P["lgbm"]["num_leaves"], spw=spw)
    p = c.predict_proba(Xte)[:, 1]
    rows.append({"model": "lgbm", "split_scheme": "walkforward", "test_years": "2021",
                 "n": len(yte), "pos": int(yte.sum()), "best_iter": prm["n_estimators"], **metrics(yte, p)})
    m05.save_preds(mte, yte, p, OUT_PRED / "lgbm_wf_t1_2021.parquet")
    log(f"LGBM best_iter={prm['n_estimators']} test2021 PR-AUC={rows[-1]['pr_auc']:.4f} AUC={rows[-1]['auc']:.4f}")

    # ---- 与主结果（test 2022–2023，metrics_main）并表 ----
    mm = pd.read_csv(OUT_TABLES / "metrics_main.csv")
    base = mm[(mm["k"] == 1) & (mm["variant"].isna() | (mm["variant"] == "full")) & (mm["split"] == "test") &
              (mm["model"].isin(["lr", "xgb", "lgbm"]))][["model", "split", "auc", "pr_auc"]].copy()
    base["split_scheme"] = "main"
    base["test_years"] = "2022-2023"
    wf = pd.DataFrame(rows)[["model", "split_scheme", "test_years", "n", "pos", "auc", "pr_auc"]]
    cmp = pd.concat([base[["model", "split_scheme", "test_years", "auc", "pr_auc"]],
                     wf[["model", "split_scheme", "test_years", "auc", "pr_auc"]]], ignore_index=True)
    cmp.to_csv(OUT_TABLES / "metrics_walkforward.csv", index=False)
    log("\n滚动起点 vs 主结果（metrics_walkforward）:\n", cmp.sort_values(["model", "split_scheme"]).to_string(index=False))

    (LOGS / "17_walkforward.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
