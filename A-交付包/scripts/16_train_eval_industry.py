# -*- coding: utf-8 -*-
"""16 含行业特征的训练与评估：全量+行业 vs 原全量（配对 Bootstrap 增量检验）。

做法：
  - 读 features_t1_ind_{tree,lr}.parquet（38 特征 + 3 行业特征 + 41 指示列，
    预处理参数由 15 在训练年拟合，与本脚本无关）
  - 超参沿用 model_selection.csv 中 k=1 / variant=full / chosen=True 的已选值
    （LR 的 C 与 class_weight、XGB 的 max_depth、LGBM 的 num_leaves），不重新调参；
    树模型 val 早停照旧（n_estimators=1000, patience=50）
  - 与原全量模型（outputs/predictions/{m}_full_t1_test.parquet，来自 05/06）比较：
    val/test 指标表 + 按公司聚类的成对 Bootstrap（B=1000，同一批公司重抽样，
    差值 = 含行业 − 原全量）→ 行业特征增量是否显著
  - LGBM 特征重要性（含行业特征）落盘，供解释
参考：scripts/05_train_models.py、06_evaluate.py 的聚类 Bootstrap 约定
产出：
  - outputs/predictions/{lr,xgb,lgbm}_fullind_t1_{val,test}.parquet
  - outputs/tables/metrics_industry_main{SUFFIX}.csv、metrics_industry_bootstrap{SUFFIX}.csv
  - outputs/tables/feature_importance_lgbm_ind{SUFFIX}.csv
  - logs/16_train_eval_industry{SUFFIX}.log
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
from _config import DATA_PROCESSED, OUT_TABLES, OUT_PRED, LOGS, SEED  # noqa: E402

# 可选参数：粒度标签（如 `python 16_train_eval_industry.py cls2` 跑大类粒度对照；
# 无参数 = 主交付的门类粒度，行为与之前完全一致）
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
SUFFIX = f"_{TAG}" if TAG else ""

warnings.filterwarnings("ignore")
LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


# 复用 05 的训练函数（不复制代码，避免两处实现漂移）
_spec = importlib.util.spec_from_file_location("m05", Path(__file__).parent / "05_train_models.py")
m05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m05)


def chosen_params():
    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    out = {}
    for m in ("lr", "xgb", "lgbm"):
        r = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["model"] == m) & (sel["chosen"] == True)].iloc[0]
        out[m] = json.loads(r["params"])
    log("沿用已选超参:", {m: {k: v for k, v in out[m].items()
                              if k in ("C", "class_weight", "max_depth", "num_leaves")} for m in out})
    return out


def metrics(y, p):
    return {"auc": round(float(roc_auc_score(y, p)), 5),
            "pr_auc": round(float(average_precision_score(y, p)), 5)}


def main():
    log("=" * 70)
    log("16 含行业特征的训练与评估（全量+行业 vs 原全量）")
    log("=" * 70)
    P = chosen_params()

    df_tree = pl.read_parquet(DATA_PROCESSED / f"features_t1_ind_tree{SUFFIX}.parquet").to_pandas()
    df_lr = pl.read_parquet(DATA_PROCESSED / f"features_t1_ind_lr{SUFFIX}.parquet").to_pandas()
    meta = {"firm_id", "year", "label", "split"}

    def cols_of(df):
        feat = [c for c in df.columns if c not in meta and not c.endswith("_isna")]
        ind = [c for c in df.columns if c.endswith("_isna")]
        return feat + ind

    ct, cl = cols_of(df_tree), cols_of(df_lr)
    log(f"特征列 tree {len(ct)} / lr {len(cl)}（含 41 指示列）")

    def split_xy(df, cols):
        tr = df[df["split"] == "train"]; va = df[df["split"] == "val"]; te = df[df["split"] == "test"]
        return (tr[cols], tr["label"].values.astype(int), va[cols], va["label"].values.astype(int),
                te[cols], te["label"].values.astype(int), tr[["firm_id", "year"]], va[["firm_id", "year"]],
                te[["firm_id", "year"]])

    Xtr, ytr, Xva, yva, Xte, yte, mtr, mva, mte = split_xy(df_tree, ct)
    Xtr_l, ytr_l, Xva_l, yva_l, Xte_l, yte_l, mtr_l, mva_l, mte_l = split_xy(df_lr, cl)
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    log(f"train {len(ytr)} 行 正样本 {ytr.mean():.2%}；scale_pos_weight={spw:.3f}")

    rows, new_pred = [], {}
    # LR（balanced 主基线）
    clf, _ = m05.fit_lr(Xtr_l, ytr_l, Xva_l, yva_l, C=P["lr"]["C"],
                        balanced=(P["lr"]["class_weight"] == "balanced"))
    for sname, Xp, yp, mp in (("val", Xva_l, yva_l, mva_l), ("test", Xte_l, yte_l, mte_l)):
        p = clf.predict_proba(Xp)[:, 1]
        new_pred[f"lr_{sname}"] = (mp, yp, p)
        r = {"model": "lr", "variant": "fullind", "split": sname, "n": len(yp), "pos": int(yp.sum())}
        r.update(metrics(yp, p)); rows.append(r)
    m05.save_preds(mte_l, yte_l, new_pred["lr_test"][2], OUT_PRED / f"lr_fullind{SUFFIX}_t1_test.parquet")
    m05.save_preds(mva_l, yva_l, new_pred["lr_val"][2], OUT_PRED / f"lr_fullind{SUFFIX}_t1_val.parquet")

    # XGB
    clf_x, prm_x = m05.fit_xgb(Xtr, ytr, Xva, yva, max_depth=P["xgb"]["max_depth"], spw=spw)
    for sname, Xp, yp, mp in (("val", Xva, yva, mva), ("test", Xte, yte, mte)):
        p = clf_x.predict_proba(Xp)[:, 1]
        new_pred[f"xgb_{sname}"] = (mp, yp, p)
        r = {"model": "xgb", "variant": "fullind", "split": sname, "n": len(yp), "pos": int(yp.sum()),
             "best_iter": prm_x["n_estimators"]}
        r.update(metrics(yp, p)); rows.append(r)
    m05.save_preds(mte, yte, new_pred["xgb_test"][2], OUT_PRED / f"xgb_fullind{SUFFIX}_t1_test.parquet")
    m05.save_preds(mva, yva, new_pred["xgb_val"][2], OUT_PRED / f"xgb_fullind{SUFFIX}_t1_val.parquet")

    # LGBM
    clf_l, prm_l = m05.fit_lgbm(Xtr, ytr, Xva, yva, num_leaves=P["lgbm"]["num_leaves"], spw=spw)
    for sname, Xp, yp, mp in (("val", Xva, yva, mva), ("test", Xte, yte, mte)):
        p = clf_l.predict_proba(Xp)[:, 1]
        new_pred[f"lgbm_{sname}"] = (mp, yp, p)
        r = {"model": "lgbm", "variant": "fullind", "split": sname, "n": len(yp), "pos": int(yp.sum()),
             "best_iter": prm_l["n_estimators"]}
        r.update(metrics(yp, p)); rows.append(r)
    m05.save_preds(mte, yte, new_pred["lgbm_test"][2], OUT_PRED / f"lgbm_fullind{SUFFIX}_t1_test.parquet")
    m05.save_preds(mva, yva, new_pred["lgbm_val"][2], OUT_PRED / f"lgbm_fullind{SUFFIX}_t1_val.parquet")

    imp = pd.DataFrame({"feature": ct, "importance": clf_l.booster_.feature_importance(importance_type="gain")})
    imp.sort_values("importance", ascending=False).to_csv(OUT_TABLES / f"feature_importance_lgbm_ind{SUFFIX}.csv", index=False)

    # ---- 与原全量（无行业）并表 ----
    old_rows = []
    for m in ("lr", "xgb", "lgbm"):
        for sname in ("val", "test"):
            d = pl.read_parquet(OUT_PRED / f"{m}_full_t1_{sname}.parquet").to_pandas()
            r = {"model": m, "variant": "full", "split": sname, "n": len(d), "pos": int(d["label"].sum())}
            r.update(metrics(d["label"].values.astype(int), d["prob"].values.astype(float)))
            old_rows.append(r)
    main_df = pd.DataFrame(rows + old_rows)
    main_df.to_csv(OUT_TABLES / f"metrics_industry_main{SUFFIX}.csv", index=False)
    log("\n含行业 vs 原全量（metrics_industry_main）:\n",
        main_df.sort_values(["model", "split"]).to_string(index=False))

    # ---- 按公司聚类的成对 Bootstrap（test，差值 = 含行业 − 原全量） ----
    rng = np.random.default_rng(SEED)
    B = 1000
    diffs = {m: {"pr_auc": [], "auc": []} for m in ("lr", "xgb", "lgbm")}
    for m in diffs:
        old = pl.read_parquet(OUT_PRED / f"{m}_full_t1_test.parquet").sort(["firm_id", "year"]).to_pandas()
        _, _, pnew = new_pred[f"{m}_test"]
        new = pd.DataFrame({"firm_id": mte["firm_id"].values, "year": mte["year"].values,
                            "label": yte, "prob": pnew}).sort_values(["firm_id", "year"]).reset_index(drop=True)
        old = old.reset_index(drop=True)
        assert np.array_equal(old["firm_id"].values, new["firm_id"].values)
        y = old["label"].values.astype(int)
        firms = old["firm_id"].values
        uniq = np.unique(firms)
        idx_by_firm = {f: np.where(firms == f)[0] for f in uniq}
        p_old, p_new = old["prob"].values.astype(float), new["prob"].values.astype(float)
        for _ in range(B):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            ri = np.concatenate([idx_by_firm[uniq[j]] for j in pick])
            yb = y[ri]
            if yb.min() == yb.max():
                continue
            diffs[m]["pr_auc"].append(average_precision_score(yb, p_new[ri]) - average_precision_score(yb, p_old[ri]))
            diffs[m]["auc"].append(roc_auc_score(yb, p_new[ri]) - roc_auc_score(yb, p_old[ri]))

    brow = []
    main_idx = main_df.set_index(["model", "variant", "split"])
    for m in ("lr", "xgb", "lgbm"):
        for j, met in enumerate(["pr_auc", "auc"]):
            arr = np.array(diffs[m][met])
            pt = main_idx.loc[(m, "fullind", "test"), met] - main_idx.loc[(m, "full", "test"), met]
            brow.append({"comparison": f"{m}_ind_minus_full", "metric": met + "_diff",
                         "point": round(float(pt), 5),
                         "ci_low": round(float(np.quantile(arr, 0.025)), 5),
                         "ci_high": round(float(np.quantile(arr, 0.975)), 5),
                         "n_firms": int(len(uniq)), "n_boot": int(len(arr))})
    bout = pd.DataFrame(brow)
    bout.to_csv(OUT_TABLES / f"metrics_industry_bootstrap{SUFFIX}.csv", index=False)
    log("\n行业特征增量（配对聚类 Bootstrap，B=1000，test；metrics_industry_bootstrap）:\n", bout.to_string(index=False))

    (LOGS / "16_train_eval_industry.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
