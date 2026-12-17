# -*- coding: utf-8 -*-
"""08 敏感性分析：去掉 VAM 完成率（vam_completion）相关特征后重新训练，检验该高缺失变量的影响。

做法：
  - 以 t-1 全量特征为基线；另一组剔除 vam_completion_t1、vam_completion_t1_3yr 及其缺失指示列
  - 三个模型沿用 05 中按 val PR-AUC 选出的超参（LR 的 C、XGB 的 max_depth、LGBM 的 num_leaves），
    不重新调参、不改动切分与预处理（缩尾/标准化仍只用训练年）
  - 输出 val / test 的 AUC、PR-AUC、Recall@Top10% 等指标，对比剔除前后差异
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
    log("=" * 70); log("08 敏感性分析：剔除 vam_completion 特征后重训"); log("=" * 70)

    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    full = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["chosen"] == True)]

    def params_of(model):
        return json.loads(full[full["model"] == model]["params"].iloc[0])

    p_lr, p_xgb, p_lgb = params_of("lr"), params_of("xgb"), params_of("lgbm")
    C_lr, d_xgb, l_lgb = p_lr["C"], p_xgb["max_depth"], p_lgb["num_leaves"]
    log(f"沿用已选超参: LR C={C_lr} | XGB max_depth={d_xgb} | LGBM num_leaves={l_lgb}")

    rows = []
    for flavor in ("tree", "lr"):
        df = pl.read_parquet(DATA_PROCESSED / f"features_t1_{flavor}.parquet").to_pandas()
        meta = {"firm_id", "year", "label", "split"}
        feat_all = [c for c in df.columns if c not in meta and not c.endswith("_isna")]
        ind_all = [c for c in df.columns if c.endswith("_isna")]
        drop_feats = [c for c in feat_all if "vam_completion" in c]
        feat_nv = [c for c in feat_all if c not in drop_feats]
        ind_nv = [c for c in ind_all if c.replace("_isna", "") not in drop_feats]
        log(f"[{flavor}] 全部特征 {len(feat_all)} + 指示 {len(ind_all)}；剔除 {drop_feats} 及对应指示")

        tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
        ytr = tr["label"].values.astype(int)
        yva = va["label"].values.astype(int)
        yte = te["label"].values.astype(int)
        spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

        for variant, cols in [("full", feat_all + ind_all), ("no_vam_completion", feat_nv + ind_nv)]:
            Xtr, Xva, Xte = tr[cols], va[cols], te[cols]
            if flavor == "lr":
                m = LogisticRegression(C=C_lr, max_iter=1000, class_weight="balanced",
                                       random_state=SEED, solver="lbfgs").fit(Xtr, ytr)
                fitted = {"lr": m}
            else:
                mx = XGBClassifier(n_estimators=500, max_depth=d_xgb, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                                   scale_pos_weight=spw, objective="binary:logistic",
                                   eval_metric="aucpr", tree_method="hist", random_state=SEED,
                                   n_jobs=4, early_stopping_rounds=50)
                mx.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
                ml = lgb.LGBMClassifier(n_estimators=500, num_leaves=l_lgb, learning_rate=0.05,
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
        a = float(g[g["variant"] == "full"]["pr_auc"].iloc[0])
        b = float(g[g["variant"] == "no_vam_completion"]["pr_auc"].iloc[0])
        log(f"  {m}/{s}: PR-AUC full={a:.4f} → no_vam_completion={b:.4f} (差 {b - a:+.4f})")
    (LOGS / "08_sensitivity_vam.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
