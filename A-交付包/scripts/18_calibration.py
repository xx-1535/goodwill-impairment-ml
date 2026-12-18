# -*- coding: utf-8 -*-
"""18 概率校准：isotonic（val 拟合）→ test 评估 Brier / ECE + 校准曲线。

背景：树模型训练用 scale_pos_weight、LR 基线用 class_weight=balanced，预测分数
      只可用于相对排序，不可直接解释为真实减值概率。本脚本检验"val 上拟合
      isotonic 校准、test 上评估"能否把分数变成校准概率。
做法（严谨点）：
  - 模型按主设定复刻：LR 用不加权版（C 取 model_selection 中 lr_unweighted 的
    已选值，概率语义最合理）；树模型用已选超参 + 已记录 best_iter 固定树数
    （与 05 落盘模型同参，不做早停，避免 val 信息以早停形式进入训练之外的环节——
     校准器本身在 val 上拟合是标准做法）
  - IsotonicRegression 只在 val（2021）上拟合，应用到 test（2022–2023）
  - isotonic 单调 → 排序不变 → PR-AUC/AUC 校准前后应完全一致（作为自检）
  - 指标：Brier score、ECE（10 等宽分箱）、校准前后对比 + 可靠性表 + 校准曲线图
参考：Zadrozny & Elkan (2002) isotonic calibration；Niculescu-Mizil & Caruana (2005)
产出：
  - outputs/tables/metrics_calibration.csv（校准前后 Brier/ECE/PR-AUC）
  - outputs/tables/calibration_reliability.csv（分箱可靠性数据）
  - outputs/figures/calibration_curve.png
  - logs/18_calibration.log
"""
import sys
import json
import warnings
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_PROCESSED, OUT_TABLES, OUT_FIGURES, LOGS, SEED  # noqa: E402

warnings.filterwarnings("ignore")
LOG = []
N_BINS = 10


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def ece(y, p, n_bins=N_BINS):
    """等宽分箱的 Expected Calibration Error"""
    edges = np.linspace(0, 1, n_bins + 1)
    total, e = len(y), 0.0
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p > lo) & (p <= hi) if i > 0 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        conf = float(p[m].mean()); acc = float(y[m].mean())
        e += (m.sum() / total) * abs(acc - conf)
        rows.append({"bin": i + 1, "p_lo": round(lo, 2), "p_hi": round(hi, 2),
                     "n": int(m.sum()), "mean_pred": round(conf, 4), "empirical_rate": round(acc, 4)})
    return float(e), rows


def main():
    log("=" * 70)
    log("18 概率校准（isotonic，val 拟合 → test 评估）")
    log("=" * 70)

    sel = pd.read_csv(OUT_TABLES / "model_selection.csv")
    P = {}
    for m, name in (("lr_unweighted", "lr"), ("xgb", "xgb"), ("lgbm", "lgbm")):
        r = sel[(sel["k"] == 1) & (sel["variant"] == "full") & (sel["model"] == m) & (sel["chosen"] == True)].iloc[0]
        P[name] = json.loads(r["params"])
    log("超参:", {m: {k: v for k, v in P[m].items() if k in ("C", "max_depth", "num_leaves", "n_estimators")}
                  for m in P})

    def load(flavor):
        df = pl.read_parquet(DATA_PROCESSED / f"features_t1_{flavor}.parquet").to_pandas()
        cols = [c for c in df.columns if c not in ("firm_id", "year", "label", "split")]
        out = {}
        for s in ("train", "val", "test"):
            d = df[df["split"] == s]
            out[s] = (d[cols], d["label"].values.astype(int))
        return out

    data_tree = load("tree")
    data_lr = load("lr")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (data_tree["train"], data_tree["val"], data_tree["test"])
    (Xtr_l, ytr_l), (Xva_l, yva_l), (Xte_l, yte_l) = (data_lr["train"], data_lr["val"], data_lr["test"])
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))

    # ---- 复刻主模型（同参，树数固定为已记录 best_iter） ----
    models = {}
    lr = LogisticRegression(C=P["lr"]["C"], max_iter=1000, random_state=SEED, solver="lbfgs")
    lr.fit(Xtr_l, ytr_l)
    models["lr"] = lr
    xgb = XGBClassifier(n_estimators=P["xgb"]["n_estimators"], max_depth=P["xgb"]["max_depth"], learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=5, scale_pos_weight=spw,
                        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
                        random_state=SEED, n_jobs=4)
    xgb.fit(Xtr, ytr)
    models["xgb"] = xgb
    lgbm = lgb.LGBMClassifier(n_estimators=P["lgbm"]["n_estimators"], num_leaves=P["lgbm"]["num_leaves"],
                              learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              min_child_samples=20, scale_pos_weight=spw, objective="binary",
                              random_state=SEED, n_jobs=4, verbose=-1)
    lgbm.fit(Xtr, ytr)
    models["lgbm"] = lgbm
    log(f"模型复刻完成（XGB {P['xgb']['n_estimators']} 树 / LGBM {P['lgbm']['n_estimators']} 树）")

    Xmap = {"lr": (Xva_l, Xte_l), "xgb": (Xva, Xte), "lgbm": (Xva, Xte)}
    rows, rel_rows, curves = [], [], {}
    for name, clf in models.items():
        Xva_m, Xte_m = Xmap[name]
        p_va, p_te = clf.predict_proba(Xva_m)[:, 1], clf.predict_proba(Xte_m)[:, 1]

        # 两种校准法（均只在 val 上拟合）：
        #  - platt：sigmoid(a·p+b)，严格单调 → 排序指标不变
        #  - isotonic：单调非降、分段常数 → test 样本落到同一台阶形成并列，
        #    PR-AUC/AUC 可能小幅下降（ties），如实记录
        platt = LogisticRegression(max_iter=1000).fit(p_va.reshape(-1, 1), yva)
        q_platt = np.clip(platt.predict_proba(p_te.reshape(-1, 1))[:, 1], 0, 1)
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_va, yva)
        q_iso = iso.predict(p_te)

        ap_b = average_precision_score(yte, p_te)
        auc_b = roc_auc_score(yte, p_te)
        e_b, rel_b = ece(yte, p_te)
        rows.append({"model": name, "stage": "raw", "n": len(yte), "pos": int(yte.sum()),
                     "brier": round(float(brier_score_loss(yte, p_te)), 5),
                     "ece": round(e_b, 5),
                     "pr_auc": round(float(ap_b), 5),
                     "auc": round(float(auc_b), 5),
                     "delta_pr_auc": 0.0})
        for r in rel_b:
            r.update({"model": name, "stage": "raw"})
            rel_rows.append(r)
        rel_platt = None
        for method, q in (("platt", q_platt), ("isotonic", q_iso)):
            ap_a, auc_a = average_precision_score(yte, q), roc_auc_score(yte, q)
            e_a, rel_a = ece(yte, q)
            rows.append({"model": name, "stage": f"calibrated_{method}", "n": len(yte), "pos": int(yte.sum()),
                         "brier": round(float(brier_score_loss(yte, q)), 5),
                         "ece": round(e_a, 5),
                         "pr_auc": round(float(ap_a), 5),
                         "auc": round(float(auc_a), 5),
                         "delta_pr_auc": round(float(ap_a - ap_b), 5)})
            for r in rel_a:
                r.update({"model": name, "stage": f"calibrated_{method}"})
                rel_rows.append(r)
            if method == "platt":
                rel_platt = rel_a
            log(f"{name}/{method}: Brier→{rows[-1]['brier']}  ECE→{rows[-1]['ece']}  "
                f"ΔPR-AUC={rows[-1]['delta_pr_auc']:+.5f}" + ("（ties 所致）" if method == "isotonic" else "（严格单调不变）"))
        curves[name] = (rel_b, rel_platt)

    cal = pd.DataFrame(rows)
    cal.to_csv(OUT_TABLES / "metrics_calibration.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(OUT_TABLES / "calibration_reliability.csv", index=False)
    log("\n校准前后（metrics_calibration）:\n", cal.to_string(index=False))

    # ---- 校准曲线（对角线 + 三模型 校准前/后） ----
    plt.rcParams["figure.dpi"] = 120
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    styles = {"lr": ("o", "#1f77b4"), "xgb": ("s", "#ff7f0e"), "lgbm": ("^", "#2ca02c")}
    for name, (rel_b, rel_a) in curves.items():
        mk, col = styles[name]
        ax.plot([r["mean_pred"] for r in rel_b], [r["empirical_rate"] for r in rel_b],
                mk + ":", color=col, ms=4, label=f"{name} raw")
        ax.plot([r["mean_pred"] for r in rel_a], [r["empirical_rate"] for r in rel_a],
                mk + "-", color=col, ms=4, label=f"{name} calibrated")
    ax.set_xlabel("mean predicted probability (test)")
    ax.set_ylabel("empirical impairment rate")
    ax.set_title("Calibration curve (Platt scaling fit on val 2021)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_FIGURES / "calibration_curve.png")
    plt.close(fig)
    log("校准曲线 → outputs/figures/calibration_curve.png")

    (LOGS / "18_calibration.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
