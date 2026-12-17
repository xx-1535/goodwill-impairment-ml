# -*- coding: utf-8 -*-
"""06 评估：AUC / PR-AUC / Recall@TopDecile；t-1 vs t-2 时间衰减；消融；分年度稳定性。

做法：
  - 主指标：AUC、PR-AUC（主，类不平衡下更敏感）、Recall@Top10%、Precision@Top10%、Lift
  - 对比：t-1 vs t-2 时间衰减；财务/治理/并购特征消融；按年份分年度稳定性
  - 测试集只评价一次，主模型按 val PR-AUC 最高选出；输出指标表与图表
产出：
  - outputs/tables/metrics_main.csv, metrics_decay.csv, metrics_ablation.csv, metrics_by_year.csv
  - outputs/figures/pr_curve_test.png, roc_curve_test.png, decile_lift.png,
    decay_t1_vs_t2.png, metrics_by_year.png
  - logs/06_evaluate.log
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import OUT_TABLES, OUT_PRED, OUT_FIGURES, LOGS  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def metrics(y, p, top_frac=0.10):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    n = len(y); npos = int(y.sum())
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    ap = average_precision_score(y, p)
    k = max(1, int(round(top_frac * n)))
    idx = np.argsort(-p)[:k]
    rec = float(y[idx].sum() / max(npos, 1))
    prec = float(y[idx].mean())
    return {"n": n, "pos": npos, "pos_rate": round(npos / n, 4),
            "auc": round(float(auc), 5), "pr_auc": round(float(ap), 5),
            "recall_top10": round(rec, 5), "precision_top10": round(prec, 5),
            "lift_top10": round(prec / max(npos / n, 1e-9), 3)}


def load_pred(name):
    return pl.read_parquet(OUT_PRED / f"{name}.parquet").to_pandas()


def curve_plots():
    plt.rcParams["figure.dpi"] = 120
    models = [("lr_full_t1_test", "LR"), ("xgb_full_t1_test", "XGBoost"), ("lgbm_full_t1_test", "LightGBM")]
    fig, ax = plt.subplots(figsize=(6, 5))
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    base = None
    for f, label in models:
        d = load_pred(f)
        y, p = d["label"].values, d["prob"].values
        pr, rc, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rc, pr, label=f"{label} (AP={ap:.3f})")
        fpr, tpr, _ = roc_curve(y, p)
        ax2.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y, p):.3f})")
        base = y.mean()
    ax.axhline(base, ls="--", color="grey", label=f"Baseline ({base:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR curve (test 2022-2023, t-1 features)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT_FIGURES / "pr_curve_test.png"); plt.close(fig)
    ax2.plot([0, 1], [0, 1], ls="--", color="grey")
    ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR"); ax2.set_title("ROC curve (test 2022-2023, t-1 features)")
    ax2.legend(fontsize=8); fig2.tight_layout(); fig2.savefig(OUT_FIGURES / "roc_curve_test.png"); plt.close(fig2)

    # 十分位提升：按预测概率分 10 组（等频），看每组正样本率
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for f, label in models:
        d = load_pred(f)
        y, p = d["label"].values, d["prob"].values
        q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False) + 1
        rate = pd.Series(y).groupby(q).mean()
        ax.plot(range(1, 11), rate.values, marker="o", label=label)
    ax.axhline(base, ls="--", color="grey", label="Overall prevalence")
    ax.set_xlabel("Decile (1 = lowest predicted risk, 10 = highest)"); ax.set_ylabel("Impairment rate")
    ax.set_title("Decile lift on test set"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_FIGURES / "decile_lift.png"); plt.close(fig)


def main():
    log("=" * 70); log("06 评估"); log("=" * 70)

    # ---------- 1) 主结果表（k=1，全量特征，三模型，val/test） ----------
    rows = []
    for m in ["lr", "xgb", "lgbm"]:
        for split in ["val", "test"]:
            d = load_pred(f"{m}_full_t1_{split}")
            r = {"model": m, "k": 1, "variant": "full", "split": split}
            r.update(metrics(d["label"], d["prob"]))
            rows.append(r)
    # SMOTE 对照
    for split in ["val", "test"]:
        d = load_pred(f"lr_smote_full_t1_{split}")
        r = {"model": "lr_smote", "k": 1, "variant": "full", "split": split}
        r.update(metrics(d["label"], d["prob"])); rows.append(r)
    main_tbl = pd.DataFrame(rows)
    main_tbl.to_csv(OUT_TABLES / "metrics_main.csv", index=False)
    log("\n主结果（metrics_main）:\n", main_tbl.to_string(index=False))

    # ---------- 2) 时间衰减：t-1 vs t-2 ----------
    rows = []
    for m in ["lr", "xgb", "lgbm"]:
        for k in (1, 2):
            for split in ["val", "test"]:
                d = load_pred(f"{m}_full_t{k}_{split}")
                r = {"model": m, "k": k, "split": split}
                r.update(metrics(d["label"], d["prob"])); rows.append(r)
    decay = pd.DataFrame(rows)
    decay.to_csv(OUT_TABLES / "metrics_decay.csv", index=False)
    log("\n时间衰减（metrics_decay）:\n", decay.to_string(index=False))

    # ---------- 3) 消融：fin / fin_gov / fin_gov_ma ----------
    rows = []
    for m in ["lr", "xgb", "lgbm"]:
        for v in ["fin", "fin_gov", "fin_gov_ma"]:
            for split in ["val", "test"]:
                d = load_pred(f"{m}_{v}_t1_{split}")
                r = {"model": m, "variant": v, "split": split}
                r.update(metrics(d["label"], d["prob"])); rows.append(r)
    abl = pd.DataFrame(rows)
    abl.to_csv(OUT_TABLES / "metrics_ablation.csv", index=False)
    log("\n消融实验（metrics_ablation）:\n", abl.to_string(index=False))

    # ---------- 4) 分年度稳定性（test 年 2022/2023；主模型三模型） ----------
    rows = []
    for m in ["lr", "xgb", "lgbm"]:
        d = load_pred(f"{m}_full_t1_test")
        for y, g in d.groupby("year"):
            r = {"model": m, "year": int(y)}
            r.update(metrics(g["label"], g["prob"])); rows.append(r)
    byyr = pd.DataFrame(rows)
    byyr.to_csv(OUT_TABLES / "metrics_by_year.csv", index=False)
    log("\n分年度（test 2022/2023）:\n", byyr.to_string(index=False))

    # ---------- 5) 图 ----------
    curve_plots()
    # 时间衰减柱状图
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sub = decay[decay["split"] == "test"].pivot(index="model", columns="k", values="pr_auc")
    sub.plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("PR-AUC (test)"); ax.set_title("Time decay: t-1 vs t-2 features")
    ax.legend(title="feature lag k"); fig.tight_layout(); fig.savefig(OUT_FIGURES / "decay_t1_vs_t2.png"); plt.close(fig)
    # 分年度柱状图
    fig, ax = plt.subplots(figsize=(6, 4.5))
    byyr.pivot(index="year", columns="model", values="pr_auc").plot(kind="bar", ax=ax)
    ax.set_ylabel("PR-AUC"); ax.set_title("Test PR-AUC by year"); fig.tight_layout()
    fig.savefig(OUT_FIGURES / "metrics_by_year.png"); plt.close(fig)
    log(f"\n图已保存: {OUT_FIGURES}")

    # ---------- 6) 选择主模型（val PR-AUC 优先） ----------
    val = main_tbl[(main_tbl["split"] == "val") & (main_tbl["model"].isin(["lr", "xgb", "lgbm"]))]
    best = val.sort_values("pr_auc", ascending=False).iloc[0]
    sel = {"main_model": best["model"], "val_pr_auc": float(best["pr_auc"]),
           "test_pr_auc": float(main_tbl[(main_tbl["split"] == "test") & (main_tbl["model"] == best["model"])]["pr_auc"].iloc[0]),
           "rule": "val PR-AUC 最高者为主模型，另一树模型作稳健性对照；LR 为可解释基线"}
    (OUT_TABLES / "main_model_choice.json").write_text(json.dumps(sel, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n主模型选择: {sel}")

    (LOGS / "06_evaluate.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
