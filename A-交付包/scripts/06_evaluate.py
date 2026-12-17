# -*- coding: utf-8 -*-
"""06 评估：AUC / PR-AUC / Recall@TopDecile；t-1 vs t-2 时间衰减；消融；分年度稳定性。

做法：
  - 主指标：AUC、PR-AUC（主，类不平衡下更敏感）、Recall@Top10%、Precision@Top10%、Lift
  - 对比：t-1 vs t-2 时间衰减；财务/治理/并购特征消融；按年份分年度稳定性
  - 稳定性：按公司（firm_id）聚类的成对 Bootstrap（B=1000）给出 PR-AUC / AUC 及 XGB−LR 差值的 95% CI
  - 消融另输出宽表（val/test 并排 + 相对 fin 增量），用于检查结论是否跨样本一致
  - 测试集只评价一次，主模型按 val PR-AUC 最高选出；输出指标表与图表
产出：
  - outputs/tables/metrics_main.csv, metrics_decay.csv, metrics_ablation.csv,
    metrics_ablation_wide.csv, metrics_by_year.csv, metrics_bootstrap.csv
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
from _config import OUT_TABLES, OUT_PRED, OUT_FIGURES, LOGS, SEED  # noqa: E402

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


def cluster_bootstrap(B=1000):
    """按公司（firm_id）聚类的成对 Bootstrap：test 集上对"公司"有放回重抽样（同一公司全部年度一起进样本），
    计算各模型 PR-AUC / AUC 及模型间差值的 95% 百分位置信区间。
    差值：xgb-lr、lgbm-lr、lgbm-xgb（同一轮抽样共用同一批公司，配对，不独立抽样）。"""
    rng = np.random.default_rng(SEED)
    data = {}
    for m in ["lr", "lr_unweighted", "xgb", "lgbm"]:
        d = load_pred(f"{m}_full_t1_test").sort_values(["firm_id", "year"]).reset_index(drop=True)
        data[m] = d
    y = data["lr"]["label"].values.astype(int)
    for m in data:
        assert np.array_equal(data[m]["firm_id"].values, data["lr"]["firm_id"].values)
        assert np.array_equal(data[m]["label"].values.astype(int), y)
    firms = data["lr"]["firm_id"].values
    uniq = np.unique(firms)
    idx_by_firm = {f: np.where(firms == f)[0] for f in uniq}
    probs = {m: data[m]["prob"].values.astype(float) for m in data}

    def point(yy, pp):
        return average_precision_score(yy, pp), roc_auc_score(yy, pp)

    pts = {m: point(y, probs[m]) for m in data}
    boot = {m: {"pr_auc": [], "auc": []} for m in data}
    diffs = ["xgb-lr", "lgbm-lr", "lgbm-xgb"]
    boot.update({d: {"pr_auc": [], "auc": []} for d in diffs})
    for _ in range(B):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        rows = np.concatenate([idx_by_firm[uniq[j]] for j in pick])
        yb = y[rows]
        if yb.min() == yb.max():
            continue
        vals = {}
        for m in data:
            ap, auc = point(yb, probs[m][rows])
            vals[m] = (ap, auc)
            boot[m]["pr_auc"].append(ap); boot[m]["auc"].append(auc)
        boot["xgb-lr"]["pr_auc"].append(vals["xgb"][0] - vals["lr"][0])
        boot["xgb-lr"]["auc"].append(vals["xgb"][1] - vals["lr"][1])
        boot["lgbm-lr"]["pr_auc"].append(vals["lgbm"][0] - vals["lr"][0])
        boot["lgbm-lr"]["auc"].append(vals["lgbm"][1] - vals["lr"][1])
        boot["lgbm-xgb"]["pr_auc"].append(vals["lgbm"][0] - vals["xgb"][0])
        boot["lgbm-xgb"]["auc"].append(vals["lgbm"][1] - vals["xgb"][1])

    rows = []
    n_ok = len(boot["lr"]["pr_auc"])
    for m in ["lr", "lr_unweighted", "xgb", "lgbm"]:
        for j, metric in enumerate(["pr_auc", "auc"]):
            arr = np.array(boot[m][metric])
            rows.append({"comparison": m, "metric": metric, "point": round(float(pts[m][j]), 5),
                         "ci_low": round(float(np.quantile(arr, 0.025)), 5),
                         "ci_high": round(float(np.quantile(arr, 0.975)), 5),
                         "n_firms": int(len(uniq)), "n_boot": int(n_ok)})
    # 配对差值：a-b，点估计 = 点估计之差，CI 用同一批抽样差值的分位数
    for d in diffs:
        a, b = d.split("-")
        for j, metric in enumerate(["pr_auc", "auc"]):
            arr = np.array(boot[d][metric])
            pt = pts[a][j] - pts[b][j]
            rows.append({"comparison": d, "metric": metric + "_diff", "point": round(float(pt), 5),
                         "ci_low": round(float(np.quantile(arr, 0.025)), 5),
                         "ci_high": round(float(np.quantile(arr, 0.975)), 5),
                         "n_firms": int(len(uniq)), "n_boot": int(n_ok)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_TABLES / "metrics_bootstrap.csv", index=False)
    log("\n聚类 Bootstrap（按公司重抽样，B=1000，95% CI；metrics_bootstrap）:\n", out.to_string(index=False))
    return out


def main():
    log("=" * 70); log("06 评估"); log("=" * 70)

    # ---------- 1) 主结果表（k=1，全量特征，三模型 + 不加权 LR，val/test） ----------
    rows = []
    for m in ["lr", "lr_unweighted", "xgb", "lgbm"]:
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
    # 消融宽表：每个模型一行，val/test 各自的 fin / fin_gov / fin_gov_ma PR-AUC，
    # 并显式计算治理增量(fin_gov-fin)与并购增量(fin_gov_ma-fin_gov)，区分边际增量与整体增量
    def _pv(m, v, split):
        return float(abl[(abl["model"] == m) & (abl["variant"] == v) & (abl["split"] == split)]["pr_auc"].iloc[0])
    wide_rows = []
    for m in ["lr", "xgb", "lgbm"]:
        for split in ["val", "test"]:
            fin = _pv(m, "fin", split); gov = _pv(m, "fin_gov", split); ma = _pv(m, "fin_gov_ma", split)
            wide_rows.append({
                "model": m, "split": split,
                "fin_pr_auc": round(fin, 5), "fin_gov_pr_auc": round(gov, 5), "fin_gov_ma_pr_auc": round(ma, 5),
                "governance_increment": round(gov - fin, 5),   # 治理边际增量 = fin_gov - fin
                "ma_increment": round(ma - gov, 5),            # 并购边际增量 = fin_gov_ma - fin_gov
                "overall_vs_fin": round(ma - fin, 5),          # 整体增量 = fin_gov_ma - fin
            })
    abl_wide = pd.DataFrame(wide_rows)
    abl_wide.to_csv(OUT_TABLES / "metrics_ablation_wide.csv", index=False)
    log("\n消融宽表（val/test 的 fin/fin_gov/fin_gov_ma PR-AUC 与边际增量；metrics_ablation_wide）:\n", abl_wide.to_string(index=False))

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

    # ---------- 4b) 聚类 Bootstrap 置信区间（按公司重抽样，B=1000） ----------
    cluster_bootstrap(B=1000)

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
