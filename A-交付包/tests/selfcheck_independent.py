# -*- coding: utf-8 -*-
"""独立自检脚本（不调用 scripts/ 下的业务逻辑，直接读原始表与产出做交叉核对）。

用途：回答"交付结果能不能被独立复核"。检查 7 项：
  C1 原始商誉表独立重算标签事件数
  C2 原始资产负债表独立重算样本框（年初商誉>0）与正样本数，并与 panel_sample 键集合逐行比对
  C3 随机抽 3 个正样本回原始表核对（seed=42）
  C4 特征命名/时点：features_t1/t2 的数值特征后缀、逐行核对 roa_t1 与 t-1 期 roa、3 年滚动公式
  C5 缩尾/标准化参数仅来自训练年（独立从 features 重算分位数并与参数表比对）
  C6 切分年份不重叠、样本数一致
  C7 用逐样本预测 parquet 独立重算 AUC / PR-AUC / Recall@Top10% 并与 metrics_main.csv 比对

运行：.venv/Scripts/python.exe tests/selfcheck_independent.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

DELIVERY = Path(__file__).resolve().parents[1]
RAW = DELIVERY.parent / "数据" / "raw data"
TAB = DELIVERY / "outputs" / "tables"
PRED = DELIVERY / "outputs" / "predictions"
PROC = DELIVERY / "data" / "processed"
INTERIM = DELIVERY / "data" / "interim"

results = []


def rec(cid, name, ok, detail):
    results.append({"id": cid, "check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {name} :: {detail}")


# ---------- C1 原始商誉表 ----------
_gcols = pd.read_excel(RAW / "商誉(1)" / "FN_FN015.xlsx", header=None, nrows=1, dtype=str).iloc[0].tolist()
g = pd.read_excel(RAW / "商誉(1)" / "FN_FN015.xlsx", header=None, skiprows=3, names=_gcols, dtype=str)
g["stkcd"] = g["stkcd"].astype(str).str.zfill(6)
g["year"] = g["accper"].astype(str).str[:4].astype(int)
g["amt"] = pd.to_numeric(g["FN_Fn01503"], errors="coerce")
g1 = g[(g["typrep"].astype(str).str.strip() == "1") & (pd.to_numeric(g["Category"], errors="coerce") == 2)].copy()
# 主口径：按公司-年度聚合，区分"金额非空数 / 总记录数 / 合计 / 最大值"
grp = g1.groupby(["stkcd", "year"]).agg(
    n_records=("amt", "size"), n_nonnull=("amt", "count"), amt_sum=("amt", "sum"), amt_max=("amt", "max")).reset_index()
# 正 = 观察合计 > 0；负 = 金额完整（n_nonnull==n_records）且合计 <= 0；其余为未知（剔除）
grp["label"] = np.where(grp["amt_sum"] > 0, 1,
                        np.where(grp["n_nonnull"] == grp["n_records"], 0, np.nan))
grp = grp.dropna(subset=["label"])
ev = grp[["stkcd", "year", "label"]].rename(columns={"label": "amt"})
ev_pos = ev[ev["amt"] > 0]
n_ev_all, n_ev_pos = len(ev), len(ev_pos)
rec("C1", "原始商誉表独立重算（typrep=1, Category=2，观察合计>0 判正）", n_ev_pos == 6315,
    f"可判标签公司-年 {n_ev_all}，正事件 {n_ev_pos}（期望 6315，全样本可判正事件；未知标签 6442 组不判正）")

# ---------- C2 样本框独立重算 ----------
bs = pl.read_csv(RAW / "资产负债表" / "FS_Combas.csv", schema_overrides={"Stkcd": pl.String})
bs = (bs.filter((pl.col("Typrep") == "A") & pl.col("Accper").str.ends_with("12-31"))
        .with_columns(pl.col("Accper").str.slice(0, 4).cast(pl.Int32).alias("year"),
                      pl.col("A001220000").cast(pl.Float64, strict=False).alias("goodwill"))
        .select(["Stkcd", "year", "goodwill"])
        .unique(subset=["Stkcd", "year"])
        .sort(["Stkcd", "year"]))
bs = bs.with_columns(pl.col("goodwill").shift(1).over("Stkcd").alias("gw_prev"),
                     (pl.col("year") - pl.col("year").shift(1).over("Stkcd")).alias("gap"))
samp = bs.filter((pl.col("gw_prev") > 0) & (pl.col("gap") == 1) & (pl.col("year") >= 2016) & (pl.col("year") <= 2023))
# 主口径标签：可判标签（正=观察合计>0，负=金额完整且合计<=0）；无记录=0（A1 假设）
lab = pl.from_pandas(ev[["stkcd", "year", "amt"]]).rename({"stkcd": "Stkcd"}).with_columns(
    (pl.col("amt") > 0).cast(pl.Int8).alias("raw_label")).select(["Stkcd", "year", "raw_label"])
# 有商誉记录（含不可判定）的键集合 = g1 明细层去重；无记录的公司-年记 0
rec_keys = pl.from_pandas(g1[["stkcd", "year"]].drop_duplicates()).rename({"stkcd": "Stkcd"}).with_columns(
    pl.lit(1).cast(pl.Int8).alias("has_rec"))
samp2 = samp.join(lab, on=["Stkcd", "year"], how="left").join(rec_keys, on=["Stkcd", "year"], how="left")
samp2 = samp2.with_columns(
    pl.when(pl.col("raw_label").is_not_null()).then(pl.col("raw_label"))
      .when(pl.col("has_rec").is_null()).then(pl.lit(0))   # 无商誉记录 → 未发生减值（A1）
      .otherwise(None).alias("label"))                       # 有记录但金额不可判定 → 未知，剔除
samp3 = samp2.filter(pl.col("label").is_not_null())
n_row, n_pos = samp3.height, int(samp3["label"].sum())
ps = pl.read_parquet(INTERIM / "panel_sample.parquet")
key_self = set(zip(samp3["Stkcd"].to_list(), samp3["year"].to_list()))
key_saved = set(zip(ps["firm_id"].to_list(), ps["year"].to_list()))
same_keys = key_self == key_saved
saved_pos = int(ps["label"].sum())
rec("C2", "样本框独立重算（年初商誉>0, gap==1, 2016–2023；主口径标签）",
    n_row == 12354 and n_pos == 5803 and same_keys and saved_pos == 5803,
    f"独立重算 {n_row} 行 / 正样本 {n_pos}；落盘 panel_sample {ps.height} 行 / 正样本 {saved_pos}；键集合完全一致={same_keys}")

# ---------- C3 随机抽 3 个正样本回原始表 ----------
rng = np.random.default_rng(42)
pos_rows = ps.filter(pl.col("label") == 1).select(["firm_id", "year"]).to_pandas()
pick = pos_rows.iloc[rng.choice(len(pos_rows), 3, replace=False)]
ok3, det3 = True, []
for _, r in pick.iterrows():
    fid, yr = r["firm_id"], int(r["year"])
    sub = g1[(g1["stkcd"] == fid) & (g1["year"] == yr)]
    s_amt = float(sub["amt"].sum())
    ok = (len(sub) > 0) and (s_amt > 0)
    ok3 = ok3 and ok
    det3.append(f"({fid},{yr})→原始表{len(sub)}行/Category=2/本期增加合计={s_amt:,.0f}/label={int(ok)}")
rec("C3", "随机抽 3 个正样本回原始商誉表核对", ok3, "；".join(det3))

# ---------- C4 特征命名与时点 ----------
f1 = pl.read_parquet(PROC / "features_t1.parquet")
f2 = pl.read_parquet(PROC / "features_t2.parquet")
flist = pd.read_csv(TAB / "feature_list.csv")
feat_names = set(flist["feature"])
base_cols = {"firm_id", "year", "label", "split"}
t1_cols = set(f1.columns) - base_cols
t1_feats = {c for c in t1_cols if not c.endswith("_isna")}
name_ok = all(("_t1" in c) for c in t1_feats) and len(t1_feats) == 40
t2_cols = set(f2.columns) - base_cols
t2_feats = {c for c in t2_cols if not c.endswith("_isna")}
name2_ok = all(("_t2" in c) for c in t2_feats) and len(t2_feats) == 40
# 逐行核对 roa_t1(t) == roa(t-1)（用 panel_base 的年度 roa 独立重算）
pb = pl.read_parquet(INTERIM / "panel_base.parquet").sort(["firm_id", "year"])
pb = pb.with_columns(
    pl.col("roa").shift(1).over("firm_id").alias("roa_lag1"),
    (pl.col("year") - pl.col("year").shift(1).over("firm_id")).alias("gap"),
    pl.col("gw_ta").shift(1).over("firm_id").alias("gw_ta_lag1"),
)
chk = f1.select(["firm_id", "year", "roa_t1", "gw_ta_t1"]).join(
    pb.select(["firm_id", "year", "roa_lag1", "gw_ta_lag1", "gap"]), on=["firm_id", "year"], how="left")
sub = chk.filter((pl.col("gap") == 1) & pl.col("roa_lag1").is_not_null() & pl.col("roa_t1").is_not_null())
diff_roa = (sub["roa_t1"] - sub["roa_lag1"]).abs().max() if sub.height else float("nan")
sub2 = chk.filter((pl.col("gap") == 1) & pl.col("gw_ta_lag1").is_not_null() & pl.col("gw_ta_t1").is_not_null())
diff_gw = (sub2["gw_ta_t1"] - sub2["gw_ta_lag1"]).abs().max() if sub2.height else float("nan")
# 3 年滚动：取一个公司连续年份手工核对 roa_t1_3yr
pb2 = pb.with_columns(pl.col("roa").shift(1).over("firm_id").alias("r1"),
                      pl.col("roa").shift(2).over("firm_id").alias("r2"),
                      pl.col("roa").shift(3).over("firm_id").alias("r3"))
pb2 = pb2.with_columns(((pl.col("r1") + pl.col("r2") + pl.col("r3")) / 3).alias("r3y"))
chk3 = f1.select(["firm_id", "year", "roa_t1_3yr"]).join(
    pb2.select(["firm_id", "year", "r3y", "r1", "r2", "r3"]), on=["firm_id", "year"], how="left")
c3 = chk3.filter(pl.col("r3y").is_not_null() & pl.col("roa_t1_3yr").is_not_null())
diff_3yr = (c3["roa_t1_3yr"] - c3["r3y"]).abs().max() if c3.height else float("nan")
n_c3 = c3.height
rec("C4", "特征时点：命名后缀 + roa_t1/gw_ta_t1 逐行等于 t-1 + 3 年滚动=t-1..t-3 均值",
    name_ok and name2_ok and diff_roa < 1e-9 and diff_gw < 1e-9 and diff_3yr < 1e-9,
    f"t1 数值特征 {len(t1_feats)} 个全带 _t1；t2 {len(t2_feats)} 个全带 _t2；roa_t1 最大差 {diff_roa:.2e}；"
    f"gw_ta_t1 最大差 {diff_gw:.2e}；3yr 核对 {n_c3} 行最大差 {diff_3yr:.2e}")

# ---------- C5 缩尾/标准化仅训练年 ----------
pp = pd.read_csv(TAB / "preprocess_params_t1.csv")
train = f1.filter((pl.col("year") >= 2016) & (pl.col("year") <= 2020)).to_pandas()
allf = f1.to_pandas()
max_lo_diff, max_hi_diff, max_mean_diff, max_std_diff, max_med_diff = 0.0, 0.0, 0.0, 0.0, 0.0
n_diff_all = 0
for _, row in pp.iterrows():
    c = row["feature"]
    s_tr = train[c].dropna().astype(float)
    s_all = allf[c].dropna().astype(float)
    if len(s_tr) == 0:
        continue
    lo, hi, med = float(np.quantile(s_tr, 0.01)), float(np.quantile(s_tr, 0.99)), float(s_tr.median())
    max_lo_diff = max(max_lo_diff, abs(lo - row["winsor_lo"]))
    max_hi_diff = max(max_hi_diff, abs(hi - row["winsor_hi"]))
    max_med_diff = max(max_med_diff, abs(med - row["train_median"]))
    # 标准化参数 = 训练年中位数填补 + 缩尾后的均值/标准差
    s_filled = train[c].astype(float).fillna(med).clip(lower=lo, upper=hi)
    max_mean_diff = max(max_mean_diff, abs(s_filled.mean() - row["train_mean"]))
    max_std_diff = max(max_std_diff, abs(s_filled.std(ddof=0) - row["train_std"]))
    if abs(np.quantile(s_all, 0.01) - row["winsor_lo"]) > 1e-6:
        n_diff_all += 1
ok5 = max_lo_diff < 1e-6 and max_hi_diff < 1e-6 and max_med_diff < 1e-6 and max_mean_diff < 1e-6 \
      and max_std_diff < 1e-6 and n_diff_all > 0
rec("C5", "缩尾/标准化参数仅训练年拟合（独立重算比对）", ok5,
    f"40 特征重算：lo 最大差 {max_lo_diff:.1e}，hi {max_hi_diff:.1e}，median {max_med_diff:.1e}，"
    f"mean {max_mean_diff:.1e}，std {max_std_diff:.1e}；若用全样本分位，{n_diff_all} 个特征下界会不同（证明不是全样本拟合）")

# ---------- C6 切分 ----------
ftr = pl.read_parquet(PROC / "features_t1_tree.parquet")
spl = ftr.group_by("split").agg(n=pl.len(), pos=pl.col("label").sum(),
                               ymin=pl.col("year").min(), ymax=pl.col("year").max()).sort("split")
ss = pd.read_csv(TAB / "split_summary_t1.csv")
m = spl.to_pandas().merge(ss, on="split")
yrs = {w: set(ftr.filter(pl.col("split") == w)["year"].unique().to_list()) for w in ["train", "val", "test"]}
ok6 = (len(m) == 3) and (m["n_x"].tolist() == m["n_y"].tolist()) and (m["pos_x"].tolist() == m["pos_y"].tolist()) \
      and (yrs["train"] == set(range(2016, 2021))) and (yrs["val"] == {2021}) and (yrs["test"] == {2022, 2023}) \
      and len(yrs["train"] & yrs["val"]) == 0 and len(yrs["train"] & yrs["test"]) == 0 and len(yrs["val"] & yrs["test"]) == 0
rec("C6", "切分：train 2016–2020 / val 2021 / test 2022–2023，计数一致", ok6,
    "; ".join(f"{r['split']}: n={r['n_x']}, pos={r['pos_x']}, {int(r['ymin'])}–{int(r['ymax'])}" for _, r in m.iterrows()))

# ---------- C7 指标独立重算 ----------
mm = pd.read_csv(TAB / "metrics_main.csv")
ok7, det7 = True, []
for model in ["lr", "xgb", "lgbm"]:
    for split_name in ["val", "test"]:
        f = PRED / f"{model}_full_t1_{split_name}.parquet"
        d = pl.read_parquet(f).to_pandas()
        y = d["label"].values.astype(int)
        p = d["prob"].values.astype(float)
        auc = roc_auc_score(y, p)
        ap = average_precision_score(y, p)
        k = max(1, int(round(0.10 * len(y))))
        idx = np.argsort(-p)[:k]
        rec10 = y[idx].sum() / max(y.sum(), 1)
        prec10 = y[idx].mean()
        lift = prec10 / max(y.mean(), 1e-9)
        row = mm[(mm["model"] == model) & (mm["split"] == split_name)].iloc[0]
        # 表内数值分别保留 5 位/3 位小数，按各自舍入精度设容差
        ok = (abs(auc - row["auc"]) < 1e-5 and abs(ap - row["pr_auc"]) < 1e-5 and
              abs(rec10 - row["recall_top10"]) < 1e-5 and abs(prec10 - row["precision_top10"]) < 1e-5 and
              abs(lift - row["lift_top10"]) < 1e-3)
        ok7 = ok7 and ok
        det7.append(f"{model}/{split_name}: AUC {auc:.4f} vs {row['auc']:.4f}, PR-AUC {ap:.4f} vs {row['pr_auc']:.4f}")
rec("C7", "指标独立重算（逐样本预测 → AUC/PR-AUC/Recall@Top10%）", ok7, "；".join(det7))

summary = {"n_pass": sum(1 for r in results if r["status"] == "PASS"), "n_total": len(results),
           "all_pass": all(r["status"] == "PASS" for r in results), "checks": results}
print("\nRESULT:", "ALL PASS" if summary["all_pass"] else "HAS FAIL", f"({summary['n_pass']}/{summary['n_total']})")
out = DELIVERY / "outputs" / "tables" / "selfcheck_independent.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
sys.exit(0 if summary["all_pass"] else 1)
