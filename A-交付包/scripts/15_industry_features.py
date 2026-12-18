# -*- coding: utf-8 -*-
"""15 行业特征工程：行业归属时点对齐 + 行业减值率 / 相对商誉暴露度特征。

背景：现有 38 个特征无行业维度，而商誉减值存在明显的行业共振（同行业公司
      受同一轮并购潮与监管周期影响）。本脚本构造 3 个行业特征（全部 t−1 对齐）：
  - ind_impair_rate_t1      公司所属行业门类在 t−1 年的减值率
                            （t−1 年减值在 t 年末决策时已全部披露，天然无泄漏）
  - ind_impair_rate_t1_hist 更保守版本：行业在 ≤t−2 全部年份的合并减值率
                            （答辩备胎，排除任何同年度信息）
  - gw_vs_ind_t1            公司商誉/总资产(t−1) ÷ 同行业公司同年中位数（相对暴露度）

口径与防泄漏：
  - 行业归属：CSMAR 上市公司行业分类表（证监会2012年版，P0207），每 firm-year 取
    ImplementDate ≤ 当年 1 月 1 日的最近一条记录；更早无记录的用最早记录兜底并打
    ind_fallback 标记；整表无记录的公司 → 3 个特征全为缺失（交给指示列）
  - 行业代码取门类（首字母，如 C/J），保证每个行业-年度有足够公司数
  - 行业减值率/中位数只用建模样本框（年初商誉>0 且标签可判定）内的公司计算
  - 预处理（缩尾 1%/99%、中位数填补、z-score）完全复刻 04 的做法、只在训练年拟合
    → 本脚本不改动 04 的任何产出，含行业特征的新表另存为 features_t1_ind_*，
      原 features_t1_{tree,lr}.parquet 保持不变
产出：
  - data/processed/industry_t1_features.parquet   3 个行业特征（原始尺度）
  - data/processed/features_t1_ind_tree.parquet   38+3 特征 + 41 指示列（缺失保留）
  - data/processed/features_t1_ind_lr.parquet     同上（训练年填补 + z-score）
  - outputs/tables/preprocess_params_t1_ind.csv   行业特征训练年预处理参数
  - outputs/tables/industry_match_audit.csv       行业匹配与单元规模审计
  - logs/15_industry_features.log
"""
import sys
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import (RAW, DATA_INTERIM, DATA_PROCESSED, OUT_TABLES, LOGS,
                     TRAIN_YEARS, VAL_YEARS, TEST_YEARS, WINSOR_LOW, WINSOR_HIGH)  # noqa: E402

IND_FILE = RAW / "上市公司行业分类表" / "STK_INDUSTRYCLASS.xlsx"
IND_STD = "P0207"          # 证监会行业分类2012年版
# 粒度：1=门类（首字母，如 C，默认主交付）；3=大类（门类字母+2位数字，如 C39），
# 运行 `python 15_industry_features.py 3` 作粒度对照（大类级）
TOP_K = int(sys.argv[1]) if len(sys.argv) > 1 else 1
SUFFIX = "" if TOP_K == 1 else f"_cls{TOP_K}"

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def load_industry():
    """读取行业分类表 → {firm_id: [(ImplementDate, IndustryCode), ...]}（仅 P0207）"""
    df = pd.read_excel(IND_FILE)
    df = df[~df["Symbol"].astype(str).isin(["股票代码", "没有单位"])].copy()
    df["Symbol"] = df["Symbol"].astype(str).str.zfill(6)
    df = df[df["IndustryClassificationID"] == IND_STD].copy()
    df["ImplementDate"] = pd.to_datetime(df["ImplementDate"])
    df["ind_code"] = df["IndustryCode"].astype(str).str[:TOP_K]
    rec = {}
    for fid, g in df.groupby("Symbol"):
        rec[fid] = sorted(zip(g["ImplementDate"].tolist(), g["ind_code"].tolist()))
    log(f"行业表（{IND_STD}）：{len(df)} 行，{len(rec)} 家公司，"
        f"每公司记录数中位数 {pd.Series([len(v) for v in rec.values()]).median():.0f}")
    return rec


def assign_industry(rec, firm_id, year):
    """返回 (门类码, 匹配状态)。eligible = ImplementDate ≤ 当年 1 月 1 日。"""
    r = rec.get(firm_id)
    if not r:
        return None, "no_record"
    cutoff = pd.Timestamp(year=year, month=1, day=1)
    elig = [x for x in r if x[0] <= cutoff]
    if elig:
        return elig[-1][1], "matched"
    return r[0][1], "fallback_earliest"


def build_industry_features():
    """生成 3 个行业特征（原始尺度），键 (firm_id, year) 与 features_t1 一致。"""
    f1 = pl.read_parquet(DATA_PROCESSED / "features_t1.parquet")
    sample = f1.select(["firm_id", "year", "label"])
    log(f"建模样本 {sample.shape[0]} 行（{sorted(sample['year'].unique().to_list())}）")

    rec = load_industry()

    # ---- 行业归属（时点对齐） ----
    assigned = sample.with_columns([
        pl.struct(["firm_id", "year"]).map_elements(
            lambda r: assign_industry(rec, r["firm_id"], r["year"])[0],
            return_dtype=pl.String).alias("ind_code"),
        pl.struct(["firm_id", "year"]).map_elements(
            lambda r: assign_industry(rec, r["firm_id"], r["year"])[1],
            return_dtype=pl.String).alias("ind_match_status"),
    ])
    st = assigned.group_by("ind_match_status").agg(pl.len()).sort("ind_match_status")
    log("\n行业匹配状态:\n", st)
    log("未匹配公司:", assigned.filter(pl.col("ind_match_status") == "no_record")["firm_id"].unique().to_list())

    # ---- 行业-年度减值率（用 panel_base 建模样本框） ----
    pb = pl.read_parquet(DATA_INTERIM / "panel_base.parquet")
    lab = (pb.filter((pl.col("in_sample") == 1) & (pl.col("label").is_not_null()))
             .select(["firm_id", "year", "label", "gw_ta"]))
    lab_ind = lab.join(assigned.select(["firm_id", "year", "ind_code"]), on=["firm_id", "year"], how="left")
    cell = (lab_ind.filter(pl.col("ind_code").is_not_null())
            .group_by(["ind_code", "year"]).agg([
                pl.len().alias("n_firms"),
                pl.col("label").sum().alias("n_pos"),
            ]).with_columns((pl.col("n_pos") / pl.col("n_firms")).alias("rate")))
    log(f"\n行业-年度单元数 {cell.shape[0]}，单元公司数中位数 "
        f"{cell['n_firms'].median():.0f}，最小 {cell['n_firms'].min()}，最大 {cell['n_firms'].max()}")

    # t−1 当年率：cell 平移一年
    cell_prev = cell.select(["ind_code", "year", "rate", "n_firms"]).with_columns(
        (pl.col("year") + 1).alias("year")).rename({"rate": "ind_impair_rate_t1", "n_firms": "n_firms_t1"})
    # 历史合并率（≤t−2）：对每个 (ind_code, year t) 汇总 year ≤ t−2 的全部单元
    cell_pd = cell.to_pandas()
    hist_rows = []
    for code, g in cell_pd.groupby("ind_code"):
        g = g.sort_values("year")
        for y in sorted(assigned["year"].unique().to_list()):
            sub = g[g["year"] <= y - 2]
            if len(sub) > 0 and sub["n_firms"].sum() > 0:
                hist_rows.append({"ind_code": code, "year": y,
                                  "ind_impair_rate_t1_hist": sub["n_pos"].sum() / sub["n_firms"].sum(),
                                  "hist_years": len(sub)})
    hist = pl.DataFrame(hist_rows) if hist_rows else pl.DataFrame(
        schema={"ind_code": pl.String, "year": pl.Int64,
                "ind_impair_rate_t1_hist": pl.Float64, "hist_years": pl.Int64})

    # ---- 相对商誉暴露度：gw_ta(t−1) / 行业同年中位数 ----
    pb_prev = pb.select(["firm_id", "year", "gw_ta"]).with_columns(
        (pl.col("year") + 1).alias("year")).rename({"gw_ta": "gw_ta_prev"})
    firm_prev = assigned.join(pb_prev, on=["firm_id", "year"], how="left")
    ind_prev = (firm_prev.filter(pl.col("ind_code").is_not_null() & pl.col("gw_ta_prev").is_not_null())
                .group_by(["ind_code", "year"])
                .agg(pl.col("gw_ta_prev").median().alias("ind_gw_ta_median")))
    ind_prev_y = ind_prev.with_columns((pl.col("year") + 1).alias("year")).rename(
        {"ind_gw_ta_median": "ind_gw_ta_median_t1"})

    out = (assigned
           .join(cell_prev, on=["ind_code", "year"], how="left")
           .join(hist, on=["ind_code", "year"], how="left")
           .join(pb_prev, on=["firm_id", "year"], how="left")
           .join(ind_prev_y, on=["ind_code", "year"], how="left")
           .with_columns([
               (pl.col("gw_ta_prev") / pl.col("ind_gw_ta_median_t1")).alias("gw_vs_ind_t1"),
           ])
           .select(["firm_id", "year", "label", "ind_code", "ind_match_status",
                    "ind_impair_rate_t1", "ind_impair_rate_t1_hist", "gw_vs_ind_t1",
                    "n_firms_t1", "hist_years"]))
    for c in ("ind_impair_rate_t1", "ind_impair_rate_t1_hist", "gw_vs_ind_t1"):
        n_na = out[c].null_count()
        log(f"{c}: 缺失 {n_na} ({n_na / out.shape[0]:.2%})")
    out.write_parquet(DATA_PROCESSED / f"industry_t1_features{SUFFIX}.parquet")
    return out


def preprocess_augmented(ind):
    """复刻 04 的预处理，作用于 features_t1 + 3 个行业特征 → tree/lr 两个 flavor。"""
    f1 = pl.read_parquet(DATA_PROCESSED / "features_t1.parquet")
    ind_s = ind.select(["firm_id", "year", "ind_impair_rate_t1", "ind_impair_rate_t1_hist", "gw_vs_ind_t1"])
    df = f1.join(ind_s, on=["firm_id", "year"], how="left")
    # 缺失指示列：对全部 41 个特征统一生成（复刻 04 的约定，保证与原表结构对齐）
    feat_all = [c for c in df.columns if c not in ("firm_id", "year", "label")]
    df = df.with_columns([(pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_isna")) for c in feat_all])

    df = df.with_columns(
        pl.when(pl.col("year").is_in(TRAIN_YEARS)).then(pl.lit("train"))
          .when(pl.col("year").is_in(VAL_YEARS)).then(pl.lit("val"))
          .when(pl.col("year").is_in(TEST_YEARS)).then(pl.lit("test"))
          .otherwise(pl.lit("drop")).alias("split"))
    df = df.filter(pl.col("split") != "drop")
    feat_cols = [c for c in df.columns if c not in ("firm_id", "year", "label", "split") and not c.endswith("_isna")]
    ind_all = [c for c in df.columns if c.endswith("_isna")]
    train = df.filter(pl.col("split") == "train")
    log(f"\n增广特征表 {df.shape[0]} 行 × {len(feat_cols)} 特征 + {len(ind_all)} 指示列；"
        f"train {train.shape[0]} 行")

    # ---- 缩尾/填补/标准化参数：全部在训练年拟合（含 3 个新特征） ----
    params = []
    for c in feat_cols:
        s = train[c].drop_nulls()
        lo = float(s.quantile(WINSOR_LOW, interpolation="linear")) if s.len() > 0 else None
        hi = float(s.quantile(WINSOR_HIGH, interpolation="linear")) if s.len() > 0 else None
        med = float(s.median()) if s.len() > 0 else 0.0
        s_filled = train[c].fill_null(med).clip(lo, hi)
        mu = float(s_filled.mean())
        sd = float(s_filled.std(ddof=0)) or 1.0
        if sd == 0:
            sd = 1.0
        params.append({"feature": c, "winsor_lo": lo, "winsor_hi": hi, "train_median": med,
                       "train_mean": mu, "train_std": sd,
                       "n_null_train": int(train[c].null_count()),
                       "n_null_all": int(df[c].null_count())})
    pl.DataFrame(params).write_csv(OUT_TABLES / f"preprocess_params_t1_ind{SUFFIX}.csv")

    clip_exprs = [pl.col(p["feature"]).clip(p["winsor_lo"], p["winsor_hi"]).alias(p["feature"])
                  for p in params if p["winsor_lo"] is not None]
    df = df.with_columns(clip_exprs)

    keep_meta = ["firm_id", "year", "label", "split"]
    tree_out = df.select(keep_meta + feat_cols + ind_all)
    tree_out.write_parquet(DATA_PROCESSED / f"features_t1_ind_tree{SUFFIX}.parquet")
    log(f"树模型输入: features_t1_ind_tree{SUFFIX}.parquet（{tree_out.shape[0]} × {tree_out.shape[1]}）")

    lr_exprs = [(((pl.col(p["feature"]).fill_null(p["train_median"]) - p["train_mean"]) / p["train_std"])
                 ).alias(p["feature"]) for p in params]
    lr = df.with_columns(list(lr_exprs)).select(keep_meta + feat_cols + ind_all)
    assert lr.select(feat_cols).null_count().to_series().sum() == 0, "LR 输入仍有缺失"
    lr.write_parquet(DATA_PROCESSED / f"features_t1_ind_lr{SUFFIX}.parquet")
    log(f"LR 输入: features_t1_ind_lr{SUFFIX}.parquet（{lr.shape[0]} × {lr.shape[1]}）")


def audit(ind):
    """行业匹配审计：按年 + 单元规模"""
    rows = []
    for y in sorted(ind["year"].unique().to_list()):
        g = ind.filter(pl.col("year") == y)
        n = g.shape[0]
        rows.append({
            "year": y,
            "n": n,
            "share_matched": round(float((g["ind_match_status"] == "matched").mean()), 4),
            "share_fallback": round(float((g["ind_match_status"] == "fallback_earliest").mean()), 4),
            "share_no_record": round(float((g["ind_match_status"] == "no_record").mean()), 4),
            "na_ind_impair_rate_t1": int(g["ind_impair_rate_t1"].null_count()),
            "na_ind_impair_rate_t1_hist": int(g["ind_impair_rate_t1_hist"].null_count()),
            "na_gw_vs_ind_t1": int(g["gw_vs_ind_t1"].null_count()),
        })
    a = pl.DataFrame(rows).sort("year")
    a.write_csv(OUT_TABLES / f"industry_match_audit{SUFFIX}.csv")
    log("\n行业匹配审计（industry_match_audit）:\n", a)
    return a


def main():
    log("=" * 70)
    log(f"15 行业特征工程（证监会2012版，粒度 TOP_K={TOP_K}，t−1 对齐）")
    log("=" * 70)
    ind = build_industry_features()
    audit(ind)
    preprocess_augmented(ind)
    (LOGS / f"15_industry_features{SUFFIX}.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
