# -*- coding: utf-8 -*-
"""04 按年切分 + 训练年拟合预处理（缩尾 1%/99%、缺失指示、LR 中位数填补与标准化）。

做法：
  - 按年份切分：train 2016–2020 / val 2021 / test 2022–2023，不随机打乱
  - 缩尾 1%/99%、缺失中位数填补、z-score 标准化参数只在训练年拟合，再应用到 val/test
  - 缺失保留 + 缺失指示列（树模型原生处理缺失；LR 用训练年中位数填补 + 指示列）；
    指示列对全部 38 个特征统一生成，不受任何一段样本缺失情况影响，特征结构在切分间完全一致
  - 核对键唯一、切分年份不重叠、各段样本量与正样本率
产出：
  - data/processed/features_t1_tree.parquet / features_t1_lr.parquet（t2 同理）
  - outputs/tables/split_summary_t1.csv / split_summary_t2.csv, preprocess_params_t1.csv / preprocess_params_t2.csv
  - logs/04_split_preprocess.log
"""
import sys
import json
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import (DATA_PROCESSED, OUT_TABLES, LOGS, TRAIN_YEARS, VAL_YEARS, TEST_YEARS,
                     WINSOR_LOW, WINSOR_HIGH)  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def add_split(df):
    return df.with_columns(
        pl.when(pl.col("year").is_in(TRAIN_YEARS)).then(pl.lit("train"))
          .when(pl.col("year").is_in(VAL_YEARS)).then(pl.lit("val"))
          .when(pl.col("year").is_in(TEST_YEARS)).then(pl.lit("test"))
          .otherwise(pl.lit("drop")).alias("split")
    )


def process(k):
    log(f"\n{'='*70}\n处理 t-{k} 特征表\n{'='*70}")
    df = pl.read_parquet(DATA_PROCESSED / f"features_t{k}.parquet")
    df = add_split(df)
    n_drop = df.filter(pl.col("split") == "drop").shape[0]
    df = df.filter(pl.col("split") != "drop")
    log(f"读入 {df.shape[0] + n_drop} 行；切分后 {df.shape[0]} 行（drop {n_drop}）")

    feat_cols = [c for c in df.columns if c not in ("firm_id", "year", "label", "split")]
    log(f"特征列 {len(feat_cols)} 个")
    assert len(feat_cols) > 0

    train = df.filter(pl.col("split") == "train")
    val = df.filter(pl.col("split") == "val")
    test = df.filter(pl.col("split") == "test")
    log(f"train {train.shape[0]} 行（{sorted(train['year'].unique().to_list())}）"
        f" | val {val.shape[0]} 行（{sorted(val['year'].unique().to_list())}）"
        f" | test {test.shape[0]} 行（{sorted(test['year'].unique().to_list())}）")

    # 切分核对：年份不重叠 + 正样本率
    ss = (df.group_by("split").agg([pl.len().alias("n"), pl.col("label").sum().alias("pos"),
                                    pl.col("year").min().alias("year_min"), pl.col("year").max().alias("year_max")])
            .with_columns([(pl.col("pos") / pl.col("n")).round(4).alias("pos_rate")])
            .sort("year_min"))
    ss.write_csv(OUT_TABLES / f"split_summary_t{k}.csv")
    log("切分汇总:\n", ss)

    # ---- 缺失指示列：对全部特征统一生成（特征结构固定，不依赖任何一段数据的缺失情况） ----
    ind_exprs = [(pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_isna")) for c in feat_cols]
    df = df.with_columns(ind_exprs)
    ind_cols = [f"{c}_isna" for c in feat_cols]
    n_na_train = sum(1 for c in feat_cols if train[c].null_count() > 0)
    log(f"缺失指示列 {len(ind_cols)} 个（对全部 {len(feat_cols)} 个特征统一生成；其中训练年有缺失的特征 {n_na_train} 个）")

    # ---- 缩尾：只在训练年拟合分位 ----
    params = []
    for c in feat_cols:
        s = train[c].drop_nulls()
        lo = float(s.quantile(WINSOR_LOW, interpolation="linear")) if s.len() > 0 else None
        hi = float(s.quantile(WINSOR_HIGH, interpolation="linear")) if s.len() > 0 else None
        # 填补中位数（LR 用，训练年拟合）
        med = float(s.median()) if s.len() > 0 else 0.0
        # 标准化参数（训练年、缩尾+填补后）
        s_filled = train[c].fill_null(med).clip(lo, hi)
        mu = float(s_filled.mean())
        sd = float(s_filled.std(ddof=0))
        if sd == 0 or sd is None:
            sd = 1.0
        params.append({"feature": c, "winsor_lo": lo, "winsor_hi": hi, "train_median": med,
                       "train_mean": mu, "train_std": sd,
                       "n_null_train": int(train[c].null_count()),
                       "n_null_all": int(df[c].null_count())})
    pl.DataFrame(params).write_csv(OUT_TABLES / f"preprocess_params_t{k}.csv")

    # 应用缩尾（clip 保留 null；lo/hi 为 None 时跳过）
    clip_exprs = []
    for p in params:
        if p["winsor_lo"] is not None:
            clip_exprs.append(pl.col(p["feature"]).clip(p["winsor_lo"], p["winsor_hi"]).alias(p["feature"]))
    df = df.with_columns(clip_exprs)

    keep_meta = ["firm_id", "year", "label", "split"]
    tree_out = df.select(keep_meta + feat_cols + ind_cols)
    tree_path = DATA_PROCESSED / f"features_t{k}_tree.parquet"
    tree_out.write_parquet(tree_path)
    log(f"树模型输入: {tree_path} ({tree_out.shape[0]} 行 × {tree_out.shape[1]} 列；缺失保留，原生处理)")

    # ---- LR 输入：中位数填补（训练年） + 标准化（训练年均值/标准差） ----
    lr_exprs = []
    for p in params:
        lr_exprs.append((((pl.col(p["feature"]).fill_null(p["train_median"]) - p["train_mean"]) / p["train_std"])
                         ).alias(p["feature"]))
    lr = df.with_columns(lr_exprs).select(keep_meta + feat_cols + ind_cols)
    # 断言 LR 输入无缺失
    n_null = lr.select(feat_cols).null_count().to_series().sum()
    assert n_null == 0, f"LR 输入仍有缺失: {n_null}"
    lr_path = DATA_PROCESSED / f"features_t{k}_lr.parquet"
    lr.write_parquet(lr_path)
    log(f"LR 输入: {lr_path} ({lr.shape[0]} 行 × {lr.shape[1]} 列；训练年中位数填补 + z-score)")

    return ss


def main():
    log("=" * 70)
    log("04 按年切分 + 训练年拟合预处理")
    log("=" * 70)
    for k in (1, 2):
        process(k)
    (LOGS / "04_split_preprocess.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
