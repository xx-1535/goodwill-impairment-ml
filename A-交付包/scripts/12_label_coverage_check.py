# -*- coding: utf-8 -*-
"""12 标签口径核查：按年覆盖率（是否 2018 前后有断点）+ 正样本金额分布。

做法：
  - 读 panel_base.parquet，样本框 in_sample==1（年初商誉>0）
  - 按年统计：潜在样本数、有商誉表记录占比、有记录但合计行为空占比
    （=未知标签，剔除）、无记录占比（按假设 A1 记为负）、可判定样本正样本率
  - 正样本金额分布：合计行金额 / 年初商誉（gw_prev）的分位与小额占比
    （若金额分布出现大量极小值，说明"商誉减值>0"可能由会计处理而非实质风险驱动）
参考：data_audit.md §D、data_dictionary.md 假设 A1/A7
产出：
  - outputs/tables/label_coverage_by_year.csv
  - outputs/tables/label_positive_amount_distribution.csv
  - logs/12_label_coverage_check.log
"""
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import DATA_INTERIM, OUT_TABLES, LOGS  # noqa: E402

LOG = []


def log(*args):
    m = " ".join(str(a) for a in args)
    LOG.append(m); print(m)


def main():
    log("=" * 70)
    log("12 标签口径核查：按年覆盖率 + 正样本金额分布")
    log("=" * 70)

    base = pl.read_parquet(DATA_INTERIM / "panel_base.parquet")
    pot = base.filter(pl.col("in_sample") == 1)
    log(f"样本框 in_sample==1：{pot.shape[0]} 行")

    cov = (pot.group_by("year").agg([
        pl.len().alias("n_potential"),
        pl.col("has_gw_record").cast(pl.Int8).mean().round(4).alias("share_has_record"),
        (pl.col("label_status") == "unknown_total_null").mean().round(4).alias("share_record_total_null"),
        (pl.col("label_status") == "negative_no_record").mean().round(4).alias("share_no_record"),
        pl.col("label").is_not_null().sum().alias("n_labeled"),
        pl.col("label").sum().alias("positives"),
    ]).with_columns(
        (pl.col("positives") / pl.col("n_labeled")).round(4).alias("pos_rate_labeled")
    ).select([
        "year", "n_potential", "share_has_record", "share_record_total_null",
        "share_no_record", "n_labeled", "positives", "pos_rate_labeled",
    ]).sort("year"))
    cov.write_csv(OUT_TABLES / "label_coverage_by_year.csv")
    log("\n按年覆盖率（label_coverage_by_year）:\n", cov)

    pos = pot.filter(pl.col("label") == 1).with_columns(
        (pl.col("impair_amt") / pl.col("gw_prev")).alias("amt_to_begin_gw")
    )
    dist = pos.select([
        pl.len().alias("n_positive"),
        pl.col("amt_to_begin_gw").quantile(0.10).round(5).alias("p10"),
        pl.col("amt_to_begin_gw").quantile(0.25).round(5).alias("p25"),
        pl.col("amt_to_begin_gw").median().round(5).alias("p50"),
        pl.col("amt_to_begin_gw").quantile(0.75).round(5).alias("p75"),
        pl.col("amt_to_begin_gw").quantile(0.90).round(5).alias("p90"),
        (pl.col("amt_to_begin_gw") < 0.001).mean().round(4).alias("share_lt_0p1pct_of_begin_gw"),
        (pl.col("amt_to_begin_gw") < 0.01).mean().round(4).alias("share_lt_1pct_of_begin_gw"),
        (pl.col("amt_to_begin_gw") < 0.05).mean().round(4).alias("share_lt_5pct_of_begin_gw"),
    ])
    dist.write_csv(OUT_TABLES / "label_positive_amount_distribution.csv")
    log("\n正样本金额分布（合计行金额 / 年初商誉，label_positive_amount_distribution）:\n", dist)

    (LOGS / "12_label_coverage_check.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
