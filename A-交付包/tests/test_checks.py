# -*- coding: utf-8 -*-
"""冒烟测试：键唯一 / 行数守恒 / 无泄漏 / 切分不重叠 / 预测可用。

检查内容：复合键唯一、样本框计数、特征命名只含 t-1/t-2 后缀、逐行对齐与滚动公式、
          训练年拟合参数、切分年份不重叠、预测文件读回可用。
运行：python tests/test_checks.py
"""
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _config import DATA_INTERIM, DATA_PROCESSED, OUT_PRED  # noqa: E402

FAIL = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAIL.append(msg)


def main():
    base = pl.read_parquet(DATA_INTERIM / "panel_base.parquet")
    smp = pl.read_parquet(DATA_INTERIM / "panel_sample.parquet")
    f1 = pl.read_parquet(DATA_PROCESSED / "features_t1.parquet")
    f2 = pl.read_parquet(DATA_PROCESSED / "features_t2.parquet")
    t1_tree = pl.read_parquet(DATA_PROCESSED / "features_t1_tree.parquet")
    t1_lr = pl.read_parquet(DATA_PROCESSED / "features_t1_lr.parquet")

    print("== 1. 键唯一 ==")
    check(base.select(["firm_id", "year"]).is_duplicated().sum() == 0, "panel_base (firm_id, year) 唯一")
    check(smp.select(["firm_id", "year"]).is_duplicated().sum() == 0, "panel_sample (firm_id, year) 唯一")
    check(f1.select(["firm_id", "year"]).is_duplicated().sum() == 0, "features_t1 (firm_id, year) 唯一")

    print("== 2. 样本框 ==")
    check(smp.shape[0] == 16362, f"panel_sample 行数 16362（实际 {smp.shape[0]}）")
    check(int(smp["label"].sum()) == 5803, f"样本框正样本 5803（实际 {int(smp['label'].sum())}）")
    check(set(smp["year"].unique().to_list()) == set(range(2016, 2024)), "样本年份 2016–2023")

    print("== 3. 无泄漏：特征命名只含 t-1 / t-2 后缀 ==")
    feat1 = [c for c in f1.columns if c not in ("firm_id", "year", "label")]
    ok1 = all(c.endswith("_t1") or c.endswith("_t1_3yr") for c in feat1)
    check(ok1 and len(feat1) == 40, f"features_t1 的 {len(feat1)} 个特征全部是 t-1 对齐")
    feat2 = [c for c in f2.columns if c not in ("firm_id", "year", "label")]
    check(all(c.endswith("_t2") or c.endswith("_t2_3yr") for c in feat2) and len(feat2) == 40,
          f"features_t2 的 {len(feat2)} 个特征全部是 t-2 对齐")
    ind_t1 = [c for c in t1_tree.columns if c.endswith("_isna")]
    ind_t2 = [c for c in pl.read_parquet(DATA_PROCESSED / "features_t2_tree.parquet").columns if c.endswith("_isna")]
    check(len(ind_t1) == 40 and len(ind_t2) == 40,
          f"缺失指示列对全部特征统一生成（t1 {len(ind_t1)} 个、t2 {len(ind_t2)} 个）")

    print("== 4. 对齐正确性：roa_t1(t) == roa(t-1)，3yr 均值 ===")
    ref = base.select(["firm_id", "year", "roa", "gw_ta"]).with_columns(
        (pl.col("year") + 1).alias("year"), pl.col("roa").alias("roa_prev"), pl.col("gw_ta").alias("gw_prev_ref"))
    m = f1.select(["firm_id", "year", "roa_t1", "gw_ta_t1"]).join(ref, on=["firm_id", "year"], how="left")
    mis = m.filter((pl.col("roa_t1") - pl.col("roa_prev")).abs() > 1e-12).shape[0]
    check(mis == 0, f"roa_t1 与上年 roa 逐行相等（不一致 {mis} 行）")
    mis2 = m.filter((pl.col("gw_ta_t1") - pl.col("gw_prev_ref")).abs() > 1e-12).shape[0]
    check(mis2 == 0, f"gw_ta_t1 与上年 gw_ta 逐行相等（不一致 {mis2} 行）")
    nz = m.filter(pl.col("roa_t1").is_null() & pl.col("roa_prev").is_not_null()).shape[0]
    check(nz == 0, "不存在'上年有值但特征为空'的错位行")

    # 3 年滚动抽查（firm 000004 / 2020：取 2017-2019 均值）
    v = f1.filter((pl.col("firm_id") == "000004") & (pl.col("year") == 2020))["roa_t1_3yr"][0]
    man = base.filter((pl.col("firm_id") == "000004") & (pl.col("year").is_in([2017, 2018, 2019])))["roa"].mean()
    check(abs(v - man) < 1e-12, f"3 年滚动 = t-1..t-3 均值（{v:.6f} vs {man:.6f}）")

    print("== 5. 缩尾/标准化仅用训练年 ==")
    import pandas as pd
    pp = pd.read_csv(ROOT / "outputs" / "tables" / "preprocess_params_t1.csv")
    check(len(pp) == 40, f"preprocess_params_t1 覆盖 40 个特征（实际 {len(pp)}）")
    check(pp["winsor_lo"].notna().all(), "缩尾下界均已拟合（训练年）")
    check(t1_lr.select([c for c in t1_lr.columns if c not in ("firm_id", "year", "label", "split")]
                       ).null_count().to_series().sum() == 0, "LR 输入无缺失")

    print("== 6. 切分不重叠 ==")
    tr = set(t1_tree.filter(pl.col("split") == "train")["year"].unique().to_list())
    va = set(t1_tree.filter(pl.col("split") == "val")["year"].unique().to_list())
    te = set(t1_tree.filter(pl.col("split") == "test")["year"].unique().to_list())
    check(tr == set(range(2016, 2021)), f"train 年份 {sorted(tr)}")
    check(va == {2021}, f"val 年份 {sorted(va)}")
    check(te == {2022, 2023}, f"test 年份 {sorted(te)}")
    check(len(tr & va) + len(tr & te) + len(va & te) == 0, "三段无交集")

    print("== 7. 预测文件可用 ==")
    pred = pl.read_parquet(OUT_PRED / "test_predictions.parquet")
    check(pred.shape[0] == 4786, f"test_predictions 行数 4786（实际 {pred.shape[0]}）")
    check(pred["prob_main"].min() >= 0 and pred["prob_main"].max() <= 1, "概率在 [0,1]")
    check(pred.select(["firm_id", "year"]).is_duplicated().sum() == 0, "预测 (firm_id, year) 唯一")

    print("== 8. 年报公告日时点校验 ==")
    import pandas as _pd
    ad = _pd.read_csv(ROOT / "outputs" / "tables" / "announce_date_audit.csv")
    ad_map = dict(zip(ad["metric"].astype(str), ad["value"]))
    check(int(float(ad_map["lag1_late_vs_decision"])) == 0, "t-1 年报公告日均早于决策日（晚于决策日 0 条）")
    pad = pl.read_parquet(DATA_INTERIM / "panel_announce_dates.parquet")
    check(pad.shape[0] == smp.shape[0], f"panel_announce_dates 行数与样本一致（{pad.shape[0]}）")
    check(int(float(ad_map["label_year_disclosed_on_or_before_decision"])) == 0,
          "标签年度 t 年年报公告日均晚于决策日（0 条提前披露）")
    t1a = _pd.read_csv(ROOT / "outputs" / "tables" / "top1_dedup_audit.csv")
    t1_map = dict(zip(t1a["metric"].astype(str), t1a["value"]))
    check(int(float(t1_map["n_dup_groups_rate_null_mixed"])) == 0,
          "第一大股东重复组无空/非空混合（0 组）")

    print("\nRESULT:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
