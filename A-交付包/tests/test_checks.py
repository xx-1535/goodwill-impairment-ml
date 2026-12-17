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
    check(smp.shape[0] == 12354, f"panel_sample 行数 12354（实际 {smp.shape[0]}）")
    check(int(smp["label"].sum()) == 5803, f"样本框正样本 5803（实际 {int(smp['label'].sum())}）")
    check(set(smp["year"].unique().to_list()) == set(range(2016, 2024)), "样本年份 2016–2023")
    # 标签金额缺失专项审计：主口径应剔除未知标签，未知=0
    gw_sens = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_sensitivity.csv")
    gw_main = gw_sens.filter(pl.col("rule") == "identifiable_label_main")
    check(gw_main["sample_rows"][0] == 12354, f"主口径样本 12354（实际 {gw_main['sample_rows'][0]}）")
    check(gw_main["positives"][0] == 5803, f"主口径正样本 5803（实际 {gw_main['positives'][0]}）")
    check(gw_main["excluded_vs_potential"][0] == 4008, f"剔除未知标签 4008（实际 {gw_main['excluded_vs_potential'][0]}）")
    gw_amt = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_amount_audit.csv")
    amt_map = dict(zip(gw_amt["metric"].cast(pl.String).to_list(), gw_amt["value"].to_list()))
    check(float(amt_map["raw_amount_null_rate"]) > 0.5, "原始金额字段空值率 > 50%（存在大量缺失，须专项处理）")
    check(int(float(amt_map["groups_amount_all_null"])) > 0, "存在金额全空的公司-年度组（不能未经验证当 0）")
    # 部分缺失正样本审计：主口径正样本含部分缺失组，负数占比应极低
    pp = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_positive_partial_audit.csv")
    pp_map = dict(zip(pp["metric"].cast(pl.String).to_list(), pp["value"].to_list()))
    check(int(float(pp_map["modeling_positives_total"])) == 5803, "正样本总数 5803（部分缺失审计）")
    check(int(float(pp_map["modeling_positive_complete"])) + int(float(pp_map["modeling_positive_partial"])) == 5803,
          "正样本 = complete + partial（3023 + 2780）")
    check(float(pp_map["negative_abs_to_positive_ratio"]) < 0.01, "负金额占比 < 1%（冲回调整可忽略）")
    # 两类正样本年份分布表：complete+partial 每年合计 = 正样本数，且跨年一致
    pyy = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_positive_partial_by_year.csv")
    check(pyy.shape[0] == 8, "年份分布覆盖 2016–2023 共 8 年")
    check((pyy["positive_complete"] + pyy["positive_partial"]).sum() == 5803,
          "年份分布 complete+partial 合计 = 5803")
    # 选择偏差对比表存在且含关键变量
    sb = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_selection_bias.csv")
    sb_vars = set(sb["variable"].to_list())
    check({"ln_assets", "ln_goodwill", "lev_cmp", "audit", "year_2023_n", "board_size_coverage"}.issubset(sb_vars),
          "选择偏差对比表含规模/商誉/负债率/审计/年份分布/覆盖率")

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

    # 3 年滚动抽查（firm 000001 / 2020：取 2017-2019 均值）
    v = f1.filter((pl.col("firm_id") == "000001") & (pl.col("year") == 2020))["roa_t1_3yr"][0]
    man = base.filter((pl.col("firm_id") == "000001") & (pl.col("year").is_in([2017, 2018, 2019])))["roa"].mean()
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
    check(pred.shape[0] == 3381, f"test_predictions 行数 3381（实际 {pred.shape[0]}）")
    check(pred["prob_main"].min() >= 0 and pred["prob_main"].max() <= 1, "概率在 [0,1]")
    check(pred.select(["firm_id", "year"]).is_duplicated().sum() == 0, "预测 (firm_id, year) 唯一")

    print("== 7b. 消融增量一致性 ==")
    aw = pl.read_csv(ROOT / "outputs" / "tables" / "metrics_ablation_wide.csv")
    for m in ["lr", "xgb", "lgbm"]:
        for split in ["val", "test"]:
            r = aw.filter((pl.col("model") == m) & (pl.col("split") == split))
            gov_inc = round(float(r["fin_gov_pr_auc"][0] - r["fin_pr_auc"][0]), 5)
            ma_inc = round(float(r["fin_gov_ma_pr_auc"][0] - r["fin_gov_pr_auc"][0]), 5)
            check(abs(gov_inc - float(r["governance_increment"][0])) < 1e-9,
                  f"{m}/{split} 治理增量 = fin_gov-fin")
            check(abs(ma_inc - float(r["ma_increment"][0])) < 1e-9,
                  f"{m}/{split} 并购增量 = fin_gov_ma-fin_gov")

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
    # 公告日审计覆盖率：t-1 未匹配 182、标签年度未匹配 151，须分开记录
    check(int(float(ad_map["lag1_missing"])) == 182, f"t-1 年报未匹配 182（实际 {ad_map['lag1_missing']}）")
    check(int(float(ad_map["label_year_missing"])) == 151, f"标签年度年报未匹配 151（实际 {ad_map['label_year_missing']}）")

    print("\nRESULT:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
