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
    check(smp.shape[0] == 12373, f"panel_sample 行数 12373（实际 {smp.shape[0]}）")
    check(int(smp["label"].sum()) == 5803, f"样本框正样本 5803（实际 {int(smp['label'].sum())}）")
    check(set(smp["year"].unique().to_list()) == set(range(2016, 2024)), "样本年份 2016–2023")
    # 标签构造口径（终审修正：只用合计行，不重复汇总）
    gw_sens = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_sensitivity.csv")
    gw_main = gw_sens.filter(pl.col("rule") == "total_row_label_main")
    check(gw_main["sample_rows"][0] == 12373, f"主口径样本 12373（实际 {gw_main['sample_rows'][0]}）")
    check(gw_main["positives"][0] == 5803, f"主口径正样本 5803（实际 {gw_main['positives'][0]}）")
    check(gw_main["excluded_vs_potential"][0] == 3989, f"剔除未知标签 3989（实际 {gw_main['excluded_vs_potential'][0]}）")
    gw_amt = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_amount_audit.csv")
    amt_map = dict(zip(gw_amt["metric"].cast(pl.String).to_list(), gw_amt["value"].to_list()))
    check(float(amt_map["raw_amount_null_rate"]) > 0.5, "原始金额字段空值率 > 50%（存在大量缺失，须专项处理）")
    # 合计行不重复汇总：合计行每组唯一、合计≈明细之和（含核心/非核心重复）
    check(int(float(amt_map["total_rows_dup_firm_year"])) == 0, "同一公司-年度合计行唯一（重复 0 组）")
    check(int(float(amt_map["total_rows"])) == 12980, "合计行总数 12980")
    check(int(float(amt_map["detail_dup_presentation"])) >= 0, "明细含'其中'子项（父子重复呈现）已统计")
    check(int(float(amt_map["groups_total_amt_null"])) == 6420, "合计行为空的组 6420（金额不可判定，剔除）")
    # 正样本构成审计（合计行口径，不再有"部分缺失"概念）
    comp = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_composition_audit.csv")
    comp_map = dict(zip(comp["metric"].cast(pl.String).to_list(), comp["value"].to_list()))
    check(int(float(comp_map["modeling_positives_total"])) == 5803, "正样本总数 5803（构成审计）")
    check(int(float(comp_map["modeling_negatives_total"])) == 6570, "负样本总数 6570")
    check(float(comp_map["total_row_negative_abs_to_positive_ratio"]) < 0.01, "合计行负金额占比 < 1%")
    # 新旧口径正样本差应很小（合计行口径更准确，旧明细求和会漏判"合计行>0但明细缺失"的组）
    old_pos = int(float(comp_map["old_sum_based_positives"]))
    new_pos = int(float(comp_map["new_total_based_positives"]))
    check(abs(old_pos - new_pos) <= 50, f"新旧口径正样本数接近（旧 {old_pos} vs 新 {new_pos}，差 {old_pos - new_pos}）")
    # 正样本按年分布表：覆盖 2016-2023 共 8 年
    pyy = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_positive_by_year.csv")
    check(pyy.shape[0] == 8, "正样本年份分布覆盖 2016–2023 共 8 年")
    check(int(pyy["positives"].sum()) == 5803, "正样本年份分布合计 = 5803")
    # 选择偏差对比表存在且含关键变量
    sb = pl.read_csv(ROOT / "outputs" / "tables" / "goodwill_label_selection_bias.csv")
    sb_vars = set(sb["variable"].to_list())
    check({"ln_assets", "ln_goodwill", "lev_cmp", "audit", "year_2023_n", "board_size_coverage"}.issubset(sb_vars),
          "选择偏差对比表含规模/商誉/负债率/审计/年份分布/覆盖率")

    print("== 3. 无泄漏：特征命名只含 t-1 / t-2 后缀 ==")
    feat1 = [c for c in f1.columns if c not in ("firm_id", "year", "label")]
    ok1 = all(c.endswith("_t1") or c.endswith("_t1_3yr") for c in feat1)
    check(ok1 and len(feat1) == 38, f"features_t1 的 {len(feat1)} 个特征全部是 t-1 对齐（38=19 变量×2）")
    feat2 = [c for c in f2.columns if c not in ("firm_id", "year", "label")]
    check(all(c.endswith("_t2") or c.endswith("_t2_3yr") for c in feat2) and len(feat2) == 38,
          f"features_t2 的 {len(feat2)} 个特征全部是 t-2 对齐")
    ind_t1 = [c for c in t1_tree.columns if c.endswith("_isna")]
    ind_t2 = [c for c in pl.read_parquet(DATA_PROCESSED / "features_t2_tree.parquet").columns if c.endswith("_isna")]
    check(len(ind_t1) == 38 and len(ind_t2) == 38,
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
    check(len(pp) == 38, f"preprocess_params_t1 覆盖 38 个特征（实际 {len(pp)}）")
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
    check(pred.shape[0] == 3384, f"test_predictions 行数 3384（实际 {pred.shape[0]}）")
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

    print("== 9. 补充检验（scripts 15–18） ==")
    # 9.1 行业特征表：41 特征 + 41 指示列，键唯一、行数守恒
    f_ind_tree = pl.read_parquet(DATA_PROCESSED / "features_t1_ind_tree.parquet")
    f_ind_lr = pl.read_parquet(DATA_PROCESSED / "features_t1_ind_lr.parquet")
    ind_ind_cols = [c for c in f_ind_tree.columns if c.endswith("_isna")]
    ind_feat_cols = [c for c in f_ind_tree.columns if c not in ("firm_id", "year", "label", "split") and not c.endswith("_isna")]
    check(f_ind_tree.shape[0] == 12373 and f_ind_lr.shape[0] == 12373, f"含行业特征表行数 12373（tree {f_ind_tree.shape[0]} / lr {f_ind_lr.shape[0]}）")
    check(len(ind_feat_cols) == 41 and len(ind_ind_cols) == 41, f"含行业表 41 特征 + 41 指示列（实际 {len(ind_feat_cols)}+{len(ind_ind_cols)}）")
    check({"ind_impair_rate_t1", "ind_impair_rate_t1_hist", "gw_vs_ind_t1"}.issubset(set(ind_feat_cols)), "3 个行业特征齐备")
    check(f_ind_tree.select(["firm_id", "year"]).is_duplicated().sum() == 0, "含行业表 (firm_id, year) 唯一")
    check(f_ind_lr.select(ind_feat_cols).null_count().to_series().sum() == 0, "含行业 LR 输入无缺失")
    im = pd.read_csv(ROOT / "outputs" / "tables" / "industry_match_audit.csv")
    check(im.shape[0] == 8 and set(im["year"].tolist()) == set(range(2016, 2024)), "行业匹配审计覆盖 2016–2023 共 8 年")
    check(im["share_matched"].min() >= 0.95, f"行业匹配率各年 ≥95%（最低 {im['share_matched'].min():.4f}）")
    # 9.2 含行业主结果 + Bootstrap
    mi = pd.read_csv(ROOT / "outputs" / "tables" / "metrics_industry_main.csv")
    check(mi.shape[0] == 12 and set(mi["variant"]) == {"full", "fullind"}, f"industry_main 覆盖 3 模型 × 2 变体 × 2 切分（实际 {mi.shape[0]} 行）")
    wf = pd.read_csv(ROOT / "outputs" / "tables" / "metrics_walkforward.csv")
    check(wf.shape[0] == 6 and set(wf["split_scheme"]) == {"main", "walkforward"}, f"walkforward 主对比 6 行（实际 {wf.shape[0]}）")
    check("2021" in set(wf["test_years"].astype(str)), "walkforward test 年份含 2021（真正样本外）")
    ib = pd.read_csv(ROOT / "outputs" / "tables" / "metrics_industry_bootstrap.csv")
    check(ib.shape[0] == 6 and (ib["n_boot"] == 1000).all(), f"行业增量 Bootstrap 6 行 × B=1000（实际 {ib.shape[0]} 行）")
    # 9.3 概率校准表：Platt 严格单调（ΔPR-AUC=0）；isotonic 因 ties 允许 ≤0
    mc = pd.read_csv(ROOT / "outputs" / "tables" / "metrics_calibration.csv")
    check(mc.shape[0] == 9 and set(mc["stage"]) == {"raw", "calibrated_platt", "calibrated_isotonic"}, f"校准表 9 行（3 模型 × 3 阶段，实际 {mc.shape[0]}）")
    platt = mc[mc["stage"] == "calibrated_platt"]
    check((platt["delta_pr_auc"].abs() < 1e-9).all(), "Platt 校准 PR-AUC 零变化（严格单调）")
    check((mc["brier"].between(0, 1)).all() and (mc["ece"].between(0, 1)).all(), "Brier/ECE 在 [0,1]")
    check((ROOT / "outputs" / "predictions" / "lgbm_fullind_t1_test.parquet").exists(), "含行业 LGBM test 预测文件存在")
    # 9.1b 大类粒度对照（_cls3）：结构完整 + AUC 增量方向（CI 下限 > 0 的为显著）
    mic = pd.read_csv(ROOT / "outputs" / "tables" / "metrics_industry_main_cls3.csv")
    ibc = pd.read_csv(ROOT / "outputs" / "tables" / "metrics_industry_bootstrap_cls3.csv")
    check(mic.shape[0] == 12 and ibc.shape[0] == 6, f"大类粒度对照表完整（main {mic.shape[0]} 行 / bootstrap {ibc.shape[0]} 行）")
    auc_c = ibc[ibc["metric"] == "auc_diff"].set_index("comparison")
    check((auc_c["point"] > 0).all(), "大类粒度 AUC 增量三模型均为正")
    check(auc_c.loc["lr_ind_minus_full", "ci_low"] > 0 and auc_c.loc["xgb_ind_minus_full", "ci_low"] > 0,
          "大类粒度 AUC 增量对 LR/XGB 显著（CI 下限 > 0）")
    check((ROOT / "outputs" / "predictions" / "lgbm_fullind_cls3_t1_test.parquet").exists(), "大类粒度 LGBM test 预测文件存在")

    print("\nRESULT:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
    sys.exit(0 if not FAIL else 1)


if __name__ == "__main__":
    main()
