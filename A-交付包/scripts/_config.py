# -*- coding: utf-8 -*-
"""统一路径与常量配置（A-交付包脚本共用）。

说明：集中管理路径（原始表/中间表/产出目录）与常量（随机种子、年份切分、缩尾分位）；
脚本内不写死绝对路径。
所有脚本从 A-交付包/ 目录运行：python scripts/0X_xxx.py
"""
from pathlib import Path

# ---- 路径（不写死绝对路径，按脚本位置推导） ----
DELIVERY = Path(__file__).resolve().parents[1]      # 小组论文/A-交付包
PROJECT_ROOT = DELIVERY.parent                      # 小组论文
RAW = PROJECT_ROOT / "数据" / "raw data"            # 原始 10 张表（只读）
TEAMMATE = PROJECT_ROOT / "数据"                    # 队友交付（只读，不修改）

DATA_INTERIM = DELIVERY / "data" / "interim"
DATA_PROCESSED = DELIVERY / "data" / "processed"
OUT_TABLES = DELIVERY / "outputs" / "tables"
OUT_FIGURES = DELIVERY / "outputs" / "figures"
OUT_MODELS = DELIVERY / "outputs" / "models"
OUT_PRED = DELIVERY / "outputs" / "predictions"
LOGS = DELIVERY / "logs"
DOCS = DELIVERY / "docs"

for d in (DATA_INTERIM, DATA_PROCESSED, OUT_TABLES, OUT_FIGURES, OUT_MODELS, OUT_PRED, LOGS):
    d.mkdir(parents=True, exist_ok=True)

# ---- 常量 ----
SEED = 42
TRAIN_YEARS = list(range(2016, 2021))   # 2016-2020
VAL_YEARS = [2021]
TEST_YEARS = [2022, 2023]
WINSOR_LOW, WINSOR_HIGH = 0.01, 0.99

# 原始表相对路径
FILES = {
    "bs": RAW / "资产负债表" / "FS_Combas.csv",
    "ins": RAW / "利润表" / "FS_Comins.csv",
    "cf": RAW / "现金流量表" / "FS_Comscfi.csv",
    "goodwill": RAW / "商誉(1)" / "FN_FN015.xlsx",
    "audit": RAW / "审计意见类型" / "FIN_Audit.csv",
    "indep": RAW / "独立董事人数" / "CG_ManagerShareSalary.csv",
    "top1": RAW / "第一大股东持股" / "BDT_ExcessiveDebt.csv",
    "board": RAW / "董事会规模" / "OFDI_GOVERNINFO.csv",
    "vam": RAW / "业绩承诺_对赌" / "VAM_PERFORMACT.csv",
    "merger": RAW / "并购事件" / "VAM_MergerEvent.xlsx",
    "announce": RAW / "2013-2023年年、中、季报基本情况文件" / "IAR_Rept.xlsx",
}
