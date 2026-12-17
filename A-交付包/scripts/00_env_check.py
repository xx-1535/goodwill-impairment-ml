# -*- coding: utf-8 -*-
"""00 环境检查：确认依赖与原始表路径可用。

说明：检查 Python 依赖能否导入，以及 10 张原始表与数据读取路径是否就绪；
      同时核对切分年份与随机种子配置。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _config import FILES, DELIVERY, SEED, TRAIN_YEARS, VAL_YEARS, TEST_YEARS  # noqa: E402

def main():
    print("== 环境检查 ==")
    ok = True
    for m in ["polars", "sklearn", "xgboost", "lightgbm", "imblearn", "shap", "matplotlib", "pyarrow", "pandas", "openpyxl"]:
        try:
            mod = __import__(m)
            print(f"  [OK] {m} {getattr(mod, '__version__', '')}")
        except Exception as e:
            ok = False
            print(f"  [MISS] {m}: {e}")
    print("== 原始表路径 ==")
    for k, p in FILES.items():
        exists = p.exists()
        ok &= exists
        print(f"  {'[OK]' if exists else '[MISS]'} {k}: {p}")
    print(f"== 配置 == SEED={SEED} train={TRAIN_YEARS} val={VAL_YEARS} test={TEST_YEARS}")
    print(f"DELIVERY={DELIVERY}")
    print("ENV_CHECK", "PASS" if ok else "FAIL")

if __name__ == "__main__":
    main()
