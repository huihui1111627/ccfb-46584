"""主入口: 运行完整合成实验,产出 HTML 报告与机器可读 JSON。

用法(从任意目录):
  PYTHONPATH=<workspace> python3 scripts/run_experiment.py [--out output]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time

pathlib  # 保留以便需要时定位

from mcb.experiment import run_experiment
from mcb.report import render


def _to_jsonable(obj):
    if dataclasses.is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, float):
        return round(obj, 6)
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output", help="输出目录")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    exp = run_experiment(seed=args.seed)
    elapsed = time.time() - t0

    html = render(exp)
    (out_dir / "report.html").write_text(html, encoding="utf-8")

    payload = {
        "acceptance": exp.acceptance,
        "gap_summary": exp.gap_summary,
        "design_study": exp.design_study,
        "elapsed_sec": round(elapsed, 2),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8")

    a = exp.acceptance
    print(f"[done in {elapsed:.1f}s] 评测集 {a['n_datasets']} 个 / "
          f"题目 {a['n_questions']} / 仿真回答 {a['n_responses']}")
    print(f"  有效能力 MAE = {a['preference']['s_mae']:.4f} | "
          f"π RMSE = {a['preference']['pi_rmse']:.4f} | "
          f"缺失CV = {a['preference']['missing_cv_mean']:.4f}")
    print(f"  健壮解析可判分率 = {a['parsing']['robust_parseable_rate']:.4f} | "
          f"首字母基线 = {a['parsing']['naive_parseable_rate']:.4f}")
    for g in a["gaps"]:
        print(f"  {g['pair']}: 能力差恢复误差 {g['ability_error']:.4f} | "
              f"残差 {g['pooled']['residual']:.4f}")
    print(f"报告: {out_dir / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
