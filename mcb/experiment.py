"""实验编排与验收指标。

流程:
  1. 造几十个评测集(几千道题),正确答案位置分布有均匀有偏;
  2. 若干仿真模型,能力/位置偏好/回答风格各不相同;
  3. 每题跑 B 种选项排列,收集 (正确位置 c, 解析选择 j) 计数矩阵 M;
  4. MLE 估偏好 pi 与去偏答对率 s,与仿真真值核对;
  5. 健壮解析器 vs 首字母基线,统计解析准确率与各类失败;
  6. 分差三部分拆分,与设定值核对;
  7. 排列设计研究: 有限预算下拉丁方/随机/贪心平衡的偏好估计误差。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .decompose import ModelScoreParts, build_score_parts, decompose_gap
from .estimation import Estimate, estimate
from .parser import naive_parse, robust_parse, score_result
from .permutations import (all_perms, balanced_greedy, cyclic_latin,
                           design_balance_score, random_perms)
from .questions import Dataset, apply_permutation, make_dataset
from .simulator import LETTERS, ModelConfig, SimModel, STYLES

# ---------------------------------------------------------------- 配置

DATASET_SPECS = [
    # (名称前缀, 题数, 选项数, 分布, 数量)
    ("uniform",     120, 4, "uniform",      8),
    ("first_heavy", 120, 4, "first_heavy",  7),
    ("last_heavy",  120, 4, "last_heavy",   7),
    ("middle_heavy",120, 4, "middle_heavy", 4),
    ("two_pos",     120, 4, "two_pos",      4),
]

MODEL_CONFIGS = [
    ModelConfig("M1-无偏好强模型", 0.82, [1, 1, 1, 1, 1],
                {"clean": .50, "wrapped": .25, "content": .10, "ordinal_cn": .05,
                 "flip": .05, "multi": .03, "garbage": .02}, seed=101),
    ModelConfig("M2-偏好首位", 0.62, [5, 2, 1.2, 0.7, 0.4],
                {"clean": .30, "wrapped": .25, "content": .13, "ordinal_cn": .07,
                 "flip": .10, "multi": .09, "garbage": .06}, seed=202),
    ModelConfig("M3-偏好末位", 0.60, [0.4, 0.7, 1.2, 2.2, 5],
                {"clean": .28, "wrapped": .24, "content": .14, "ordinal_cn": .08,
                 "flip": .11, "multi": .09, "garbage": .06}, seed=303),
    ModelConfig("M4-中等偏中间", 0.50, [0.6, 2.5, 3.2, 2.5, 0.6],
                {"clean": .25, "wrapped": .20, "content": .15, "ordinal_cn": .10,
                 "flip": .12, "multi": .10, "garbage": .08}, seed=404),
    ModelConfig("M5-弱能力乱回答", 0.35, [3, 1, 0.8, 1, 2.5],
                {"clean": .15, "wrapped": .15, "content": .12, "ordinal_cn": .10,
                 "flip": .15, "multi": .16, "garbage": .17}, seed=505),
]

BUDGET = 4  # 每题评测的排列数(K=4 时拉丁方恰好完全平衡)
N_FAILURE_SAMPLES = 60
DESIGN_REPS = 30


# ---------------------------------------------------------------- 数据结构

@dataclass
class RunRecord:
    qid: str
    perm_idx: int
    correct_pos: int
    intended_pos: Optional[int]
    kind: str                 # single/multi/unparseable(仿真真值)
    style: str
    text: str
    robust_kind: str
    robust_chosen: Optional[int]
    robust_correct: Optional[bool]
    naive_kind: str
    naive_chosen: Optional[int]
    naive_correct: Optional[bool]


@dataclass
class ModelDatasetResult:
    model: str
    dataset: str
    k: int
    q: List[float]
    M: List[List[int]]
    estimate: Estimate
    true_s: float
    true_pi: List[float]
    true_T: List[List[float]]
    parts: ModelScoreParts
    counts: Dict[str, int] = field(default_factory=dict)
    style_breakdown: Dict[str, dict] = field(default_factory=dict)
    failure_samples: List[dict] = field(default_factory=list)


@dataclass
class ExperimentResult:
    datasets: List[Dataset]
    models: List[SimModel]
    results: Dict[str, Dict[str, ModelDatasetResult]]   # model -> dataset -> r
    gap_pairs: List[tuple]
    gap_summary: List[dict] = field(default_factory=list)
    design_study: List[dict] = field(default_factory=list)
    acceptance: dict = field(default_factory=dict)
    budget: int = BUDGET


# ---------------------------------------------------------------- 主流程

def build_datasets() -> List[Dataset]:
    datasets: List[Dataset] = []
    seed = 1000
    total = 0
    for prefix, nq, k, dist, count in DATASET_SPECS:
        for i in range(count):
            ds = make_dataset(f"{prefix}-{i}", nq, k, dist, seed)
            seed += 1
            datasets.append(ds)
            total += nq
    return datasets


def _run_one(model: SimModel, dataset: Dataset, perms, sample_bucket: List[dict],
             rng_samples: random.Random) -> tuple[np.ndarray, dict, dict, List[dict]]:
    k = dataset.n_options
    M = np.zeros((k, k), dtype=int)
    attempts = np.zeros(k, dtype=int)   # 每个正确位置的全部回答数(含解析失败)
    counts = dict(n=0, robust_correct=0, robust_wrong=0, robust_fail=0,
                  naive_correct=0, naive_wrong=0, naive_fail=0,
                  id_n=0, id_naive_correct=0, id_robust_correct=0,
                  id_robust_fail=0)
    style_breakdown = {s: dict(n=0, robust_ok=0, robust_fail=0, naive_ok=0,
                               naive_fail=0) for s in STYLES}
    failures: List[dict] = []

    for q in dataset.questions:
        for pi_idx, perm in enumerate(perms):
            qp = apply_permutation(q, perm)
            resp = model.respond(qp)
            rr = score_result(robust_parse(resp.text, qp.options), qp.correct_idx)
            nr = score_result(naive_parse(resp.text, qp.options), qp.correct_idx)
            counts["n"] += 1
            attempts[qp.correct_idx] += 1

            if rr.kind == "single":
                if rr.is_correct:
                    counts["robust_correct"] += 1
                else:
                    counts["robust_wrong"] += 1
                M[qp.correct_idx, rr.chosen] += 1
            else:
                counts["robust_fail"] += 1

            if nr.kind == "single":
                if nr.is_correct:
                    counts["naive_correct"] += 1
                else:
                    counts["naive_wrong"] += 1
            else:
                counts["naive_fail"] += 1

            if pi_idx == 0:  # 恒等排列 = “不打乱”口径
                counts["id_n"] += 1
                if nr.kind == "single" and nr.is_correct:
                    counts["id_naive_correct"] += 1
                if rr.kind == "single" and rr.is_correct:
                    counts["id_robust_correct"] += 1
                if rr.kind != "single":
                    counts["id_robust_fail"] += 1

            sb = style_breakdown[resp.style]
            sb["n"] += 1
            if rr.kind == "single":
                sb["robust_ok"] += 1
            else:
                sb["robust_fail"] += 1
            if nr.kind == "single":
                sb["naive_ok"] += 1
            else:
                sb["naive_fail"] += 1

            if (rr.kind != "single" or nr.kind != "single"
                    or (rr.kind == "single" and rr.chosen != resp.intended_pos)):
                if len(failures) < 400 and rng_samples.random() < 0.25:
                    failures.append({
                        "qid": q.qid, "style": resp.style, "text": resp.text,
                        "intended": (None if resp.intended_pos is None
                                     else LETTERS[resp.intended_pos]),
                        "correct": LETTERS[qp.correct_idx],
                        "robust": _fmt_parse(rr), "naive": _fmt_parse(nr),
                        "options": qp.options,
                    })
    return M, attempts, counts, style_breakdown, failures


def _fmt_parse(res) -> str:
    if res.kind == "single":
        return f"{LETTERS[res.chosen]}({'对' if res.is_correct else '错'})"
    if res.kind == "multi":
        return "多选:" + "/".join(LETTERS[p] for p in res.positions)
    return "无法解析"


def run_experiment(seed: int = 7) -> ExperimentResult:
    rng = random.Random(seed)
    datasets = build_datasets()
    models = [SimModel(cfg) for cfg in MODEL_CONFIGS]
    perms = cyclic_latin(datasets[0].n_options, BUDGET)
    sample_rng = random.Random(seed + 99)

    results: Dict[str, Dict[str, ModelDatasetResult]] = {}
    for model in models:
        results[model.config.name] = {}
        for ds in datasets:
            M, attempts, counts, sb, failures = _run_one(
                model, ds, perms, [], sample_rng)
            est = estimate(M, attempts)
            q = ds.answer_position_freq()
            parts = build_score_parts(model.config.name, est, q, counts)
            r = ModelDatasetResult(
                model=model.config.name, dataset=ds.name, k=ds.n_options, q=q,
                M=M.tolist(), estimate=est,
                true_s=model.true_effective_accuracy(ds.n_options),
                true_pi=model.true_effective_pi(ds.n_options),
                true_T=model.true_transition_matrix(ds.n_options),
                parts=parts, counts=counts, style_breakdown=sb,
                failure_samples=failures[:N_FAILURE_SAMPLES])
            results[model.config.name][ds.name] = r

    gap_pairs = [(models[1].config.name, models[2].config.name),
                 (models[0].config.name, models[3].config.name)]
    exp = ExperimentResult(datasets=datasets, models=models, results=results,
                           gap_pairs=gap_pairs, budget=BUDGET)
    exp.gap_summary = _gap_summary(exp)
    exp.design_study = _design_study(datasets, models, rng)
    exp.acceptance = _acceptance(exp)
    return exp


# ---------------------------------------------------------------- 分差汇总

def _gap_summary(exp: ExperimentResult) -> List[dict]:
    rows = []
    for name_a, name_b in exp.gap_pairs:
        per_dist: Dict[str, List[GapAcc]] = {}
        for ds in exp.datasets:
            ra = exp.results[name_a][ds.name]
            rb = exp.results[name_b][ds.name]
            dec = decompose_gap(ra.parts, rb.parts,
                                ra.parts.actual_accuracy, rb.parts.actual_accuracy)
            per_dist.setdefault(ds.distribution, []).append(GapAcc(dec, ra, rb, ds))
        # 汇总: 先按数据集平均各部分(题数相同,等权即可)
        keys = ["naive_gap", "ability_gap", "layout_gap", "parse_fail_gap",
                "parse_misparse_gap", "residual", "robust_gap"]
        pooled = {key_: np.mean([g.dec.as_row()[key_] for gs in per_dist.values()
                                 for g in gs]) for key_ in keys}
        # 真值核对: 分差拆分的能力口径对应“解析口径有效答对率”
        ta = next(m for m in exp.models if m.config.name == name_a)
        tb = next(m for m in exp.models if m.config.name == name_b)
        k0 = exp.datasets[0].n_options
        true_ability = (ta.true_effective_accuracy(k0)
                        - tb.true_effective_accuracy(k0))
        true_know_gap = (ta.true_debiased_accuracy
                         - tb.true_debiased_accuracy)
        by_dist = {}
        for dist, gs in per_dist.items():
            row = gs[0].dec.as_row()
            by_dist[dist] = {k: float(np.mean([g.dec.as_row()[k] for g in gs]))
                             for k in keys}
        rows.append({
            "pair": f"{name_a} - {name_b}",
            "pooled": pooled,
            "by_distribution": by_dist,
            "true_ability_gap": true_ability,
            "true_know_gap": true_know_gap,
            "ability_recovery_error": abs(pooled["ability_gap"] - true_ability),
        })
    return rows


class GapAcc:
    def __init__(self, dec, ra, rb, ds):
        self.dec, self.ra, self.rb, self.ds = dec, ra, rb, ds


# ---------------------------------------------------------------- 验收

def _acceptance(exp: ExperimentResult) -> dict:
    # 1) 偏好与能力恢复
    s_err, pi_l1_err, pi_rmse, s_np_err, miss_cv = [], [], [], [], []
    know_err, uniform_err = [], []
    for name, by_ds in exp.results.items():
        model = next(m for m in exp.models if m.config.name == name)
        for r in by_ds.values():
            # 有效能力(联合口径,含解析失败): 估计 vs 仿真有效真值
            uniform_err.append(abs(r.estimate.joint_uniform_accuracy() - r.true_s))
            # 条件口径结构参数 s 与设定掌握率
            know_err.append(abs(r.estimate.s_mle -
                                model.true_debiased_accuracy))
            s_np_err.append(abs(r.estimate.s_np -
                                model.true_debiased_accuracy))
            diffs = [p - t for p, t in zip(r.estimate.pi_mle, r.true_pi)]
            pi_l1_err.append(sum(abs(d) for d in diffs))
            pi_rmse.append(math.sqrt(sum(d * d for d in diffs) / r.k))
            miss_cv.append(r.estimate.missing_position_cv)
    pref = dict(
        s_mae=float(np.mean(uniform_err)),
        s_p95=float(np.percentile(uniform_err, 95)),
        s_know_mae=float(np.mean(know_err)),
        s_np_mae=float(np.mean(s_np_err)),
        missing_cv_mean=float(np.mean(miss_cv)),
        pi_l1_mae=float(np.mean(pi_l1_err)),
        pi_rmse=float(np.mean(pi_rmse)),
        pi_rmse_p95=float(np.percentile(pi_rmse, 95)),
    )

    # 2) 解析准确率
    tot = rob_ok = rob_fail = naive_ok = naive_fail = 0
    parse_by_kind: Dict[str, dict] = {}
    for by_ds in exp.results.values():
        for r in by_ds.values():
            c = r.counts
            tot += c["n"]
            rob_ok += c["robust_correct"] + c["robust_wrong"]
            rob_fail += c["robust_fail"]
            naive_ok += c["naive_correct"] + c["naive_wrong"]
            naive_fail += c["naive_fail"]
            for style, sb in r.style_breakdown.items():
                d = parse_by_kind.setdefault(
                    style, dict(n=0, robust_fail=0, naive_fail=0))
                d["n"] += sb["n"]
                d["robust_fail"] += sb["robust_fail"]
                d["naive_fail"] += sb["naive_fail"]
    parsing = dict(
        robust_parseable_rate=rob_ok / tot,
        robust_fail_rate=rob_fail / tot,
        naive_parseable_rate=naive_ok / tot,
        naive_fail_rate=naive_fail / tot,
        by_style={s: dict(n=d["n"],
                          robust_fail_rate=d["robust_fail"] / d["n"],
                          naive_fail_rate=d["naive_fail"] / d["n"])
                  for s, d in sorted(parse_by_kind.items())},
    )

    # 3) 分差拆分恢复
    gap_rows = []
    for row in exp.gap_summary:
        gap_rows.append(dict(pair=row["pair"],
                             ability_error=row["ability_recovery_error"],
                             residual_abs=abs(row["pooled"]["residual"]),
                             pooled=row["pooled"]))

    # 4) 与“不打乱 + 首字母”做法对比
    # 不打乱 = 只取恒等排列(perm 0);首字母解析
    baseline_rows = []
    k0 = exp.datasets[0].n_options
    for name, by_ds in exp.results.items():
        naive_all = np.mean([r.parts.naive_accuracy for r in by_ds.values()])
        robust_all = np.mean([r.parts.actual_accuracy for r in by_ds.values()])
        deb_all = np.mean([r.parts.debiased for r in by_ds.values()])
        model = next(m for m in exp.models if m.config.name == name)
        true_eff = model.true_effective_accuracy(k0)
        baseline_rows.append(dict(
            model=name, naive_mean=naive_all, robust_mean=robust_all,
            debiased_mean=deb_all, know_rate=model.true_debiased_accuracy,
            true_s=true_eff,
            naive_abs_error=abs(naive_all - true_eff),
            debiased_abs_error=abs(deb_all - true_eff)))

    # 不打乱(仅恒等排列)下的首字母分数与健壮分数: 精确计数
    identity_by_model: Dict[str, List[tuple]] = {}
    for name, by_ds in exp.results.items():
        for r in by_ds.values():
            c = r.counts
            identity_by_model.setdefault(name, []).append((
                c["id_naive_correct"] / c["id_n"],
                c["id_robust_correct"] / c["id_n"],
                c["id_robust_fail"] / c["id_n"]))
    for b in baseline_rows:
        vals = identity_by_model[b["model"]]
        b["naive_identity_mean"] = float(np.mean([v[0] for v in vals]))
        b["robust_identity_mean"] = float(np.mean([v[1] for v in vals]))
        b["identity_fail_mean"] = float(np.mean([v[2] for v in vals]))
        model = next(m for m in exp.models if m.config.name == b["model"])
        b["naive_identity_abs_error"] = abs(
            b["naive_identity_mean"] - b["true_s"])

    return dict(preference=pref, parsing=parsing, gaps=gap_rows,
                baseline_comparison=baseline_rows,
                n_datasets=len(exp.datasets),
                n_questions=sum(len(d.questions) for d in exp.datasets),
                n_responses=tot)


# ---------------------------------------------------------------- 排列设计研究

def _design_study(datasets: List[Dataset], models: List[SimModel],
                  rng: random.Random) -> List[dict]:
    """同一批仿真回答下,比较不同预算/设计的偏好估计误差。"""
    k = datasets[0].n_options
    # 缓存全部 K! 个排列的回答,供任意设计复用(K=4 时仅 24 个)
    full_perms = all_perms(k)
    # 设计研究计算量大,每种分布取 1 个代表数据集即可(5 个)
    seen_dist, study_ds = set(), []
    for ds in datasets:
        if ds.distribution not in seen_dist:
            seen_dist.add(ds.distribution)
            study_ds.append(ds)
    # 预算 1..K,三种设计;每预算重复 reps 次(随机设计的随机性)
    study = []
    # 为每(模型,数据集)生成“全排列回答缓存”: qid -> perm -> 解析后的 (c, j or fail)
    for model in models:
        true_pi = np.array(model.true_effective_pi(k))
        for ds in study_ds:
            cache: Dict[str, Dict[int, Optional[tuple]]] = {}
            for q in ds.questions:
                cache[q.qid] = {}
                for pi_idx, perm in enumerate(full_perms):
                    qp = apply_permutation(q, perm)
                    resp = model.respond(qp)
                    rr = robust_parse(resp.text, qp.options)
                    if rr.kind == "single":
                        cache[q.qid][pi_idx] = (qp.correct_idx, rr.chosen)
                    else:
                        # 失败也保留正确位置,用于按位置统计 attempts
                        cache[q.qid][pi_idx] = (qp.correct_idx, None)
            for budget in range(1, k + 1):
                designs = {
                    "latin": cyclic_latin(k, budget),
                    "balanced_greedy": balanced_greedy(k, budget),
                }
                for dname, dperms in designs.items():
                    idxs = [full_perms.index(p) for p in dperms]
                    M, att = _aggregate(cache, idxs, k)
                    est = estimate(M, att)
                    study.append(_study_row(model.config.name, ds.name,
                                            dname, budget, est, true_pi,
                                            model.true_effective_accuracy(k),
                                            dperms, k))
                # 随机设计: 多次重复
                rand_errs, rand_serr = [], []
                for rep in range(DESIGN_REPS):
                    rng2 = random.Random(rng.random())
                    dperms = random_perms(k, budget, rng2)
                    idxs = [full_perms.index(p) for p in dperms]
                    M, att = _aggregate(cache, idxs, k)
                    est = estimate(M, att)
                    e = np.array(est.pi_mle) - true_pi
                    rand_errs.append(math.sqrt((e ** 2).mean()))
                    rand_serr.append(abs(est.joint_uniform_accuracy() -
                                         model.true_effective_accuracy(k)))
                study.append({
                    "model": model.config.name, "dataset": ds.name,
                    "design": "random", "budget": budget,
                    "pi_rmse_mean": float(np.mean(rand_errs)),
                    "pi_rmse_p95": float(np.percentile(rand_errs, 95)),
                    "s_error_mean": float(np.mean(rand_serr)),
                    "balance": design_balance_score(
                        random_perms(k, budget, random.Random(0)), k),
                })
    # 聚合到 设计×预算 层面
    agg: Dict[tuple, List[dict]] = {}
    for row in study:
        if "pi_rmse" in row:
            row["pi_rmse_mean"] = row.pop("pi_rmse")
        agg.setdefault((row["design"], row["budget"]), []).append(row)
    out = []
    for (dname, budget), rows in sorted(agg.items(), key=lambda x: (x[0][1], x[0][0])):
        out.append(dict(
            design=dname, budget=budget,
            pi_rmse=float(np.mean([r["pi_rmse_mean"] for r in rows])),
            pi_rmse_p95=float(np.mean([r["pi_rmse_p95"] for r in rows])),
            s_error=float(np.nanmean([r.get("s_error_mean", np.nan)
                                      for r in rows])),
            balance=rows[0]["balance"],
        ))
    return out


def _study_row(model_name, ds_name, dname, budget, est: Estimate,
               true_pi: np.ndarray, true_s: float, perms, k) -> dict:
    e = np.array(est.pi_mle) - true_pi
    return {
        "model": model_name, "dataset": ds_name, "design": dname,
        "budget": budget,
        "pi_rmse": math.sqrt((e ** 2).mean()),
        "pi_rmse_p95": math.sqrt((e ** 2).mean()),
        "s_error_mean": abs(est.joint_uniform_accuracy() - true_s),
        "balance": design_balance_score(perms, k),
    }


def _aggregate(cache: Dict[str, Dict[int, Optional[tuple]]],
               perm_idxs: Sequence[int], k: int):
    """返回 (M, attempts): M 只计可解析单选;attempts 计全部回答(含失败)。

    缓存值为 (正确位置 c, 选择 j 或 None);j 为 None 表示解析失败。
    """
    M = np.zeros((k, k), dtype=int)
    attempts = np.zeros(k, dtype=int)
    for qid, per_resp in cache.items():
        for idx in perm_idxs:
            c, j = per_resp[idx]
            attempts[c] += 1
            if j is not None:
                M[c, j] += 1
    return M, attempts
