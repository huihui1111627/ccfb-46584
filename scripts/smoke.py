"""快速冒烟测试: 小规模数据验证链路正确性(不写文件)。"""
import random

import numpy as np

from mcb.questions import make_dataset, apply_permutation
from mcb.simulator import SimModel, ModelConfig, STYLES, LETTERS
from mcb.parser import robust_parse, naive_parse, score_result
from mcb.permutations import cyclic_latin
from mcb.estimation import estimate

cfg = ModelConfig("t", 0.6, [5, 2, 1, 0.5],
                  {"clean": .3, "wrapped": .2, "content": .15, "ordinal_cn": .1,
                   "flip": .1, "multi": .1, "garbage": .05}, seed=1)
m = SimModel(cfg)
ds = make_dataset("smoke", 400, 4, "first_heavy", 42)
perms = cyclic_latin(4, 4)
M = np.zeros((4, 4), int)
attempts = np.zeros(4, int)
n = rob_fail = naive_fail = rob_mis = 0
for q in ds.questions:
    for p in perms:
        qp = apply_permutation(q, p)
        r = m.respond(qp)
        rr = score_result(robust_parse(r.text, qp.options), qp.correct_idx)
        nr = score_result(naive_parse(r.text, qp.options), qp.correct_idx)
        n += 1
        attempts[qp.correct_idx] += 1
        if rr.kind != "single":
            rob_fail += 1
        else:
            M[qp.correct_idx, rr.chosen] += 1
            if r.kind == "single" and rr.chosen != r.intended_pos:
                rob_mis += 1
        if nr.kind != "single":
            naive_fail += 1

est = estimate(M, attempts)
print("true s =", cfg.know_rate, "| MLE s =", round(est.s_mle, 4),
      "| NP s =", round(est.s_np, 4), "| parseable r =",
      round(est.parseable_rate, 3), "| missing CV =",
      round(est.missing_position_cv, 4))
print("true pi =", [round(x, 3) for x in cfg.normalized_bias(4)])
print("MLE  pi =", [round(x, 3) for x in est.pi_mle])
print("pref L1 =", round(est.preference_l1(), 4), "max ratio =",
      round(est.preference_max_ratio(), 2))
print("robust fail rate =", round(rob_fail / n, 4),
      "(true multi+garbage =",
      round((cfg.style_rates["multi"] + cfg.style_rates["garbage"])
            / sum(cfg.style_rates.values()), 4), ")")
print("naive fail rate =", round(naive_fail / n, 4),
      "(true problem =", round(m.true_naive_problem_rate(), 4), ")")
print("robust misparse count =", rob_mis)
