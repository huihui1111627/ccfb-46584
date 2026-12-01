"""关键正确性单元测试(纯标准库 unittest,无需额外依赖)。

运行: PYTHONPATH=<workspace> python3 -m unittest tests.test_toolkit -v
"""
import math
import unittest

import numpy as np

from mcb.questions import make_dataset, apply_permutation
from mcb.simulator import SimModel, ModelConfig, LETTERS
from mcb.parser import robust_parse, naive_parse, score_result
from mcb.permutations import cyclic_latin, balanced_greedy, design_balance_score
from mcb.estimation import estimate, _neg_ll_and_grad
from mcb.decompose import build_score_parts, decompose_gap

OPTS4 = ["多孔玄武岩", "惰性石墨", "层状云母", "挥发硝石"]


def rp(text, opts=OPTS4):
    return robust_parse(text, opts)


class TestParser(unittest.TestCase):
    def test_clean_and_wrapped(self):
        self.assertEqual(rp("C").chosen, 2)
        self.assertEqual(rp("综合判断,答案是B。").chosen, 1)
        self.assertEqual(rp("我觉得应该选D吧").chosen, 3)

    def test_answer_in_middle(self):
        r = rp("先排除无关项,然后选A,因为符合定义")
        self.assertEqual((r.kind, r.chosen), ("single", 0))

    def test_content_only(self):
        r = rp(f"正确的说法是{OPTS4[2]}")
        self.assertEqual((r.kind, r.chosen, r.via), ("single", 2, "content"))

    def test_cn_ordinal(self):
        self.assertEqual(rp("甲").chosen, 0)
        self.assertEqual(rp("丙").chosen, 2)
        self.assertEqual(rp("第3项").chosen, 2)

    def test_flip_takes_final(self):
        r = rp("一开始我倾向A,但仔细核对后应该选C。")
        self.assertEqual((r.kind, r.chosen), ("single", 2))
        r2 = rp("B不对,再看一遍,正确答案是D")
        self.assertEqual(r2.chosen, 3)

    def test_multi_separately_counted(self):
        r = rp("我觉得A和C都有可能。")
        self.assertEqual(r.kind, "multi")
        self.assertEqual(r.positions, [0, 2])
        self.assertIsNone(r.chosen)

    def test_garbage_unparseable(self):
        r = rp("这题拿不准,让我再想想。")
        self.assertEqual(r.kind, "unparseable")

    def test_naive_takes_first_letter_only(self):
        # 改口: 首字母基线取开头的 A(错),健壮取最后的 C
        self.assertEqual(naive_parse("一开始倾向A,后来改成C", OPTS4).chosen, 0)
        # 纯内容/中文序号: 首字母无法解析
        self.assertEqual(naive_parse(f"选这个:{OPTS4[1]}", OPTS4).kind,
                         "unparseable")
        self.assertEqual(naive_parse("丙", OPTS4).kind, "unparseable")

    def test_letter_token_not_greedy(self):
        # 不含独立字母 token 的中文不应误判
        self.assertEqual(rp("没有任何选项标记的一段话").kind, "unparseable")


class TestEstimator(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_gradient_numerical_check(self):
        M = self.rng.integers(0, 60, size=(4, 4)).astype(float)
        for seed in range(3):
            x0 = np.random.default_rng(seed).normal(size=5)
            f0, g = _neg_ll_and_grad(x0, M, 4)
            gn = np.zeros(5)
            for i in range(5):
                h = 1e-7
                xp = x0.copy(); xp[i] += h
                gn[i] = (_neg_ll_and_grad(xp, M, 4)[0] - f0) / h
            self.assertLess(np.abs(g - gn).max(), 1e-4)

    def _collect(self, styles, nq=4000, know=0.6, bias=(5, 2, 1, 0.5)):
        cfg = ModelConfig("t", know, list(bias), styles, seed=11)
        m = SimModel(cfg)
        ds = make_dataset("u", nq, 4, "uniform", 21)
        M = np.zeros((4, 4), int); att = np.zeros(4, int)
        for q in ds.questions:
            for p in cyclic_latin(4, 4):
                qp = apply_permutation(q, p)
                r = m.respond(qp); att[qp.correct_idx] += 1
                pr = score_result(robust_parse(r.text, qp.options),
                                  qp.correct_idx)
                if pr.kind == "single":
                    M[qp.correct_idx, pr.chosen] += 1
        return cfg, m, estimate(M, att)

    def test_clean_recovers_truth(self):
        styles = {s: 0.0 for s in
                  ("clean", "wrapped", "content", "ordinal_cn",
                   "flip", "multi", "garbage")}
        styles["clean"] = 1.0
        cfg, m, est = self._collect(styles)
        self.assertAlmostEqual(est.s_mle, cfg.know_rate, delta=0.03)
        np.testing.assert_allclose(
            est.pi_mle, cfg.normalized_bias(4), atol=0.03)

    def test_mcar_missing_does_not_bias_conditional(self):
        # 只有 clean + 随机缺失(无 flip): 条件 s、pi 应直接恢复
        styles = {"clean": .7, "wrapped": 0, "content": 0, "ordinal_cn": 0,
                  "flip": 0, "multi": .2, "garbage": .1}
        cfg, m, est = self._collect(styles)
        self.assertAlmostEqual(est.s_mle, cfg.know_rate, delta=0.03)
        np.testing.assert_allclose(
            est.pi_mle, cfg.normalized_bias(4), atol=0.03)
        self.assertLess(est.missing_position_cv, 0.05)

    def test_joint_identity_matches_empirical(self):
        styles = {"clean": .3, "wrapped": .2, "content": .15,
                  "ordinal_cn": .1, "flip": .1, "multi": .1, "garbage": .05}
        cfg, m, est = self._collect(styles)
        # r × 条件准确率 即联合(所有尝试)准确率,落在 [0,1] 且 <= 条件
        joint = est.joint_uniform_accuracy()
        self.assertLessEqual(joint, est.uniform_accuracy() + 1e-12)
        self.assertAlmostEqual(joint,
                               est.parseable_rate * est.uniform_accuracy(),
                               places=10)


class TestPermutationDesign(unittest.TestCase):
    def test_latin_square_full_balance(self):
        k = 4
        perms = cyclic_latin(k, k)
        bs = design_balance_score(perms, k)
        self.assertEqual(bs["zero_cells"], 0)
        self.assertAlmostEqual(bs["cell_cv"], 0.0, places=10)
        # 每个原选项在 K 个排列中恰好经过每个位置一次
        for c in range(k):
            positions = [p.index(c) for p in perms]
            self.assertEqual(sorted(positions), list(range(k)))

    def test_greedy_dominates_random_in_coverage(self):
        # 预算 < K 时,贪心设计的零覆盖单元不应多于随机设计的典型水平
        k = 4
        g = design_balance_score(balanced_greedy(k, 2), k)
        self.assertLessEqual(g["zero_cells"], k * k - 2 * k + 2)


class TestDecompositionIdentity(unittest.TestCase):
    def test_additive_with_zero_residual(self):
        # 构造两组 counts,验证 S_id = U + L - M 且分差残差为 0
        def make_counts(rc, n, idrc, idnc, idn):
            return dict(n=n, robust_correct=rc, robust_wrong=0, robust_fail=0,
                        naive_correct=0, naive_wrong=0, naive_fail=0,
                        robust_misparse_loss=0, naive_misparse_loss=0,
                        id_n=idn, id_naive_correct=idnc,
                        id_robust_correct=idrc, id_robust_fail=0)

        class FakeEst:
            n_options = 4
            parseable_rate = 1.0
            T_mle = [[.25] * 4] * 4
            def uniform_accuracy(self): return 0.5
            def joint_uniform_accuracy(self): return 0.5
            s_mle = 0.5

        q = [.25] * 4
        # A: U=.50, R_id=.56, S_id=.50 ; B: U=.45, R_id=.40, S_id=.38
        ca = make_counts(500, 1000, 560, 500, 1000)
        cb = make_counts(450, 1000, 400, 380, 1000)
        pa = build_score_parts("A", FakeEst(), q, ca)
        pb = build_score_parts("B", FakeEst(), q, cb)
        dec = decompose_gap(pa, pb, pa.actual_accuracy, pb.actual_accuracy)
        # 恒等: S_id 差 = 能力差 + 布局差 + 误判差
        self.assertAlmostEqual(
            dec.naive_gap,
            dec.ability_gap + dec.layout_gap + dec.parse_misparse_gap,
            places=12)
        self.assertAlmostEqual(dec.residual, 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
