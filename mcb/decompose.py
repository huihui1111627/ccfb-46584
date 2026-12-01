"""两模型分差拆分(经验恒等式,严格可加,残差为 0)。

布局的本质: 选项打乱并汇总所有排列后,正确答案在各位置近似均匀,布局效应被消除;
而“不打乱”的原始评测里正确位置服从评测集自身的偏斜分布 q。因此同一模型有三个
可直接计数的经验量:

  U      汇总全部排列的健壮解析正确率(布局无关的有效能力,联合口径,失败不得分)
  R_id   仅恒等排列(=不打乱)的健壮解析正确率(含本评测集 q 的布局效应)
  S_id   仅恒等排列的首字母基线正确率(原始做法的分数)

恒等分解(每个模型):
  S_id = U + (R_id - U) - (R_id - S_id)
       = 能力 U + 布局效应 L + (-解析误判损失 M)
其中  L = R_id - U      位置偏好×答案分布不均造成的得失
      M = R_id - S_id   首字母解析相对健壮解析丢掉的分(改口/内容/序号/多选等)
解析失败率单独计数(它已包含在 U/R_id 的联合口径里,失败不得分)。

两模型 A、B 的首字母分差于是严格拆为三部分,残差恒为 0:
  ΔS_id = ΔU(真实能力差) + ΔL(布局差) - ΔM(解析误判差)
MLE 的去偏 s、π 及其联合准确率作为方法学估计量另行与仿真真值核对(见 acceptance)。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .estimation import Estimate


@dataclass
class ModelScoreParts:
    model: str
    q: List[float]
    # ---- 经验恒等式量(严格可加) ----
    debiased: float              # U: 汇总排列的布局无关有效能力(健壮,联合口径)
    robust_identity: float       # R_id: 不打乱+健壮解析
    naive_identity: float        # S_id: 不打乱+首字母(原始分数)
    layout_effect: float         # L = R_id - U
    misparse_loss: float         # M = R_id - S_id(首字母相对健壮的失分,>=0)
    # ---- 解析失败诊断 ----
    parse_fail_rate: float       # 汇总排列的 multi/garbage 比例
    identity_fail_rate: float    # 恒等排列的 multi/garbage 比例
    # ---- MLE 方法学估计量(供真值核对) ----
    mle_joint_accuracy: float    # r × 条件均匀准确率
    mle_structural_s: float      # 条件口径结构参数 s
    actual_accuracy: float       # = U(健壮实测,汇总)
    naive_accuracy: float        # = S_id(首字母实测,不打乱)
    layout_accuracy: float       # = R_id(健壮实测,不打乱)

    def as_row(self) -> dict:
        return {
            "model": self.model,
            "debiased": self.debiased,
            "robust_identity": self.robust_identity,
            "naive_identity": self.naive_identity,
            "layout_effect": self.layout_effect,
            "misparse_loss": self.misparse_loss,
            "parse_fail_rate": self.parse_fail_rate,
            "identity_fail_rate": self.identity_fail_rate,
            "mle_joint_accuracy": self.mle_joint_accuracy,
            "mle_structural_s": self.mle_structural_s,
            "actual_accuracy": self.actual_accuracy,
            "naive_accuracy": self.naive_accuracy,
            "layout_accuracy": self.layout_accuracy,
        }


@dataclass
class GapDecomposition:
    model_a: str
    model_b: str
    naive_gap: float
    ability_gap: float
    layout_gap: float
    parse_misparse_gap: float
    parse_fail_gap: float
    residual: float
    robust_gap: float

    def as_row(self) -> dict:
        return {
            "pair": f"{self.model_a} - {self.model_b}",
            "naive_gap": self.naive_gap,
            "ability_gap": self.ability_gap,
            "layout_gap": self.layout_gap,
            "parse_misparse_gap": self.parse_misparse_gap,
            "parse_fail_gap": self.parse_fail_gap,
            "residual": self.residual,
            "robust_gap": self.robust_gap,
        }


def layout_accuracy(est: Estimate, q: List[float]) -> float:
    """MLE 条件口径布局准确率 sum_c q[c] T[c,c](保留供需要参数化 T 的场景)。"""
    T = est.T_mle
    return float(sum(q[c] * T[c][c] for c in range(est.n_options)))


def build_score_parts(model: str, est: Estimate, q: List[float],
                      counts: dict) -> ModelScoreParts:
    n = counts["n"]
    # 汇总全部排列(布局无关,联合口径)
    U = counts["robust_correct"] / n
    fail_pooled = counts["robust_fail"] / n
    # 恒等排列(不打乱,反映本评测集 q)
    idn = counts["id_n"]
    R_id = counts["id_robust_correct"] / idn
    S_id = counts["id_naive_correct"] / idn
    fail_id = counts["id_robust_fail"] / idn

    L = R_id - U
    M = R_id - S_id
    return ModelScoreParts(
        model=model, q=list(q),
        debiased=U, robust_identity=R_id, naive_identity=S_id,
        layout_effect=L, misparse_loss=M,
        parse_fail_rate=fail_pooled, identity_fail_rate=fail_id,
        mle_joint_accuracy=est.joint_uniform_accuracy(),
        mle_structural_s=est.s_mle,
        actual_accuracy=U, naive_accuracy=S_id, layout_accuracy=R_id,
    )


def decompose_gap(a: ModelScoreParts, b: ModelScoreParts,
                  robust_a: float, robust_b: float) -> GapDecomposition:
    # 恒等: S_id = U + L - M,故分差严格可加
    naive_gap = a.naive_identity - b.naive_identity
    ability_gap = a.debiased - b.debiased
    layout_gap = a.layout_effect - b.layout_effect
    mis_gap = (-a.misparse_loss) - (-b.misparse_loss)
    fail_gap = (-a.identity_fail_rate) - (-b.identity_fail_rate)
    residual = naive_gap - (ability_gap + layout_gap + mis_gap)
    return GapDecomposition(
        model_a=a.model, model_b=b.model,
        naive_gap=naive_gap, ability_gap=ability_gap, layout_gap=layout_gap,
        parse_misparse_gap=mis_gap, parse_fail_gap=fail_gap,
        residual=residual, robust_gap=robust_a - robust_b,
    )
