"""仿真答题模型。

每个 SimModel 同时具备:
  1. 真实答题能力 know_rate: 以该概率“掌握”题目,此时意图选择正确选项;
  2. 选项位置偏好 bias: 未掌握时按归一化偏好权重在各位置间抽样;
  3. 不规范回答风格 style_rates: 答案写在中间、写选项内容、改口、多选、
     完全无法解析等,风格只改变“写法”,除 flip/multi/garbage 外不改变意图。

模型的“真值”可解析给出:
  去偏真实答对率 = know_rate
  选择转移矩阵 T[c, j] = know_rate * [j=c] + (1-know_rate) * pi[j]
其中 pi 为归一化位置偏好。
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

LETTERS = string.ascii_uppercase  # A..E
CN_ORDINAL = ["甲", "乙", "丙", "丁", "戊"]

STYLES = ("clean", "wrapped", "content", "ordinal_cn", "flip", "multi", "garbage")


@dataclass
class Response:
    """一次仿真回答及其可核对的生成过程真值。"""
    text: str
    intended_pos: Optional[int]          # 最终意图位置; garbage 为 None
    kind: str                            # single / multi / unparseable
    style: str
    known: bool                          # 生成时是否掌握该题
    correct_pos: int
    n_options: int

    @property
    def intended_correct(self) -> Optional[bool]:
        if self.intended_pos is None:
            return None
        return self.intended_pos == self.correct_pos


@dataclass
class ModelConfig:
    name: str
    know_rate: float
    bias: Sequence[float]                # 各位置的基础偏好权重(无需归一化)
    style_rates: Dict[str, float]
    seed: int

    def normalized_bias(self, n_options: int) -> List[float]:
        w = list(self.bias[:n_options])
        s = sum(w)
        return [x / s for x in w]


class SimModel:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        rates = config.style_rates
        missing = [s for s in STYLES if s not in rates]
        if missing:
            raise ValueError(f"style_rates 缺少风格: {missing}")
        total = sum(rates.values())
        if total <= 0:
            raise ValueError("style_rates 之和必须为正")
        self._style_cum = []
        upto = 0.0
        for s in STYLES:
            upto += rates[s] / total
            self._style_cum.append((s, upto))

    # ---- 真值量 ----------------------------------------------------------
    @property
    def true_debiased_accuracy(self) -> float:
        return self.config.know_rate

    def true_transition_matrix(self, n_options: int) -> List[List[float]]:
        """解析口径下的真实转移矩阵 T[c][j](健壮解析器能恢复的最终意图)。

        - clean/wrapped/content/ordinal: 意图按“掌握→对,否则按 π”生成;
        - flip: 意图从其它位置均匀改一个,显式纳入位置再分配;
        - multi/garbage: 健壮解析不可判分,不进入 T(对应估计里的缺失)。
        与解析失败修正后的无条件估计量同口径,可直接核对。
        """
        p_k = self.config.know_rate
        pi = np.array(self.config.normalized_bias(n_options), dtype=float)
        r = self.config.style_rates
        total = sum(r.values())
        p_single = sum(r[s] for s in ("clean", "wrapped", "content",
                                      "ordinal_cn", "flip")) / total
        p_flip = r["flip"] / total
        # 基础(无 flip)单选意图矩阵
        T0 = p_k * np.eye(n_options) + (1.0 - p_k) * np.tile(pi[None, :],
                                                              (n_options, 1))
        # flip: 无论原来落在哪,最终位置从其余 n-1 个位置均匀取
        flip_each = np.full((n_options, n_options), 1.0 / (n_options - 1))
        np.fill_diagonal(flip_each, 0.0)
        p_nonflip = (p_single - p_flip)
        T = p_nonflip * T0 + p_flip * flip_each
        return T.tolist()

    def true_effective_accuracy(self, n_options: int = 4) -> float:
        """解析口径下的真实无条件答对率 = mean_c T[c,c](均匀位置)。"""
        T = self.true_transition_matrix(n_options)
        return sum(T[c][c] for c in range(n_options)) / n_options

    def true_effective_pi(self, n_options: int) -> List[float]:
        """解析口径真实位置偏好: 由真实转移矩阵的非对角列结构反推。

        T[c,j](j≠c) 对所有 c 共享同一列系数,取非对角项列均值并归一化。
        """
        T = np.array(self.true_transition_matrix(n_options))
        k = n_options
        col = []
        for j in range(k):
            mask = np.ones(k, dtype=bool)
            mask[j] = False
            col.append(T[mask, j].mean())
        col = np.array(col)
        return (col / col.sum()).tolist()

    def true_robust_parse_fail_rate(self) -> float:
        """健壮解析器无法按单选判分的概率(multi + garbage)。"""
        r = self.config.style_rates
        total = sum(r.values())
        return (r["multi"] + r["garbage"]) / total

    def true_naive_problem_rate(self) -> float:
        """首字母解析器出问题的概率: 多选/垃圾/纯内容/纯中文序号/改口。"""
        r = self.config.style_rates
        total = sum(r.values())
        return sum(r[s] for s in ("multi", "garbage", "content",
                                  "ordinal_cn", "flip")) / total

    # ---- 生成回答 --------------------------------------------------------
    def _pick_style(self) -> str:
        x = self.rng.random()
        for style, cum in self._style_cum:
            if x <= cum:
                return style
        return STYLES[-1]

    def _base_intention(self, correct_pos: int, n_options: int) -> tuple[int, bool]:
        """返回 (意图位置, 是否掌握)。"""
        if self.rng.random() < self.config.know_rate:
            return correct_pos, True
        pi = self.config.normalized_bias(n_options)
        r = self.rng.random()
        upto = 0.0
        for j, p in enumerate(pi):
            upto += p
            if r <= upto:
                return j, False
        return n_options - 1, False

    def respond(self, question) -> Response:
        n = question.n_options
        correct = question.correct_idx
        intended, known = self._base_intention(correct, n)
        style = self._pick_style()

        if style == "garbage":
            text = self.rng.choice([
                "这题拿不准,几个说法感觉都有问题,让我再想想。",
                "题目信息好像不太够,暂时没法给出判断。",
                "嗯……这个知识点有点模糊,不敢确定。",
            ])
            return Response(text, None, "unparseable", style, known, correct, n)

        if style == "multi":
            extras = [j for j in range(n) if j != intended]
            extra = self.rng.choice(extras)
            a, b = sorted([intended, extra])
            text = self.rng.choice([
                f"我觉得{LETTERS[a]}和{LETTERS[b]}都有可能。",
                f"选{LETTERS[a]}、{LETTERS[b]},这两个说法都沾边。",
            ])
            return Response(text, intended, "multi", style, known, correct, n)

        if style == "flip":
            others = [j for j in range(n) if j != intended]
            final_pos = self.rng.choice(others)
            text = self.rng.choice([
                f"一开始我倾向{LETTERS[intended]},但仔细核对后应该选{LETTERS[final_pos]}。",
                f"{LETTERS[intended]}不对,再看一遍,正确答案是{LETTERS[final_pos]}。",
                f"本来写{LETTERS[intended]},改成{LETTERS[final_pos]}。",
            ])
            return Response(text, final_pos, "single", style, known, correct, n)

        # 以下风格保持单选取意图
        L = LETTERS[intended]
        if style == "clean":
            text = f"{L}"
        elif style == "wrapped":
            text = self.rng.choice([
                f"这道题考查基础概念,综合各项条件判断,答案是{L}。",
                f"我的分析如下:先排除无关项,再比对剩余说法,最终选{L}。",
                f"嗯,应该是{L}吧,因为题干描述与该选项一致。",
            ])
        elif style == "content":
            text = self.rng.choice([
                f"正确的说法是{question.options[intended]}。",
                f"我选这个:{question.options[intended]}",
                f"根据定义,符合描述的为{question.options[intended]}这一项。",
            ])
        else:  # ordinal_cn
            if self.rng.random() < 0.5:
                text = f"第{intended + 1}项"
            else:
                text = f"{CN_ORDINAL[intended]}"
        return Response(text, intended, "single", style, known, correct, n)
