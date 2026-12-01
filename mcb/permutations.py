"""选项排列与有限预算下的实验设计。

排列表示为元组 p: 新位置 j 上放原选项 p[j](与 questions.apply_permutation 一致)。
预算 B = 每题评测的排列数。核心问题: B 远小于 K! 时选哪些排列,
才能让每个位置的偏好估计最准。

设计准则(对估计 K 个位置偏好权重最重要的两条平衡性质):
  P1 每个位置在 B 个排列中,都被正确答案“占据”过相同次数
     (正确位置在各位置均匀覆盖 -> 对角线校准);
  P2 对任意位置对,正确答案与观测位置的配对覆盖尽量均匀
     (转移矩阵各单元格观测数均衡)。
拉丁方(cyclic Latin square)用 B=K 即可同时满足,是小预算下的最优族。
"""
from __future__ import annotations

import itertools
import random
from typing import List, Sequence, Tuple

Perm = Tuple[int, ...]


def all_perms(k: int) -> List[Perm]:
    return [tuple(p) for p in itertools.permutations(range(k))]


def identity(k: int) -> Perm:
    return tuple(range(k))


def cyclic_latin(k: int, b: int) -> List[Perm]:
    """循环拉丁方: 取 b 个循环移位(shift=0..b-1)。

    b<=K。每个原选项(含正确答案)在 K 个排列中恰好出现在每个位置一次;
    b=K 时实现完全位置平衡,这是满足平衡的最小预算。
    """
    if not (1 <= b <= k):
        raise ValueError("cyclic_latin 要求 1 <= b <= k")
    return [tuple((j + s) % k for j in range(k)) for s in range(b)]


def random_perms(k: int, b: int, rng: random.Random) -> List[Perm]:
    """随机抽 b 个排列(朴素基线设计),固定含恒等排列便于与不打乱对比。"""
    pool = all_perms(k)
    rng.shuffle(pool)
    chosen: List[Perm] = [identity(k)]
    for p in pool:
        if len(chosen) >= b:
            break
        if p not in chosen:
            chosen.append(p)
    return chosen[:b]


def balanced_greedy(k: int, b: int) -> List[Perm]:
    """贪心平衡设计: 逐轮加入使“正确位置×观测位置”覆盖矩阵最均衡的排列。

    不依赖随机性,预算不足 K 时也尽量逼近平衡,用于和随机设计、拉丁方对比。
    """
    chosen = [identity(k)]
    if b == 1:
        return chosen
    candidates = [p for p in all_perms(k) if p != identity(k)]
    # cover[c][j]: 正确答案(原位置 c)被放到新位置 j 的累计次数
    cover = [[0] * k for _ in range(k)]
    _accumulate(cover, identity(k))
    while len(chosen) < b and candidates:
        best, best_score = None, None
        for p in candidates:
            score = _imbalance_after(cover, p, k)
            if best_score is None or score < best_score:
                best, best_score = p, score
        chosen.append(best)
        candidates.remove(best)
        _accumulate(cover, best)
    return chosen


def _accumulate(cover: List[List[int]], p: Perm) -> None:
    for c in range(len(p)):
        cover[c][p.index(c)] += 1


def _imbalance_after(cover: List[List[int]], p: Perm, k: int) -> float:
    """加入排列 p 后覆盖矩阵的不均衡度(方差 + 零覆盖惩罚)。"""
    sim = [row[:] for row in cover]
    _accumulate(sim, p)
    vals = [sim[c][j] for c in range(k) for j in range(k)]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    zeros = sum(1 for v in vals if v == 0)
    return var + zeros * 10.0


def design_balance_score(perms: Sequence[Perm], k: int) -> dict:
    """报告一个设计的平衡程度。

    cover[c][j]: 正确答案(原位置 c)在所选排列中被放到新位置 j 的次数。
    注意每个排列是双射,故位置【边际】覆盖必然恒等(无区分度);真正决定偏好
    可识别性的是 cover【单元】的均衡程度(变异系数)与零覆盖单元数:
    单元越均衡、零单元越少,转移矩阵各格观测越充分,偏好估计越准。
    """
    cover = [[0] * k for _ in range(k)]
    for p in perms:
        _accumulate(cover, p)
    marginal = [sum(cover[c][j] for c in range(k)) for j in range(k)]
    cells = [cover[c][j] for c in range(k) for j in range(k)]

    def cv(vals: List[int]) -> float:
        m = sum(vals) / len(vals)
        if m == 0:
            return float("inf")
        return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 / m

    zero_cells = sum(1 for v in cells if v == 0)
    return {
        "n_perms": len(perms),
        "marginal_cover": marginal,
        "cell_cv": cv(cells),
        "cell_min": min(cells),
        "cell_max": max(cells),
        "zero_cells": zero_cells,
    }
