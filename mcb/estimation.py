"""偏好强度估计与去偏真实答对率。

观测数据: 在多种选项排列下,正确答案位置 c 与模型最终选择位置 j 的配对计数
M[c][j](只含解析成功的单选回答)。

生成模型(与 simulator 同构):
    T[c][j] = s * [j=c] + (1-s) * pi[j],   pi = softmax(theta)
其中 s 即去偏后的真实答对率(掌握率),theta 决定各位置偏好。
用梯度上升(MLE)拟合;另给一个无需迭代的非参数估计器做交叉校验。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.optimize import minimize

_EPS = 1e-12


@dataclass
class Estimate:
    n_options: int
    s_mle: float                                  # MLE 去偏真实答对率(MCAR 下即无条件 s)
    pi_mle: List[float]                           # MLE 归一化位置偏好
    T_mle: List[List[float]]                      # 行归一化转移矩阵 P(j|c)
    s_np: float                                   # 非参数交叉估计
    pi_np: List[float]
    observed_marginals: List[float]               # 原始观测的位置选择边际比例(可解析样本内)
    n_observations: int
    n_attempts: int                               # 全部回答数(含解析失败)
    parseable_rate: float                         # r = 可解析比例(诊断量)
    missing_position_cv: float                    # 各正确位置可解析率变异系数(独立性检验)
    n_diagonal_observed: List[int] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def uniform_accuracy(self) -> float:
        """条件口径: 均匀答案位置下、且回答可解析时的期望答对率 = mean_c T[c,c]。

        与 simulator 转移矩阵的行条件部分同口径;MCAR 缺失不影响此量。
        """
        k = self.n_options
        return sum(self.T_mle[c][c] for c in range(k)) / k

    def joint_uniform_accuracy(self) -> float:
        """联合口径: 均匀位置下所有尝试的期望答对率 = r × 条件准确率。

        与 simulator.true_effective_accuracy 及健壮解析实测正确率同口径
        (解析失败的尝试不得分)。MCAR 下 r 为全局可解析率。
        """
        return self.parseable_rate * self.uniform_accuracy()

    def preference_l1(self) -> float:
        """偏好强度: pi 与均匀分布的总变差(0=无偏好,越大越强)。"""
        k = self.n_options
        return float(sum(abs(p - 1.0 / k) for p in self.pi_mle))

    def preference_max_ratio(self) -> float:
        """最强/最弱位置偏好之比(>=1)。"""
        return float(max(self.pi_mle) / max(min(self.pi_mle), _EPS))

    def top_bottom_gap(self) -> float:
        """最受偏好与最不受偏好位置的概率差。"""
        return float(max(self.pi_mle) - min(self.pi_mle))


def build_T(s: float, pi: np.ndarray) -> np.ndarray:
    k = pi.shape[0]
    return s * np.eye(k) + (1.0 - s) * np.tile(pi[None, :], (k, 1))


def _softmax(theta: np.ndarray) -> np.ndarray:
    z = theta - theta.max()
    e = np.exp(z)
    return e / e.sum()


def _unpack(x: np.ndarray, k: int) -> tuple[np.ndarray, float, np.ndarray]:
    theta, u = x[:k], x[k]
    pi = _softmax(theta)
    s = 1.0 / (1.0 + np.exp(-np.clip(u, -60, 60)))
    return pi, float(s), build_T(s, pi)


def _neg_ll_and_grad(x: np.ndarray, M: np.ndarray, k: int):
    """负对数似然及解析梯度(参数: theta(K) + sigmoid 前的 u)。

    模型 T[c,j] = s*[j=c] + (1-s) pi[j], pi=softmax(theta), s=sigmoid(u)。
    令 W = M/T (即 d loglik/dT),用标准雅可比连乘,避免手化简出错。
    """
    pi, s, T = _unpack(x, k)
    Tc = np.clip(T, _EPS, 1.0)
    W = M / Tc                                  # W[c,j] = d loglik / d T[c,j]

    # ---- 对 pi(在与 s 独立的单纯形坐标下) ----
    # T[c,j] = s*delta + (1-s) pi_j,故 dT[c,j]/d pi_n = (1-s)*delta_jn:
    #   d loglik/d pi_n = (1-s) * sum_c W[c,n]
    # softmax 约束在雅可比 J=d pi/d theta 中处理。
    dL_dpi = (1.0 - s) * W.sum(axis=0)
    # softmax 雅可比 d pi / d theta: J[j,n] = pi_j*(delta_jn - pi_n)
    J = pi[:, None] * (np.eye(k) - pi[None, :])
    grad_theta = J.T @ dL_dpi

    # ---- 对 s ----
    # d T[c,j]/d s = delta_cj - pi_j
    dT_ds = np.eye(k) - np.tile(pi[None, :], (k, 1))
    grad_s = float((W * dT_ds).sum())
    grad_u = grad_s * s * (1.0 - s)            # 经 sigmoid

    grad = np.concatenate([grad_theta, [grad_u]])
    nll = -float((M * np.log(Tc)).sum())
    return nll, -grad


def mle_transition(M: np.ndarray, n_restarts: int = 6) -> tuple[float, np.ndarray, np.ndarray, float]:
    """L-BFGS-B 多起点最小化负对数似然。返回 (s, pi, T, loglik)。"""
    k = M.shape[0]
    rng = np.random.default_rng(0)
    starts = [np.zeros(k + 1)]
    starts.append(np.concatenate([np.linspace(-1.5, 1.5, k), [0.5]]))
    for _ in range(n_restarts - 2):
        starts.append(rng.normal(scale=1.2, size=k + 1))

    best = None
    for x0 in starts:
        res = minimize(_neg_ll_and_grad, x0, args=(M, k), jac=True,
                       method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9})
        pi, s, T = _unpack(res.x, k)
        loglik = float((M * np.log(np.clip(T, _EPS, 1.0))).sum())
        if best is None or loglik > best[3]:
            best = (s, pi, T, loglik)
    return best  # type: ignore[return-value]


def nonparametric(M: np.ndarray) -> tuple[float, np.ndarray]:
    """非参数估计(假设排列使正确位置 c 近似均匀)。返回的是【可解析条件下】的量。

    A = mean_j M[j,j]/colsum_j 为平均对角准确率;
    m_j = 列边际;在均匀 c 下 m_j = s_cond/K + (1-s_cond) pi_j。
    解出 s_cond = (A - mbar)/(1 - mbar), mbar = mean_j m_j;
    无条件 s 由 estimate() 统一乘可解析率 r 修正。
    """
    k = M.shape[0]
    col = M.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        diag = np.where(col > 0, np.diag(M) / np.maximum(col, 1), np.nan)
    A = float(np.nanmean(diag))
    total = M.sum()
    m = (M.sum(axis=0) / total) if total > 0 else np.full(k, 1.0 / k)
    mbar = float(m.mean())
    s = (A - mbar) / max(1.0 - mbar, _EPS)
    s = min(max(s, 0.0), 1.0)
    if 1.0 - s > _EPS:
        pi = (m - s / k) / (1.0 - s)
    else:
        pi = np.full(k, 1.0 / k)
    # 数值修正: 截断后重新归一化
    pi = np.clip(pi, 0.0, 1.0)
    if pi.sum() <= 0:
        pi = np.full(k, 1.0 / k)
    pi = pi / pi.sum()
    return s, pi


def estimate(M: np.ndarray, attempts_by_correct: np.ndarray = None) -> Estimate:
    """从配对计数矩阵估计偏好与去偏真实答对率。

    M[c][j]: 正确答案在位置 c、且回答被健壮解析为单选 j 的次数。
    attempts_by_correct[c]: 正确答案在 c 的全部回答次数(含解析失败)。
        缺省时视为没有解析失败(r=1),退化为纯 MLE。

    解析失败处理: MLE/非参数识别“可解析条件模型”
        T_cond[c,j] = s*[j=c] + (1-s) pi[j]
    多项 MLE 只依赖行条件分布 P(j|c);当缺失机制与位置无关(各正确位置可解析率
    近似相等,用变异系数 missing_position_cv 检验)时,每行的缺失概率同为 r,
    归一化后 P_obs(j|c) 与无条件 P(j|c) 完全相同,故 s、π 无需修正即可直接识别,
    解析失败只损失样本量。r 与 CV 仍作为诊断保留;若 CV 明显偏大说明缺失与位置
    相关(非随机缺失),此时估计量有偏,需对缺失过程另行建模。
    """
    M = np.asarray(M, dtype=float)
    k = M.shape[0]
    s_mle, pi_mle, T_mle, loglik = mle_transition(M)
    s_np, pi_np = nonparametric(M)
    n_obs = int(M.sum())

    if attempts_by_correct is None:
        attempts = M.sum(axis=1)
        n_attempts = n_obs
    else:
        attempts = np.asarray(attempts_by_correct, dtype=float)
        n_attempts = int(attempts.sum())
    r = n_obs / n_attempts if n_attempts > 0 else 1.0

    # 缺失机制位置独立性检验: 各正确位置可解析率的变异系数
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(attempts > 0, M.sum(axis=1) / np.maximum(attempts, 1), np.nan)
    valid = rates[~np.isnan(rates)]
    mean_r = valid.mean()
    missing_cv = float(valid.std() / mean_r) if mean_r > 0 else float("inf")

    total = M.sum()
    marginals = (M.sum(axis=0) / total).tolist() if total > 0 else [1.0 / k] * k
    return Estimate(
        n_options=k,
        s_mle=float(s_mle),
        pi_mle=pi_mle.tolist(),
        T_mle=T_mle.tolist(),
        s_np=float(s_np),
        pi_np=pi_np.tolist(),
        observed_marginals=marginals,
        n_observations=n_obs,
        n_attempts=n_attempts,
        parseable_rate=float(r),
        missing_position_cv=missing_cv,
        n_diagonal_observed=np.diag(M.astype(int)).tolist(),
        extra={"loglik": loglik},
    )
