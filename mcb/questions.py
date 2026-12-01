"""合成选择题评测集。

每个 Dataset 由若干 Question 组成。题目与选项文本用固定词库 + 唯一编号构造，
保证“按选项内容解析”可测；正确答案在选项列表中的位置分布可指定，
用于制造答案位置均匀/很偏的评测集。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

# 固定词库:合成的选项内容彼此可区分,且不包含字母/数字标记,避免污染解析器。
_NOUNS = [
    "银杏", "潮汐", "玛瑙", "彗星", "苔藓", "琥珀", "极光", "珊瑚",
    "石墨", "臭氧", "蕨类", "冰川", "硅藻", "玄武岩", "季风", "信风",
    "硝石", "云母", "洋流", "陨石",
]
_ADJ = [
    "恒温的", "惰性的", "多孔的", "层状的", "极性的", "脆性的",
    "共生的", "休眠的", "挥发的", "致密的",
]
_TOPICS = [
    "下列关于{topic}的陈述", "关于{topic}的性质判断", "以下对{topic}的描述",
    "与{topic}直接相关的是", "{topic}的主要成因是",
]
_TOPIC_WORDS = ["板块运动", "光合作用", "大气环流", "化学键", "地质年代",
                "酶催化反应", "天体运行", "生态演替", "晶体结构", "水循环"]

# 正确答案位置分布类型
DISTRIBUTIONS = ("uniform", "first_heavy", "last_heavy", "middle_heavy", "two_pos")


@dataclass
class Question:
    qid: str
    stem: str
    options: List[str]           # 当前(基准)排列下的选项内容, options[j] 对应位置 j
    correct_idx: int             # 当前排列下正确答案的位置
    correct_content: str         # 正确选项的文本(与排列无关)
    n_options: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_options = len(self.options)


@dataclass
class Dataset:
    name: str
    questions: List[Question]
    distribution: str
    n_options: int
    seed: int

    def answer_position_hist(self) -> List[int]:
        hist = [0] * self.n_options
        for q in self.questions:
            hist[q.correct_idx] += 1
        return hist

    def answer_position_freq(self) -> List[float]:
        hist = self.answer_position_hist()
        n = sum(hist)
        return [h / n for h in hist]


def _sample_positions(n_questions: int, n_options: int, distribution: str,
                      rng: random.Random) -> List[int]:
    """按指定分布采样每题正确答案的位置索引。"""
    if distribution == "uniform":
        weights = [1.0] * n_options
    elif distribution == "first_heavy":
        weights = [0.55] + [0.45 / (n_options - 1)] * (n_options - 1)
    elif distribution == "last_heavy":
        weights = [0.45 / (n_options - 1)] * (n_options - 1) + [0.55]
    elif distribution == "middle_heavy":
        w = [1.0] * n_options
        mid = n_options // 2
        w[mid] = 1.0 + 2.0 * n_options
        weights = w
    elif distribution == "two_pos":
        # 正确答案几乎只落在两个相邻位置(极端不均匀)
        weights = [0.0] * n_options
        a = 0
        b = min(1, n_options - 1)
        weights[a] = 0.5
        weights[b] = 0.5
    else:
        raise ValueError(f"unknown distribution: {distribution}")
    return [_weighted_choice(weights, rng) for _ in range(n_questions)]


def _weighted_choice(weights: Sequence[float], rng: random.Random) -> int:
    total = sum(weights)
    r = rng.random() * total
    upto = 0.0
    for i, w in enumerate(weights):
        upto += w
        if r <= upto:
            return i
    return len(weights) - 1


def make_dataset(name: str, n_questions: int, n_options: int,
                 distribution: str, seed: int) -> Dataset:
    """构造一个合成评测集。

    每题先在内部随机确定正确内容,再按 distribution 把它放到指定位置;
    其余位置填入干扰项。选项文本带唯一编号,保证内容级匹配可靠。
    """
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {DISTRIBUTIONS}")
    if not (2 <= n_options <= 5):
        raise ValueError("n_options 支持 2..5")
    rng = random.Random(seed)
    positions = _sample_positions(n_questions, n_options, distribution, rng)
    questions: List[Question] = []
    for qi, correct_pos in enumerate(positions):
        topic = rng.choice(_TOPIC_WORDS)
        stem = rng.choice(_TOPICS).format(topic=topic) + f"(编号{seed}-{qi})"
        # 正确内容 + 干扰项,文本均含唯一 token,保证不会互相子串匹配
        correct_text = f"{rng.choice(_ADJ)}{rng.choice(_NOUNS)}(条目{seed}-{qi}-0)"
        distractors = []
        for k in range(1, n_options):
            distractors.append(
                f"{rng.choice(_ADJ)}{rng.choice(_NOUNS)}(条目{seed}-{qi}-{k})"
            )
        options: List[Optional[str]] = [None] * n_options
        options[correct_pos] = correct_text
        pool = list(distractors)
        rng.shuffle(pool)
        pi = 0
        for j in range(n_options):
            if options[j] is None:
                options[j] = pool[pi]
                pi += 1
        questions.append(
            Question(
                qid=f"{name}-q{qi}",
                stem=stem,
                options=[str(x) for x in options],
                correct_idx=correct_pos,
                correct_content=correct_text,
            )
        )
    return Dataset(name=name, questions=questions, distribution=distribution,
                   n_options=n_options, seed=seed)


def apply_permutation(question: Question, perm: Sequence[int]) -> Question:
    """按排列 perm 返回新题目: 新位置 j 上放原选项 perm[j]。

    correct_idx 随之更新;correct_content 不变。
    """
    if sorted(perm) != list(range(question.n_options)):
        raise ValueError("perm 必须是 0..K-1 的一个排列")
    new_options = [question.options[p] for p in perm]
    new_correct = perm.index(question.correct_idx)
    return Question(
        qid=question.qid,
        stem=question.stem,
        options=new_options,
        correct_idx=new_correct,
        correct_content=question.correct_content,
    )
