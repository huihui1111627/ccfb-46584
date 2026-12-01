"""回答解析器。

robust_parse: 尽量从各种不规范写法中恢复“最终意图位置”。
  - 改口(flip): 识别“改成/不对/应该选”等标记,只取最后一次改口之后的文本;
  - 答案在中间/包裹式: 全文扫描字母、中文序号(甲乙丙丁)、“第N项”;
  - 只写选项内容: 与题目选项做精确子串匹配;
  - 多选: 解析出多个不同位置 -> kind=multi,不强行算错;
  - 无法解析: kind=unparseable,单独计数。

naive_parse: 基线做法,只取全文第一个字母 token(对应“只认开头的字母”)。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .simulator import CN_ORDINAL, LETTERS

# 改口标记: 最后一个出现的标记之后的文本视为最终答案
_FLIP_RE = re.compile(r"(改成|改为|不对|更正|最终(?:答案)?是|应该选|正确答案是)")
# 独立字母 token: 避免把英文单词里的字母误当选项(合成文本里选项形如 “A”“选 B”)
_LETTER_TOKEN = lambda k: re.compile(rf"(?<![A-Za-z])([{LETTERS[:k]}])(?![A-Za-z])")
_CN_ORD_RE = lambda k: re.compile("|".join(CN_ORDINAL[:k]))
_NUM_RE = re.compile(r"第\s*([0-9]+)\s*项")


@dataclass
class ParseResult:
    kind: str                 # single / multi / unparseable
    positions: List[int]      # 解析出的位置(0-based); multi 时为多个
    chosen: Optional[int]     # single 时的位置,其余为 None
    via: str                  # 依据: letter / cn_ordinal / numeral / content / none
    is_correct: Optional[bool]  # 仅 single 时有真值


def _positions_from_letters(text: str, k: int) -> List[int]:
    return [m.group(1) and LETTERS.index(m.group(1)) for m in _LETTER_TOKEN(k).finditer(text)]


def _positions_from_cn(text: str, k: int) -> List[int]:
    out = []
    for m in _CN_ORD_RE(k).finditer(text):
        out.append(CN_ORDINAL.index(m.group(0)))
    return out


def _positions_from_numerals(text: str) -> List[int]:
    out = []
    for m in _NUM_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= 5:
            out.append(n - 1)
    return out


def _positions_from_content(text: str, k: int, options: List[str]) -> List[int]:
    out = []
    for j, opt in enumerate(options):
        if opt in text:
            out.append(j)
    return out


def robust_parse(text: str, options: List[str]) -> ParseResult:
    k = len(options)
    # 1) 改口:只看最后一次改口标记之后
    flips = list(_FLIP_RE.finditer(text))
    tail = text[flips[-1].end():] if flips else text

    # 2) 多来源收集候选位置
    pos_letters = _positions_from_letters(tail, k)
    pos_cn = _positions_from_cn(tail, k)
    pos_num = [p for p in _positions_from_numerals(tail) if p < k]
    pos_content = _positions_from_content(tail, k, options)

    if pos_letters:
        positions, via = pos_letters, "letter"
    elif pos_cn:
        positions, via = pos_cn, "cn_ordinal"
    elif pos_num:
        positions, via = pos_num, "numeral"
    elif pos_content:
        positions, via = pos_content, "content"
    else:
        return ParseResult("unparseable", [], None, "none", None)

    # 去重保序
    seen = set()
    uniq = []
    for p in positions:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    if len(uniq) > 1:
        return ParseResult("multi", uniq, None, via, None)
    return ParseResult("single", uniq, uniq[0], via, None)


def naive_parse(text: str, options: List[str]) -> ParseResult:
    """基线:只认全文第一个字母 token;没有字母即无法解析。"""
    k = len(options)
    m = _LETTER_TOKEN(k).search(text)
    if m is None:
        return ParseResult("unparseable", [], None, "none", None)
    pos = LETTERS.index(m.group(1))
    return ParseResult("single", [pos], pos, "letter", None)


def score_result(res: ParseResult, correct_idx: int) -> ParseResult:
    """填入 is_correct;multi/unparseable 不判对错(None)。"""
    if res.kind == "single":
        res.is_correct = (res.chosen == correct_idx)
    return res
