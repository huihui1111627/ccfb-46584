"""选择题评测偏差分析与去偏评分工具 (multiple-choice bias toolkit).

模块:
  questions    合成评测集(题目/选项/正确答案位置分布)
  simulator    仿真答题模型(真实能力 + 选项位置偏好 + 不规范回答写法)
  parser       健壮回答解析器 + 只认首字母的基线解析器
  permutations 选项排列/实验设计
  estimation   偏好强度 MLE 估计、去偏真实答对率、非参数交叉校验
  decompose    分差三部分拆分(能力 / 位置偏好×答案分布 / 解析失败)
  experiment   实验编排与验收指标
  report       自包含 HTML 报告
"""

__all__ = [
    "questions",
    "simulator",
    "parser",
    "permutations",
    "estimation",
    "decompose",
    "experiment",
    "report",
]
