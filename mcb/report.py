"""自包含 HTML 报告生成(内联 CSS/SVG,无外部依赖,可离线打开)。"""
from __future__ import annotations

import html
from typing import List, Sequence

from .simulator import LETTERS, STYLES
from .experiment import ExperimentResult

STYLE_CN = {
    "clean": "纯字母", "wrapped": "答案在中间", "content": "只写选项内容",
    "ordinal_cn": "中文序号(甲/第二项)", "flip": "前后改口",
    "multi": "多选", "garbage": "无法解析",
}


def _esc(s) -> str:
    return html.escape(str(s))


def _pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}%"


def _bar_chart(labels: Sequence[str], series: List[dict], title: str,
               ymax=None, width=760) -> str:
    """分组柱状图。series: [{name, color, values}]"""
    n = len(labels)
    ns = len(series)
    bh, gap, group_gap = 22, 4, 26
    height = 70 + n * (ns * (bh + gap) + group_gap)
    if ymax is None:
        ymax = max(max(s["values"]) for s in series) * 1.15 or 1.0
    left, plot_w = 150, width - 200
    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img">']
    parts.append(f'<text x="{width/2}" y="24" class="chart-title">{_esc(title)}</text>')
    y0 = 46
    for i, lab in enumerate(labels):
        gy = y0 + i * (ns * (bh + gap) + group_gap)
        parts.append(f'<text x="{left-8}" y="{gy+bh*ns/2+4}" class="axis" '
                     f'text-anchor="end">{_esc(lab)}</text>')
        for si, s in enumerate(series):
            v = s["values"][i]
            w = max(1.0, plot_w * v / ymax)
            yy = gy + si * (bh + gap)
            parts.append(
                f'<rect x="{left}" y="{yy}" width="{w:.1f}" height="{bh}" '
                f'rx="3" fill="{s["color"]}"/>')
            parts.append(
                f'<text x="{left+w+5}" y="{yy+15}" class="val">{_pct(v) if v <= 1.5 else f"{v:.2f}"}</text>')
    parts.append("</svg>")
    legend = "".join(
        f'<span class="legend"><i style="background:{s["color"]}"></i>{_esc(s["name"])}</span>'
        for s in series)
    return f'<div class="chart-wrap">{"".join(parts)}<div class="legend-row">{legend}</div></div>'


def _table(headers: Sequence[str], rows: Sequence[Sequence], cls="") -> str:
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{c if isinstance(c, str) and c.startswith('<') else _esc(c)}</td>"
                      for c in row)
        trs.append(f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def _section(anchor: str, title: str, inner: str) -> str:
    return f'<section id="{anchor}"><h2>{_esc(title)}</h2>{inner}</section>'


def render(exp: ExperimentResult) -> str:
    acc = exp.acceptance
    nav = "".join(
        f'<a href="#{a}">{t}</a>' for a, t in [
            ("overview", "总览"), ("models", "仿真模型设定"), ("positions", "各位置选择比例"),
            ("scores", "打乱前后分数"), ("gaps", "分差拆分"), ("parsing", "解析效果"),
            ("failures", "失败样例"), ("design", "排列设计研究"), ("acceptance", "验收指标")])
    sections = [
        _section("overview", "总览", _overview(exp)),
        _section("models", "仿真模型设定", _model_configs(exp)),
        _section("positions", "每个模型各位置的选择比例", _positions(exp)),
        _section("scores", "打乱前后的分数", _scores(exp)),
        _section("gaps", "分差三部分拆分", _gaps(exp)),
        _section("parsing", "回答解析效果(健壮解析 vs 首字母基线)", _parsing(exp)),
        _section("failures", "解析失败/误判样例", _failures(exp)),
        _section("design", "有限预算下的排列设计研究", _design(exp)),
        _section("acceptance", "验收指标汇总", _acceptance_section(exp)),
    ]
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>选择题评测偏差分析与去偏评分报告</title>
<style>{_CSS}</style></head>
<body><header><h1>选择题评测偏差分析与去偏评分报告</h1>
<nav>{nav}</nav></header><main>{''.join(sections)}</main>
<footer>合成数据实验 · 纯 Python 标准库 + numpy 生成 · 报告可离线打开</footer></body></html>"""


# ---------------------------------------------------------------- 各分区

def _overview(exp: ExperimentResult) -> str:
    a = exp.acceptance
    cards = [
        ("评测集数", str(a["n_datasets"])),
        ("题目总数", str(a["n_questions"])),
        ("仿真回答总数", f'{a["n_responses"]:,}'),
        ("每题排列预算 B", str(exp.budget)),
        ("模型数", str(len(exp.models))),
        ("去偏答对率 MAE", _pct(a["preference"]["s_mae"], 2)),
        ("偏好 π 平均 RMSE", _pct(a["preference"]["pi_rmse"], 2)),
        ("健壮解析可判分率", _pct(a["parsing"]["robust_parseable_rate"])),
        ("首字母基线可判分率", _pct(a["parsing"]["naive_parseable_rate"])),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="card-v">{v}</div><div class="card-k">{_esc(k)}</div></div>'
        for k, v in cards)
    note = (
        "<p>核心结论:对选项位置做拉丁方打乱后,可从 (正确位置 → 选择位置) 计数矩阵中同时"
        "识别模型的真实掌握率 <code>s</code> 与位置偏好 <code>π</code>;"
        "原始首字母判分把<strong>位置偏好 × 答案分布不均</strong>和<strong>解析失败</strong>"
        "都混进了分数,本报告把两模型分差拆成能力差、布局差、解析差三部分(外加极小残差)。</p>")
    return f'<div class="cards">{cards_html}</div>{note}'


def _model_configs(exp: ExperimentResult) -> str:
    rows = []
    k0 = exp.datasets[0].n_options
    for m in exp.models:
        cfg = m.config
        pi = cfg.normalized_bias(5)
        rows.append([
            cfg.name, _pct(cfg.know_rate),
            _pct(m.true_effective_accuracy(k0)),
            "(" + ", ".join(f"{w:g}" for w in cfg.bias) + ")",
            "(" + ", ".join(_pct(p, 0) for p in pi[:4]) + ")",
            " / ".join(f"{STYLE_CN[s]} {_pct(cfg.style_rates[s], 0)}" for s in STYLES),
        ])
    return _table(["模型", "设定掌握率 know_rate", "解析口径有效真值 s*",
                   "偏好原始权重(5档)", "K=4 时归一化偏好(设定)",
                   "回答风格比例(设定)"], rows)


def _positions(exp: ExperimentResult) -> str:
    # 汇总到模型层面: 所有数据集的观测边际、估计 π、真值 π
    labels, obs, est_pi, true_pi = [], [], [], []
    for m in exp.models:
        name = m.config.name
        rs = list(exp.results[name].values())
        k = rs[0].k
        labels.append(name)
        obs.append([sum(r.estimate.observed_marginals[j] for r in rs) / len(rs)
                    for j in range(k)])
        est_pi.append([sum(r.estimate.pi_mle[j] for r in rs) / len(rs)
                       for j in range(k)])
        true_pi.append([sum(r.true_pi[j] for r in rs) / len(rs) for j in range(k)])
    pos_labels = [f"位置 {LETTERS[j]}" for j in range(4)]
    charts = []
    for i, lab in enumerate(labels):
        charts.append(_bar_chart(
            pos_labels,
            [{"name": "观测选择比例", "color": "#4e79a7", "values": obs[i]},
             {"name": "估计偏好 π", "color": "#f28e2b", "values": est_pi[i]},
             {"name": "解析口径真值 π*", "color": "#59a14f", "values": true_pi[i]}],
            lab, ymax=max(0.6, max(obs[i]) * 1.15)))
    return ("<p>观测比例同时含能力成分(掌握时必选对)与偏好成分;打乱后 MLE 估出的 π "
            "已剔除能力成分,应与解析口径真值 π* 重合(改口 flip 会轻微重塑偏好结构)。</p>"
            + "".join(charts))


def _scores(exp: ExperimentResult) -> str:
    rows = []
    k0 = exp.datasets[0].n_options
    for m in exp.models:
        name = m.config.name
        rs = list(exp.results[name].values())
        mean = lambda key: sum(getattr(r.parts, key) for r in rs) / len(rs)
        true_s = m.true_effective_accuracy(k0)
        rows.append([
            name,
            _pct(m.true_debiased_accuracy),
            _pct(true_s),
            _pct(mean("naive_identity")),
            _pct(mean("robust_identity")),
            _pct(mean("debiased")),
            _pct(mean("layout_effect")),
            _pct(mean("misparse_loss")),
            _pct(mean("parse_fail_rate")),
            _pct(mean("mle_joint_accuracy")),
            _pct(abs(mean("naive_identity") - true_s), 2),
            _pct(abs(mean("debiased") - true_s), 2),
        ])
    table = _table(
        ["模型", "设定 know_rate", "有效真值 s*", "①不打乱+首字母(原始做法)",
         "②不打乱+健壮解析", "③打乱汇总+健壮(去偏实测 U)",
         "布局效应 L", "首字母误判损失 M", "解析失败率",
         "MLE 联合准确率", "①的误差", "③的误差"], rows)
    chart = _bar_chart(
        [m.config.name for m in exp.models],
        [{"name": "①不打乱+首字母(原始)", "color": "#e15759",
          "values": [sum(r.parts.naive_identity for r in exp.results[m.config.name].values())
                     / len(exp.results[m.config.name]) for m in exp.models]},
         {"name": "③打乱去偏实测 U", "color": "#59a14f",
          "values": [sum(r.parts.debiased for r in exp.results[m.config.name].values())
                     / len(exp.results[m.config.name]) for m in exp.models]},
         {"name": "有效真值 s*", "color": "#bab0ac",
          "values": [m.true_effective_accuracy(k0) for m in exp.models]}],
        "原始首字母分 vs 去偏分 vs 有效真值")
    return ("<p>恒等关系: ①原始分 = ③去偏能力 U + 布局效应 L − 首字母误判损失 M。"
            "可见原始分同时被答案位置分布(L)和解析误判(M)污染;去偏实测 U 与有效真值"
            "高度吻合。</p>" + table + chart)


def _gaps(exp: ExperimentResult) -> str:
    blocks = []
    for row in exp.gap_summary:
        p = row["pooled"]
        blocks.append(
            f'<h3>{_esc(row["pair"])}</h3>'
            f'<p>原始首字母分差 {_pct(p["naive_gap"])} 拆分 → '
            f'<strong>真实能力差 {_pct(p["ability_gap"])}</strong>'
            f'(解析口径真值 {_pct(row["true_ability_gap"])}，恢复误差 '
            f'{_pct(row["ability_recovery_error"], 2)}；设定 know_rate 之差 '
            f'{_pct(row["true_know_gap"])}) + '
            f'<strong>位置偏好×答案分布差 {_pct(p["layout_gap"])}</strong> + '
            f'<strong>首字母误判差 {_pct(p["parse_misparse_gap"])}</strong>'
            f'(解析失败率差诊断 {_pct(p["parse_fail_gap"])})'
            f' + 残差 {_pct(p["residual"], 2)}。</p>')
        dist_rows = []
        for dist, d in sorted(row["by_distribution"].items()):
            dist_rows.append([dist, _pct(d["naive_gap"]), _pct(d["ability_gap"]),
                              _pct(d["layout_gap"]), _pct(d["parse_fail_gap"]),
                              _pct(d["parse_misparse_gap"]), _pct(d["residual"], 2)])
        blocks.append(_table(
            ["评测集答案分布", "首字母分差", "能力差", "布局差", "解析失败率差(诊断)",
             "首字母误判差", "残差"], dist_rows))
    return ("<p>布局差在答案分布均匀的评测集上应接近 0,在 first_heavy / last_heavy 等"
            "偏斜评测集上显著放大;解析失败率单独计数(不直接算错),其分差作为诊断列;"
            "首字母误判差是健壮解析器能直接挽回的部分,残差应接近 0。</p>"
            + "".join(blocks))


def _parsing(exp: ExperimentResult) -> str:
    a = exp.acceptance["parsing"]
    summary = _table(
        ["解析器", "可判分(单选)比例", "无法判分比例"],
        [["健壮解析器", _pct(a["robust_parseable_rate"]), _pct(a["robust_fail_rate"])],
         ["首字母基线", _pct(a["naive_parseable_rate"]), _pct(a["naive_fail_rate"])]])
    rows = []
    for style in STYLES:
        d = a["by_style"][style]
        rows.append([STYLE_CN[style], d["n"], _pct(d["robust_fail_rate"], 2),
                     _pct(d["naive_fail_rate"], 2)])
    by_style = _table(["回答风格", "样本数", "健壮解析判失败率",
                       "首字母基线判失败率"], rows)
    return summary + by_style


def _failures(exp: ExperimentResult) -> str:
    blocks = ["<p>每个模型取若干健壮解析器失败/误判或首字母基线出错的真实样例。</p>"]
    for m in exp.models:
        samples = []
        for r in exp.results[m.config.name].values():
            samples.extend(r.failure_samples)
        seen, uniq = set(), []
        for s in samples:
            key = s["text"]
            if key not in seen:
                seen.add(key)
                uniq.append(s)
        rows = []
        for s in uniq[:12]:
            rows.append([STYLE_CN.get(s["style"], s["style"]),
                         f'<span class="resp">{_esc(s["text"])}</span>',
                         s["intended"] or "—", s["correct"], s["robust"], s["naive"]])
        blocks.append(f"<h3>{_esc(m.config.name)}</h3>" + _table(
            ["风格", "回答原文", "意图", "正确", "健壮解析", "首字母基线"], rows))
    return "".join(blocks)


def _design(exp: ExperimentResult) -> str:
    rows = []
    for d in exp.design_study:
        b = d["balance"]
        rows.append([d["design"], d["budget"], _pct(d["pi_rmse"], 2),
                     _pct(d["pi_rmse_p95"], 2), _pct(d["s_error"], 2),
                     f'{b["cell_min"]}~{b["cell_max"]}', _pct(b["cell_cv"], 1),
                     b["zero_cells"]])
    table = _table(
        ["设计", "预算 B(每题排列数)", "偏好 π RMSE(均值)", "π RMSE(P95)",
         "有效能力 s 误差", "单元覆盖 min~max", "单元覆盖变异系数",
         "零覆盖单元数"], rows)
    chart = _bar_chart(
        [f"B={d['budget']} {d['design']}" for d in exp.design_study],
        [{"name": "偏好 π RMSE(越小越好)", "color": "#76b7b2",
          "values": [d["pi_rmse"] for d in exp.design_study]}],
        "不同预算与设计下的偏好估计误差", width=900)
    return ("<p><strong>结论:</strong>预算 B=K 的循环拉丁方让每个位置被正确答案均匀"
            "占据、转移矩阵单元零缺失,偏好估计误差最低;预算受限时贪心平衡设计优于"
            "随机设计;B=1(等于不打乱)无法分离能力与偏好,误差最大。</p>" + table + chart)


def _acceptance_section(exp: ExperimentResult) -> str:
    p, a = exp.acceptance["preference"], exp.acceptance["parsing"]
    rows = [
        ["偏好强度/真实答对率恢复", "有效能力(均匀位置准确率) MAE", _pct(p["s_mae"], 2),
         "估计 T 的平均对角 vs 解析口径有效真值 s*"],
        ["", "有效能力 P95 误差", _pct(p["s_p95"], 2), "95 分位误差"],
        ["", "结构参数 s vs 设定 know_rate 的 MAE", _pct(p["s_know_mae"], 2),
         "改口 flip 等风格会造成两者系统性差异(模型误设)"],
        ["", "非参数估计 s 的 MAE(交叉校验)", _pct(p["s_np_mae"], 2),
         "MLE 与非参数两种独立方法应接近"],
        ["", "缺失机制位置独立性 CV 均值", _pct(p["missing_cv_mean"], 3),
         "接近 0 说明可解析率与正确位置无关(MCAR),s/π 无需缺失修正"],
        ["", "偏好 π 的平均 L1 误差", _pct(p["pi_l1_mae"], 2), "总变差口径"],
        ["", "偏好 π 的 RMSE", _pct(p["pi_rmse"], 2), "逐位置均方根"],
        ["解析准确率", "健壮解析可判分率", _pct(a["robust_parseable_rate"]),
         "无法解析单独计数,不直接算错"],
        ["", "首字母基线可判分率", _pct(a["naive_parseable_rate"]),
         "改口/内容/中文序号/多选/垃圾全部受影响"],
        ["", "健壮 vs 基线 判分率提升",
         _pct(a["robust_parseable_rate"] - a["naive_parseable_rate"]),
         "解析改进的净收益"],
    ]
    for g in exp.acceptance["gaps"]:
        rows.append(["分差拆分", f'{g["pair"]} 能力差恢复误差',
                     _pct(g["ability_error"], 2),
                     f'原始分差 {_pct(g["pooled"]["naive_gap"])}，'
                     f'残差 {_pct(g["pooled"]["residual"], 2)}'])
    for b in exp.acceptance["baseline_comparison"]:
        rows.append(["对比首字母做法", f'{b["model"]} 不打乱首字母误差',
                     _pct(b["naive_identity_abs_error"], 2),
                     f'去偏口径误差仅 {_pct(b["debiased_abs_error"], 2)}'])
    return _table(["验收维度", "指标", "结果", "说明"], rows)


_CSS = """
:root{--bd:#d9dee7;--blue:#4e79a7;--ink:#1f2733;--mut:#667085}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
 color:var(--ink);background:#f5f7fb;line-height:1.55}
header{background:#16324f;color:#fff;padding:22px 32px}
header h1{margin:0 0 10px;font-size:22px}
nav{display:flex;flex-wrap:wrap;gap:14px}
nav a{color:#cfe0f5;text-decoration:none;font-size:14px}
nav a:hover{color:#fff;text-decoration:underline}
main{max-width:1080px;margin:0 auto;padding:24px 28px 60px}
section{background:#fff;border:1px solid var(--bd);border-radius:10px;
 padding:20px 24px;margin:18px 0}
h2{font-size:18px;margin:0 0 14px;padding-bottom:8px;border-bottom:2px solid #eef2f8}
h3{font-size:15px;margin:18px 0 8px;color:#234}
p{font-size:14px;color:#374151}
code{background:#eef2f8;padding:1px 5px;border-radius:4px;font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}
.card{background:#f8fafd;border:1px solid var(--bd);border-radius:8px;padding:12px 14px}
.card-v{font-size:22px;font-weight:700;color:var(--blue)}
.card-k{font-size:12px;color:var(--mut);margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{border:1px solid var(--bd);padding:7px 9px;text-align:left;vertical-align:top}
th{background:#eef2f8;font-weight:600}
tbody tr:nth-child(even){background:#fafbfd}
.chart-wrap{margin:14px 0;overflow-x:auto}
svg.chart{background:#fcfdff;border:1px solid var(--bd);border-radius:8px;width:100%;
 height:auto;min-width:560px}
.chart-title{font-size:14px;font-weight:600;fill:var(--ink)}
.axis{font-size:12px;fill:#374151}
.val{font-size:11px;fill:#374151}
.legend-row{display:flex;gap:16px;margin:8px 4px;flex-wrap:wrap}
.legend{font-size:12px;color:#374151;display:flex;align-items:center;gap:5px}
.legend i{width:12px;height:12px;border-radius:3px;display:inline-block}
.resp{display:inline-block;max-width:340px;color:#7a2e0e}
footer{text-align:center;color:var(--mut);font-size:12px;padding:20px}
"""
