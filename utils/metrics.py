"""
实验结果指标汇总计算工具
"""

import numpy as np
from typing import Dict, List


def compute_summary(results_list: List[dict], metrics: List[str]) -> Dict[str, dict]:
    """
    对一组run结果计算均值/标准差。

    Args:
        results_list: 每次run的结果字典列表
        metrics: 需要汇总的指标键名列表

    Returns:
        {metric: {'mean': float, 'std': float}}
    """
    summary = {}
    for m in metrics:
        vals = [r[m] for r in results_list if m in r]
        if vals:
            summary[m] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
        else:
            summary[m] = {'mean': 0.0, 'std': 0.0}
    return summary


def compute_improvement(proposed_val: float, baseline_val: float,
                         higher_is_better: bool = True) -> float:
    """计算提出算法相对基线的改进百分比"""
    if baseline_val == 0:
        return 0.0
    delta = proposed_val - baseline_val
    if not higher_is_better:
        delta = -delta
    return round(delta / abs(baseline_val) * 100, 2)


def wilcoxon_p(a: List[float], b: List[float]) -> float:
    """
    Wilcoxon符号秩检验（用于非参数显著性检验）。
    需要scipy，不可用时返回nan。
    """
    try:
        from scipy.stats import wilcoxon
        _, p = wilcoxon(a, b)
        return float(p)
    except Exception:
        return float('nan')


def format_table(all_results: dict, methods: list, scenarios_or_sizes,
                 metric: str, higher_is_better: bool = True) -> str:
    """
    生成对比表格字符串（用于控制台打印或写入文件）。

    Args:
        all_results: {scenario/size: {method: [run_dicts]}}
        methods: 方法名列表（第一个视为提出算法）
        scenarios_or_sizes: 场景/规模列表
        metric: 指标键名
        higher_is_better: 值越大越好时为True

    Returns:
        格式化后的表格字符串
    """
    col_w = 12
    proposed = methods[0]
    header = f"{'':>{col_w}}" + "".join(f"{str(s):>{col_w}}" for s in scenarios_or_sizes)
    lines = [header, "-" * len(header)]

    for m in methods:
        row = f"{m:>{col_w}}"
        for s in scenarios_or_sizes:
            vals = [r[metric] for r in all_results[s][m] if metric in r]
            mean = np.mean(vals) if vals else 0.0
            std  = np.std(vals)  if vals else 0.0
            row += f"{mean:>{col_w-4}.3f}±{std:.2f}"
        if m == proposed:
            row += "  ◀"
        lines.append(row)

    return "\n".join(lines)
