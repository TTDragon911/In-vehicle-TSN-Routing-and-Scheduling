"""
实验结果可视化工具

颜色/线型约定：
  IPSO/DA-MPPO（提出算法）：红色实线，加粗
  对比算法按顺序：蓝/绿/橙各不同样式
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

plt.rcParams['font.family']        = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi']         = 150

METHOD_STYLES = {
    # ── Ch3 RACFP+优化器（顺序调度，含RACFP时间）──────────────────
    'RACFP+IPSO': {'color': '#c0392b', 'marker': 'D', 'linestyle': '-',  'lw': 2.5, 'label': 'RACFP+IPSO (Proposed)'},
    'RACFP+PSO':  {'color': '#5b6abf', 'marker': 'o', 'linestyle': '--', 'lw': 1.5, 'label': 'RACFP+PSO'},
    'RACFP+GSKA': {'color': '#2e8b57', 'marker': 's', 'linestyle': '-.',  'lw': 1.5, 'label': 'RACFP+GSKA'},
    'RACFP+IGWO': {'color': '#d4841a', 'marker': '^', 'linestyle': ':',  'lw': 1.5, 'label': 'RACFP+IGWO'},
    # ── Ch3 直接基线（无RACFP，全量流一次性优化）──────────────────
    'IPSO':      {'color': '#e74c3c', 'marker': 'd', 'linestyle': '--', 'lw': 1.5, 'label': 'IPSO'},
    'PSO':       {'color': '#2980b9', 'marker': 'o', 'linestyle': '--', 'lw': 1.5, 'label': 'PSO'},
    'GSKA':      {'color': '#27ae60', 'marker': 's', 'linestyle': '-.',  'lw': 1.5, 'label': 'GSKA'},
    'IGWO':      {'color': '#f39c12', 'marker': '^', 'linestyle': ':',  'lw': 1.5, 'label': 'IGWO'},
    'LB-KPR+GA': {'color': '#8e44ad', 'marker': 'p', 'linestyle': '--', 'lw': 1.5, 'label': 'LB-KPR+GA'},
    # ── Ch4 在线调度 ──────────────────────────────────────────────
    'DA-MPPO': {'color': '#e74c3c', 'marker': 'D', 'linestyle': '-',  'lw': 2.5, 'label': 'DA-MPPO (Proposed)'},
    'PPO':     {'color': '#2980b9', 'marker': 'o', 'linestyle': '--', 'lw': 1.5, 'label': 'PPO'},
    'GAT-PPO': {'color': '#27ae60', 'marker': 's', 'linestyle': '-.',  'lw': 1.5, 'label': 'GAT-PPO'},
    'Q-TAS':   {'color': '#f39c12', 'marker': '^', 'linestyle': ':',  'lw': 1.5, 'label': 'Q-TAS'},
}


def _style(method):
    """读取算法的统一绘图样式，未知方法使用默认灰色样式。"""

    return METHOD_STYLES.get(method, {'color': 'gray', 'marker': 'x',
                                       'linestyle': '-', 'lw': 1.5, 'label': method})


def _save(fig, path):
    """保存图像并关闭 figure，避免批量绘图时占用过多内存。"""

    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# 第三章：离线调度
# ══════════════════════════════════════════════════════════════════

def _ch3_errorbar(all_results, methods, flow_sizes, metric,
                   xlabel, ylabel, title, filename, out_dir,
                   ylim=None):
    """绘制第三章随流规模变化的均值和标准差误差线图。"""

    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        ys    = [np.mean([r[metric] for r in all_results[n][m]]) for n in flow_sizes]
        yerrs = [np.std([r[metric]  for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.errorbar(flow_sizes, ys, yerr=yerrs, label=st['label'],
                    color=st['color'], marker=st['marker'],
                    linestyle=st['linestyle'], linewidth=st['lw'],
                    capsize=4, capthick=1)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(loc='best'); ax.grid(True, alpha=0.3)
    if ylim:
        ax.set_ylim(*ylim)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, filename))


def plot_success_rate(all_results, methods, flow_sizes, out_dir):
    """绘制第三章调度成功率对比图。"""

    _ch3_errorbar(all_results, methods, flow_sizes,
                  'success_rate', '流数量 (N)', '调度成功率',
                  '不同流规模下的调度成功率对比', 'success_rate.png',
                  out_dir, ylim=(0, 1.05))


def plot_average_delay(all_results, methods, flow_sizes, out_dir):
    """绘制第三章平均端到端时延对比图。"""

    _ch3_errorbar(all_results, methods, flow_sizes,
                  'avg_delay_ms', '流数量 (N)', '平均端到端时延 (ms)',
                  '不同流规模下的平均E2E时延对比', 'average_delay.png', out_dir)


def plot_jitter(all_results, methods, flow_sizes, out_dir):
    """绘制第三章端到端时延抖动对比图。"""

    _ch3_errorbar(all_results, methods, flow_sizes,
                  'jitter_ms', '流数量 (N)', '时延抖动 (ms)',
                  '不同流规模下的时延抖动对比', 'jitter.png', out_dir)


def plot_bw_util(all_results, methods, flow_sizes, out_dir):
    """绘制第三章带宽利用率对比图。"""

    _ch3_errorbar(all_results, methods, flow_sizes,
                  'bw_util', '流数量 (N)', '带宽利用率',
                  '不同流规模下的带宽利用率对比', 'bw_util.png',
                  out_dir, ylim=(0, 1.05))


def plot_deadline_viol(all_results, methods, flow_sizes, out_dir):
    """绘制第三章 deadline 违反率对比图。"""

    _ch3_errorbar(all_results, methods, flow_sizes,
                  'deadline_viol', '流数量 (N)', '截止时间违反率',
                  '不同流规模下的截止时间违反率对比',
                  'deadline_viol.png', out_dir, ylim=(0, 1.0))


def plot_runtime(all_results, methods, flow_sizes, out_dir):
    """绘制第三章算法运行时间随流规模变化的曲线。"""

    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        ys = [np.mean([r['runtime_s'] for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.plot(flow_sizes, ys, label=st['label'],
                color=st['color'], marker=st['marker'],
                linestyle=st['linestyle'], linewidth=st['lw'])
    ax.set_xlabel('流数量 (N)'); ax.set_ylabel('运行时间 (s)')
    ax.set_title('不同算法运行时间对比')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'runtime.png'))


def plot_objective(all_results, methods, flow_sizes, out_dir):
    """绘制第三章目标函数值柱状对比图。"""

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(flow_sizes)); w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        ys = [np.mean([r['fitness'] for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.bar(x + i*w - 0.4 + w/2, ys, width=w, label=st['label'], color=st['color'])
    ax.set_xticks(x); ax.set_xticklabels(flow_sizes)
    ax.set_xlabel('流数量 (N)'); ax.set_ylabel('目标函数值')
    ax.set_title('目标函数值对比')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'objective.png'))


def plot_convergence(conv_data: dict, out_dir: str):
    """绘制收敛曲线（fitness vs epoch）"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, history in conv_data.items():
        st = _style(m)
        ax.plot(range(1, len(history) + 1), history, label=st['label'],
                color=st['color'], linestyle=st['linestyle'], linewidth=st['lw'])
    ax.set_xlabel('迭代次数 (Epoch)'); ax.set_ylabel('目标函数值 (Fitness)')
    ax.set_title('优化收敛曲线对比')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'convergence.png'))


# ══════════════════════════════════════════════════════════════════
# 第四章：在线动态调度
# ══════════════════════════════════════════════════════════════════

def _ch4_bar(all_results, methods, scenarios, metric, ylabel, title,
              filename, out_dir, scale=1.0, ylim=None):
    """绘制第四章不同场景下的分组柱状图，并包含标准差误差线。"""

    x  = np.arange(len(scenarios)); w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, m in enumerate(methods):
        ys = [np.mean([r[metric] for r in all_results[sc][m]]) * scale
              for sc in scenarios]
        yerrs = [np.std([r[metric] for r in all_results[sc][m]]) * scale
                 for sc in scenarios]
        st = _style(m)
        bars = ax.bar(x + i*w - 0.4 + w/2, ys, width=w, yerr=yerrs,
                       label=st['label'], color=st['color'],
                       error_kw={'capsize': 3})
        for bar, y in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{y:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(['突发流场景' if s == 'burst' else '故障场景'
                         for s in scenarios])
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, axis='y')
    if ylim:
        ax.set_ylim(*ylim)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, filename))


def plot_ch4_success_rate(all_results, methods, scenarios, out_dir):
    """绘制第四章动态调度成功率对比图。"""

    _ch4_bar(all_results, methods, scenarios, 'success_rate',
             '调度成功率', '动态调度成功率对比',
             'ch4_success_rate.png', out_dir, ylim=(0, 1.05))


def plot_ch4_e2e(all_results, methods, scenarios, out_dir):
    """绘制第四章平均端到端时延对比图。"""

    _ch4_bar(all_results, methods, scenarios, 'e2e_delay_us',
             '端到端时延 (μs)', '平均E2E时延对比', 'ch4_e2e_delay.png', out_dir)


def plot_ch4_jitter(all_results, methods, scenarios, out_dir):
    """绘制第四章端到端时延抖动对比图。"""

    _ch4_bar(all_results, methods, scenarios, 'jitter_us',
             '时延抖动 (μs)', 'E2E时延抖动对比（越低越好）',
             'ch4_jitter.png', out_dir)


def plot_ch4_bw_util(all_results, methods, scenarios, out_dir):
    """绘制第四章在线场景带宽利用率对比图。"""

    _ch4_bar(all_results, methods, scenarios, 'bw_util',
             '带宽利用率', '带宽利用率对比',
             'ch4_bw_util.png', out_dir, ylim=(0, 1.05))


def plot_ch4_deadline_viol(all_results, methods, scenarios, out_dir):
    """绘制第四章 deadline 违反率对比图。"""

    _ch4_bar(all_results, methods, scenarios, 'deadline_viol',
             '截止时间违反率', '截止时间违反率对比（越低越好）',
             'ch4_deadline_viol.png', out_dir, ylim=(0, 1.0))


def plot_ch4_recovery(all_results, methods, out_dir):
    """绘制第四章链路故障场景恢复时间对比图。"""

    fig, ax = plt.subplots(figsize=(7, 5))
    names  = [_style(m)['label'] for m in methods]
    vals   = [np.mean([r['recovery_us'] for r in all_results['failure'][m]])
              for m in methods]
    errs   = [np.std([r['recovery_us']  for r in all_results['failure'][m]])
              for m in methods]
    colors = [_style(m)['color'] for m in methods]
    bars   = ax.bar(names, vals, color=colors, yerr=errs,
                     error_kw={'capsize': 4})
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                f'{v:.0f}μs', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('故障恢复时延 (μs)')
    ax.set_title('链路故障场景恢复时延对比（越低越好）')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'ch4_recovery.png'))


def plot_ch4_inference(all_results, methods, out_dir):
    """绘制第四章在线推理时间对比图。"""

    fig, ax = plt.subplots(figsize=(7, 5))
    names = [_style(m)['label'] for m in methods]
    vals  = []
    errs  = []
    for m in methods:
        all_inf = []
        for sc in ['burst', 'failure']:
            all_inf += [r['inference_us'] for r in all_results[sc][m]]
        vals.append(np.mean(all_inf))
        errs.append(np.std(all_inf))
    colors = [_style(m)['color'] for m in methods]
    bars   = ax.bar(names, vals, color=colors, yerr=errs,
                     error_kw={'capsize': 4})
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                f'{v:.1f}μs', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('推理时延 (μs)')
    ax.set_title('在线推理时延对比（越低越好）')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'ch4_inference.png'))


def plot_training_curve(training_curves: dict, out_dir: str):
    """绘制各算法训练奖励曲线（第四章强化学习方法）。"""
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for m, history in training_curves.items():
        if len(history) == 0:
            continue
        st = _style(m)
        if len(history) >= 20:
            x_vals = range(20, len(history) + 1)
            y_vals = np.convolve(history, np.ones(20)/20, mode='valid')
        else:
            # quick/smoke模式下epoch很少，直接画原始曲线，避免空滑窗。
            x_vals = range(1, len(history) + 1)
            y_vals = history
        ax.plot(x_vals, y_vals,
                label=st['label'], color=st['color'],
                linestyle=st['linestyle'], linewidth=st['lw'])
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel('训练 Epoch'); ax.set_ylabel('平均奖励 (Avg Reward)')
    ax.set_title('离线训练奖励曲线（20-epoch滑动平均）')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'training_curves.png'))


# ══════════════════════════════════════════════════════════════════
# 雷达图 — 多维指标综合对比
# ══════════════════════════════════════════════════════════════════

def plot_radar_ch4(all_results, methods, out_dir):
    """
    雷达图综合对比各算法在burst场景下的5个维度：
    调度成功率、低E2E时延、低抖动、低截止违反、低推理时延
    """
    dims  = ['调度成功率', '低时延', '低抖动', '低期限违反', '低推理时延']
    N     = len(dims)
    sc    = 'burst'
    angles= np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles+= angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    for m in methods:
        runs = all_results[sc][m]
        sr   = np.mean([r['success_rate']  for r in runs])
        e2e  = np.mean([r['e2e_delay_us']  for r in runs])
        jt   = np.mean([r['jitter_us']     for r in runs])
        dv   = np.mean([r['deadline_viol'] for r in runs])
        inf_ = np.mean([r['inference_us']  for r in runs])
        # 归一化到[0,1]，越大越好（部分指标取倒数）
        # 使用方法间相对值（最优=1）
        vals = [sr, 1.0, 1.0, 1.0 - dv, 1.0]  # placeholder，实际normalize后填
        vals = [sr,
                1.0 / (1.0 + e2e / 1000),
                1.0 / (1.0 + jt  / 1000),
                1.0 - dv,
                1.0 / (1.0 + inf_ / 100)]
        vals += vals[:1]
        st = _style(m)
        ax.plot(angles, vals, color=st['color'], linewidth=st['lw'],
                linestyle=st['linestyle'], label=st['label'])
        ax.fill(angles, vals, alpha=0.08, color=st['color'])

    ax.set_thetagrids(np.degrees(angles[:-1]), dims)
    ax.set_ylim(0, 1)
    ax.set_title('多维性能雷达图（burst场景）', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
    plt.tight_layout()
    _save(fig, os.path.join(out_dir, 'ch4_radar.png'))
