"""
实验结果可视化工具

提供Chapter 3和Chapter 4实验的对比图绘制函数。
颜色/线型约定：
  IPSO/DA-MPPO（提出算法）：红色实线，加粗
  对比算法按顺序：蓝/绿/橙各不同样式
"""

import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams['font.family'] = 'SimHei'   # 支持中文标签
plt.rcParams['axes.unicode_minus'] = False

# 每个方法对应的颜色和样式
METHOD_STYLES = {
    'IPSO':    {'color': '#e74c3c', 'marker': 'D', 'linestyle': '-',  'lw': 2.5, 'label': 'IPSO (Proposed)'},
    'DA-MPPO': {'color': '#e74c3c', 'marker': 'D', 'linestyle': '-',  'lw': 2.5, 'label': 'DA-MPPO (Proposed)'},
    'PSO':     {'color': '#2980b9', 'marker': 'o', 'linestyle': '--', 'lw': 1.5, 'label': 'PSO'},
    'GSKA':    {'color': '#27ae60', 'marker': 's', 'linestyle': '-.',  'lw': 1.5, 'label': 'GSKA'},
    'IGWO':    {'color': '#f39c12', 'marker': '^', 'linestyle': ':',  'lw': 1.5, 'label': 'IGWO'},
    'PPO':     {'color': '#2980b9', 'marker': 'o', 'linestyle': '--', 'lw': 1.5, 'label': 'PPO'},
    'GAT-PPO': {'color': '#27ae60', 'marker': 's', 'linestyle': '-.',  'lw': 1.5, 'label': 'GAT-PPO'},
    'Q-TAS':   {'color': '#f39c12', 'marker': '^', 'linestyle': ':',  'lw': 1.5, 'label': 'Q-TAS'},
}


def _style(method):
    return METHOD_STYLES.get(method, {'color': 'gray', 'marker': 'x',
                                       'linestyle': '-', 'lw': 1.5, 'label': method})


# ── Chapter 3 可视化 ──────────────────────────────────────────────
def plot_success_rate(all_results, methods, flow_sizes, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        ys    = [np.mean([r['success_rate'] for r in all_results[n][m]]) for n in flow_sizes]
        yerrs = [np.std([r['success_rate']  for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.errorbar(flow_sizes, ys, yerr=yerrs, label=st['label'],
                    color=st['color'], marker=st['marker'],
                    linestyle=st['linestyle'], linewidth=st['lw'])
    ax.set_xlabel('流数量 (N)')
    ax.set_ylabel('调度成功率')
    ax.set_title('不同流规模下的调度成功率对比')
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'success_rate.png'), dpi=150)
    plt.close()


def plot_average_delay(all_results, methods, flow_sizes, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        ys    = [np.mean([r['avg_delay_ms'] for r in all_results[n][m]]) for n in flow_sizes]
        yerrs = [np.std([r['avg_delay_ms']  for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.errorbar(flow_sizes, ys, yerr=yerrs, label=st['label'],
                    color=st['color'], marker=st['marker'],
                    linestyle=st['linestyle'], linewidth=st['lw'])
    ax.set_xlabel('流数量 (N)')
    ax.set_ylabel('平均端到端时延 (ms)')
    ax.set_title('不同流规模下的平均E2E时延对比')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'average_delay.png'), dpi=150)
    plt.close()


def plot_runtime(all_results, methods, flow_sizes, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in methods:
        ys = [np.mean([r['runtime_s'] for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.plot(flow_sizes, ys, label=st['label'],
                color=st['color'], marker=st['marker'],
                linestyle=st['linestyle'], linewidth=st['lw'])
    ax.set_xlabel('流数量 (N)')
    ax.set_ylabel('运行时间 (s)')
    ax.set_title('不同算法运行时间对比')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'runtime.png'), dpi=150)
    plt.close()


def plot_objective(all_results, methods, flow_sizes, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(flow_sizes)); w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        ys = [np.mean([r['fitness'] for r in all_results[n][m]]) for n in flow_sizes]
        st = _style(m)
        ax.bar(x + i*w - 0.4 + w/2, ys, width=w, label=st['label'], color=st['color'])
    ax.set_xticks(x); ax.set_xticklabels(flow_sizes)
    ax.set_xlabel('流数量 (N)')
    ax.set_ylabel('目标函数值')
    ax.set_title('目标函数值对比')
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'objective.png'), dpi=150)
    plt.close()


def plot_convergence(conv_data: dict, out_dir: str):
    """绘制各算法的收敛曲线（fitness vs epoch）"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, history in conv_data.items():
        st = _style(m)
        epochs = range(1, len(history) + 1)
        ax.plot(epochs, history, label=st['label'],
                color=st['color'], linestyle=st['linestyle'], linewidth=st['lw'])
    ax.set_xlabel('迭代次数 (Epoch)')
    ax.set_ylabel('目标函数值 (Fitness)')
    ax.set_title('优化收敛曲线对比')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'convergence.png'), dpi=150)
    plt.close()


# ── Chapter 4 可视化 ──────────────────────────────────────────────
def _ch4_bar(all_results, methods, scenarios, metric, ylabel, title,
              filename, out_dir, scale=1.0):
    x  = np.arange(len(scenarios)); w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, m in enumerate(methods):
        ys = [np.mean([r[metric] for r in all_results[sc][m]])*scale
              for sc in scenarios]
        st = _style(m)
        bars = ax.bar(x + i*w - 0.4 + w/2, ys, width=w,
                       label=st['label'], color=st['color'])
        for bar, y in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{y:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(scenarios)
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=150)
    plt.close()


def plot_ch4_success_rate(all_results, methods, scenarios, out_dir):
    _ch4_bar(all_results, methods, scenarios, 'success_rate',
             '调度成功率', '动态调度成功率对比', 'ch4_success_rate.png', out_dir)


def plot_ch4_e2e(all_results, methods, scenarios, out_dir):
    _ch4_bar(all_results, methods, scenarios, 'e2e_delay_us',
             '端到端时延 (μs)', '平均E2E时延对比', 'ch4_e2e_delay.png', out_dir)


def plot_ch4_recovery(all_results, methods, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    names = [_style(m)['label'] for m in methods]
    vals  = [np.mean([r['recovery_us'] for r in all_results['failure'][m]])
             for m in methods]
    colors= [_style(m)['color'] for m in methods]
    bars = ax.bar(names, vals, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                f'{v:.0f}μs', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('故障恢复时延 (μs)')
    ax.set_title('链路故障场景恢复时延对比')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ch4_recovery.png'), dpi=150)
    plt.close()


def plot_ch4_inference(all_results, methods, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    names = [_style(m)['label'] for m in methods]
    vals  = []
    for m in methods:
        all_inf = []
        for sc in ['burst', 'failure']:
            all_inf += [r['inference_us'] for r in all_results[sc][m]]
        vals.append(np.mean(all_inf))
    colors = [_style(m)['color'] for m in methods]
    bars = ax.bar(names, vals, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                f'{v:.1f}μs', ha='center', va='bottom', fontsize=8)
    ax.set_ylabel('推理时延 (μs)')
    ax.set_title('在线推理时延对比（越低越好）')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'ch4_inference.png'), dpi=150)
    plt.close()
