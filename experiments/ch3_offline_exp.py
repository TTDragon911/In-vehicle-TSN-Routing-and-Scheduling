"""
Chapter 3实验：基于RACFP的TT流离线GCL调度

实验流程（对应论文第三章3.4节实验验证）：
  1. 生成不同规模流集（50/100/150/200/250条）
  2. 运行RACFP链流划分 + DEP矩阵生成
  3. 用IPSO（提出算法）和PSO/GSKA/IGWO（对比算法）求解GCL优化问题
  4. 评估：调度成功率、平均E2E时延、目标函数值、运行时间、收敛曲线

运行方式：
  cd Code/Routing_Scheduling
  python experiments/ch3_offline_exp.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import time
import json

from network.topology import build_invehicle_topology, get_end_systems
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.offline.racfp import RACFP
from scheduling.offline.gcl_optimizer import (
    make_objective_function, generate_gcl,
    calculate_success_rate, calculate_average_delay, compute_lcm
)
from scheduling.offline.algorithms import ALGORITHM_REGISTRY, PROPOSED_ALGORITHM
from data.data_generator import generate_flowset_csv, generate_topology_csv
from utils.visualization import (plot_success_rate, plot_average_delay,
                                  plot_runtime, plot_convergence, plot_objective)
from config import (CH3_FLOW_SIZES, CH3_N_REPEAT, OFFLINE_BANDWIDTH_BPS,
                    IPSO_PARAMS, PSO_PARAMS, GSKA_PARAMS, IGWO_PARAMS)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ch3')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── 算法列表（顺序决定图例顺序）────────────────────────────────
METHODS = list(ALGORITHM_REGISTRY.keys())   # ['IPSO', 'PSO', 'GSKA', 'IGWO']


def _load_flows(n: int, seed: int) -> tuple:
    """加载或生成n条流的数据，返回(flows_df, relationship_matrix)"""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             'data', 'generated', f'{n}flows')
    csv_path = os.path.join(data_dir, '1_flowset.csv')
    if not os.path.exists(csv_path):
        print(f"  生成{n}flows数据集...")
        generate_flowset_csv(n, data_dir, seed=seed)

    flows_df = pd.read_csv(csv_path)
    if 'flow_id' not in flows_df.columns:
        flows_df.insert(0, 'flow_id', range(len(flows_df)))

    rel_mat = generate_dep_matrix(flows_df, seed=seed)
    return flows_df, rel_mat


def run_single_scale(n: int, seed: int = 42) -> dict:
    """
    单规模实验：对n条流运行所有算法，返回各算法指标。
    """
    print(f"\n{'='*50}")
    print(f"流规模 N={n} (seed={seed})")
    print('='*50)

    flows_df, rel_mat = _load_flows(n, seed)

    # RACFP划分
    racfp = RACFP()
    racfp_result = racfp.run(flows_df, rel_mat)
    print(f"  RACFP: {racfp_result['n_chains']}个链流组, "
          f"{racfp_result['n_unrelated']}条孤立流")

    # 构建调度索引
    flow_index = {row['flow_id']: idx for idx, row in flows_df.iterrows()}

    # 计算超周期（LCM）
    periods = [int(p) for p in flows_df['period'].unique()]
    lcm_ms  = float(compute_lcm(periods))
    print(f"  超周期 LCM = {lcm_ms} ms")

    # 构建mealpy变量空间（每条流的发送偏移∈[0, period]）
    try:
        mealpy_path = os.path.normpath(os.path.join(
            os.path.dirname(__file__), '..', '..', 'run', 'mealpy-3.0.1'))
        sys.path.insert(0, mealpy_path)
        from mealpy.utils.problem import Problem
        from mealpy.utils.space import FloatVar
    except ImportError:
        print("[ERROR] 请确保mealpy库路径正确，参考config.py中的路径设置")
        return {}

    obj_fn = make_objective_function(
        flows_df, rel_mat, flow_index, lcm_ms, OFFLINE_BANDWIDTH_BPS)

    bounds = [FloatVar(lb=0.0, ub=float(row['period']))
              for _, row in flows_df.iterrows()]
    problem = Problem(obj_func=obj_fn, bounds=bounds, minmax='min')

    results = {}
    for method_name in METHODS:
        print(f"\n  [{method_name}] 开始求解...")
        scheduler = ALGORITHM_REGISTRY[method_name]()
        sol, fitness, runtime = scheduler.solve(problem)

        gcl, _ = generate_gcl(sol, flows_df, flow_index,
                               OFFLINE_BANDWIDTH_BPS, lcm_ms)
        sr      = calculate_success_rate(gcl, len(flows_df))
        avg_del = calculate_average_delay(sol, flows_df, flow_index, gcl,
                                          OFFLINE_BANDWIDTH_BPS)
        history = scheduler.get_fitness_history()

        print(f"    成功率={sr:.3f} | 平均时延={avg_del:.4f}ms | "
              f"目标值={fitness:.6f} | 运行={runtime:.1f}s")

        results[method_name] = {
            'success_rate': sr,
            'avg_delay_ms': avg_del,
            'fitness':      fitness,
            'runtime_s':    runtime,
            'history':      history,
            'n_scheduled':  len({e['flow_id'] for e in gcl}),
        }

    return results


def run_all_scales(repeat: int = CH3_N_REPEAT) -> dict:
    """
    对所有流规模运行完整实验（含多次重复取均值）。
    """
    all_results = {n: {m: [] for m in METHODS} for n in CH3_FLOW_SIZES}

    for run in range(repeat):
        seed = 42 + run * 13
        print(f"\n{'#'*60}")
        print(f"# 重复 {run+1}/{repeat}  seed={seed}")
        print('#'*60)
        for n in CH3_FLOW_SIZES:
            scale_res = run_single_scale(n, seed=seed)
            for m in METHODS:
                if m in scale_res:
                    all_results[n][m].append(scale_res[m])

    return all_results


def save_and_plot(all_results: dict) -> None:
    """保存实验结果CSV并生成对比图"""
    print("\n\n保存实验结果...")

    for metric, col in [('success_rate', '成功率'), ('avg_delay_ms', '平均时延(ms)'),
                         ('fitness', '目标函数值'), ('runtime_s', '运行时间(s)')]:
        rows = []
        for n in CH3_FLOW_SIZES:
            row = {'n_flows': n}
            for m in METHODS:
                vals = [r[metric] for r in all_results[n][m] if metric in r]
                row[f'{m}_mean'] = round(np.mean(vals), 4) if vals else 0.0
                row[f'{m}_std']  = round(np.std(vals),  4) if vals else 0.0
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(RESULTS_DIR, f'{metric}.csv'), index=False)
        print(f"  {metric}.csv 已保存")

    # 收敛曲线（取150flows的最后一次运行）
    conv_data = {}
    for m in METHODS:
        runs = all_results.get(150, {}).get(m, [])
        if runs and runs[-1].get('history'):
            conv_data[m] = runs[-1]['history']

    # 调用可视化
    try:
        plot_success_rate(all_results, METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_average_delay(all_results, METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        plot_runtime(all_results, METHODS, CH3_FLOW_SIZES, RESULTS_DIR)
        if conv_data:
            plot_convergence(conv_data, RESULTS_DIR)
        print("  可视化图表已生成")
    except Exception as e:
        print(f"  [WARNING] 可视化失败：{e}")

    # 输出汇总表
    print("\n" + "="*60)
    print("实验结果汇总（N=150流）")
    print("="*60)
    print(f"{'算法':<10}{'成功率':>8}{'时延(ms)':>12}{'目标值':>12}{'时间(s)':>10}")
    print("-"*46)
    for m in METHODS:
        runs = all_results.get(150, {}).get(m, [])
        if not runs:
            continue
        sr  = np.mean([r['success_rate'] for r in runs])
        dl  = np.mean([r['avg_delay_ms'] for r in runs])
        fit = np.mean([r['fitness']      for r in runs])
        rt  = np.mean([r['runtime_s']    for r in runs])
        mark = " ◀ 提出" if m == PROPOSED_ALGORITHM else ""
        print(f"{m:<10}{sr:>8.3f}{dl:>12.4f}{fit:>12.6f}{rt:>10.1f}{mark}")


if __name__ == '__main__':
    all_results = run_all_scales(repeat=CH3_N_REPEAT)
    save_and_plot(all_results)
