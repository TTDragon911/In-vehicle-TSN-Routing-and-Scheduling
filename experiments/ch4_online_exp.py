"""
Chapter 4实验：DA-MPPO在线动态调度

实验流程（对应论文第四章4.4节实验验证）：
  1. 加载初始静态流集 + 构建初始时隙状态（模拟Chapter 3调度后的网络状态）
  2. 离线预训练所有算法（DA-MPPO/PPO/GAT-PPO/Q-TAS/IPSO）
  3. 在两种场景下测试：
     - 突发流场景（burst）: 50%TT + 50%BE，无故障
     - 故障场景（failure）: 80%链路故障 + 15%TT + 5%BE
  4. 评估指标：调度成功率、E2E时延、故障恢复时延、推理时延

运行方式：
  cd Code/Routing_Scheduling
  python experiments/ch4_online_exp.py
"""

import sys, os, copy, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from network.topology import build_invehicle_topology, get_end_systems, mark_link_failed
from scheduling.online.slot_matrix import SlotMatrix, build_initial_slot_matrix
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.online.algorithms import ALGORITHM_REGISTRY, PROPOSED_ALGORITHM
from data.data_generator import load_or_generate_flows
from network.flow_model import generate_burst_tt_flow, generate_burst_be_flow
from utils.visualization import (plot_ch4_success_rate, plot_ch4_e2e,
                                  plot_ch4_recovery, plot_ch4_inference)
from config import (CH4_N_TRAIN_EPOCHS, CH4_STEPS_PER_EPOCH,
                    CH4_N_STATIC_FLOWS, CH4_N_TEST_EVENTS, CH4_N_RUNS)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ch4')
os.makedirs(RESULTS_DIR, exist_ok=True)

METHODS   = list(ALGORITHM_REGISTRY.keys())
SCENARIOS = ['burst', 'failure']

EVENT_TT   = 'burst_tt'
EVENT_BE   = 'burst_be'
EVENT_FAIL = 'link_failure'


# ── 动态事件生成 ─────────────────────────────────────────────────
class EventGenerator:
    def __init__(self, prob_tt=0.5, prob_be=0.5, prob_fail=0.0, seed=42):
        self.probs = [prob_tt, prob_be, prob_fail]
        self.rng   = np.random.default_rng(seed)
        self._cnt  = 20000   # 动态流ID从20000起，避免与静态流冲突

    def next_event(self, G, end_systems):
        choice = self.rng.choice([EVENT_TT, EVENT_BE, EVENT_FAIL], p=self.probs)
        if choice == EVENT_TT:
            flow = generate_burst_tt_flow(self._cnt, end_systems, self.rng)
            self._cnt += 1
            return {'type': EVENT_TT, 'flows': [flow], 'failed_edge': None}
        elif choice == EVENT_BE:
            flow = generate_burst_be_flow(self._cnt, end_systems, self.rng)
            self._cnt += 1
            return {'type': EVENT_BE, 'flows': [flow], 'failed_edge': None}
        else:
            edge = self._pick_backbone_link(G)
            return {'type': EVENT_FAIL, 'flows': [], 'failed_edge': edge}

    def _pick_backbone_link(self, G):
        edges = [(u, v) for u, v, d in G.edges(data=True)
                 if not d.get('failed', False)
                 and G.nodes[u].get('type') in ('VCC', 'ZCU', 'Switch')
                 and G.nodes[v].get('type') in ('VCC', 'ZCU', 'Switch')]
        if not edges:
            return None
        idx = self.rng.integers(0, len(edges))
        return edges[idx]


# ── 生成测试场景 ─────────────────────────────────────────────────
def _make_scenario(scenario_type: str, n_events: int, seed: int,
                   G_base, static_flows: list) -> dict:
    rng = np.random.default_rng(seed)
    G   = copy.deepcopy(G_base)
    es  = get_end_systems(G)
    init_sm, init_sched = build_initial_slot_matrix(static_flows, G)
    dep_mat = generate_dep_matrix(static_flows, seed=int(seed))
    fi      = {f['flow_id']: i for i, f in enumerate(static_flows)}

    if scenario_type == 'burst':
        gen = EventGenerator(prob_tt=0.5, prob_be=0.5, prob_fail=0.0, seed=int(seed))
    else:
        gen = EventGenerator(prob_tt=0.15, prob_be=0.05, prob_fail=0.80, seed=int(seed))

    events = [gen.next_event(G, es) for _ in range(n_events)]
    type_cnt = {}
    for ev in events:
        type_cnt[ev['type']] = type_cnt.get(ev['type'], 0) + 1
    print(f"    事件分布: {type_cnt}")

    return dict(G=G, static_flows=static_flows, init_sm=init_sm,
                init_sched=init_sched, dep_mat=dep_mat, fi=fi, events=events)


# ── 单方法运行 ────────────────────────────────────────────────────
def _get_affected_flows(failed_edge, scheduled_info, all_flows):
    if failed_edge is None:
        return []
    u, v = failed_edge
    affected = []
    for fid, info in scheduled_info.items():
        path = info.get('path', [])
        for i in range(len(path) - 1):
            if (path[i] == u and path[i+1] == v) or \
               (path[i] == v and path[i+1] == u):
                f = all_flows.get(fid)
                if f:
                    affected.append(f)
                break
    return affected


def run_method(method_name: str, method_obj, scenario: dict) -> dict:
    method_obj.G = copy.deepcopy(scenario['G'])
    slot    = scenario['init_sm'].copy()
    sched   = dict(scenario['init_sched'])
    dep_mat = scenario['dep_mat']
    fi      = scenario['fi']
    all_flows = {f['flow_id']: f for f in scenario['static_flows']}

    succ_list = []; e2e_list = []; rec_list = []; inf_list = []

    for ev in scenario['events']:
        target_flows = list(ev.get('flows', []))
        failed_edge  = ev.get('failed_edge')
        for f in target_flows:
            all_flows[f['flow_id']] = f

        if ev['type'] == EVENT_FAIL and not target_flows:
            target_flows = _get_affected_flows(failed_edge, sched, all_flows)

        if not target_flows and failed_edge is None:
            continue

        t0 = time.time()
        if method_name == 'IPSO':
            results = method_obj.online_inference(
                target_flows, dep_mat, fi, slot, sched, failed_edge)
        else:
            results = method_obj.online_inference(
                target_flows, dep_mat, fi, slot, sched, failed_edge)
        elapsed_us = (time.time() - t0) * 1e6

        if not results:
            continue

        n_ok  = sum(1 for r in results.values() if r['success'])
        succ_list.append(n_ok / max(len(results), 1))
        delays = [r['e2e_us'] for r in results.values() if r['success'] and r.get('e2e_us')]
        if delays:
            e2e_list.append(float(np.mean(delays)))
        infs = [r['inference_us'] for r in results.values() if r.get('inference_us')]
        if infs:
            inf_list.append(float(np.mean(infs)))
        if failed_edge is not None:
            rec_list.append(elapsed_us)

    return {
        'success_rate':     float(np.mean(succ_list))  if succ_list else 0.0,
        'e2e_delay_us':     float(np.mean(e2e_list))   if e2e_list  else 0.0,
        'recovery_us':      float(np.mean(rec_list))   if rec_list  else 0.0,
        'inference_us':     float(np.mean(inf_list))   if inf_list  else 0.0,
        'n_events_handled': len(succ_list),
        'success_rate_list': succ_list,
    }


# ── 训练所有方法 ─────────────────────────────────────────────────
def train_all_methods(G_base, static_flows: list, dep_matrix,
                       seed: int = 42) -> dict:
    print("="*60)
    print("离线训练阶段")
    print("="*60)
    methods_dict = {}
    for method_name, cls in ALGORITHM_REGISTRY.items():
        obj = cls(seed=seed)
        obj.G = copy.deepcopy(G_base)
        print(f"\n  [{method_name}] 训练中...")
        obj.train(
            n_epochs=CH4_N_TRAIN_EPOCHS,
            steps_per_epoch=CH4_STEPS_PER_EPOCH,
            static_flows=static_flows,
            dep_matrix=dep_matrix,
        )
        methods_dict[method_name] = obj
    return methods_dict


# ── 实验主循环 ────────────────────────────────────────────────────
def run_experiments(methods_dict: dict, G_base, static_flows: list) -> dict:
    print("\n" + "="*60)
    print("实验阶段")
    print(f"静态流: {CH4_N_STATIC_FLOWS}条 | 动态事件: {CH4_N_TEST_EVENTS}个 | 重复: {CH4_N_RUNS}次")
    print("="*60)

    all_results = {sc: {m: [] for m in METHODS} for sc in SCENARIOS}

    for run in range(CH4_N_RUNS):
        seed = 1000 + run * 37
        print(f"\n── Run {run+1}/{CH4_N_RUNS} (seed={seed}) ──")
        for scenario_type in SCENARIOS:
            print(f"  场景: {scenario_type}")
            scenario = _make_scenario(scenario_type, CH4_N_TEST_EVENTS, seed,
                                       G_base, static_flows)
            for m_name in METHODS:
                res = run_method(m_name, methods_dict[m_name], scenario)
                all_results[scenario_type][m_name].append(res)
                print(f"    {m_name:<10} SR={res['success_rate']:.3f} "
                      f"E2E={res['e2e_delay_us']:.1f}μs "
                      f"Rec={res['recovery_us']:.0f}μs "
                      f"Inf={res['inference_us']:.1f}μs")

    return all_results


# ── 结果保存 ─────────────────────────────────────────────────────
def save_results(all_results: dict) -> None:
    print("\n保存结果...")
    for sc in SCENARIOS:
        for metric, col in [('success_rate', 'Mean'), ('e2e_delay_us', 'Mean_us')]:
            rows = {'Method': [], col: [], f'{col[:-1]}Std' if 'Mean' in col else 'Std': []}
            for m in METHODS:
                vals = [r[metric] for r in all_results[sc][m]]
                rows['Method'].append(m)
                rows[col].append(round(float(np.mean(vals)), 4))
                key = f'{col[:-1]}Std' if 'Mean' in col else 'Std'
                rows[key].append(round(float(np.std(vals)), 4))
            pd.DataFrame(rows).to_csv(
                os.path.join(RESULTS_DIR, f'{sc}_{metric}.csv'), index=False)

    # 故障恢复时延
    rec = {'Method': [], 'Mean_us': [], 'Std_us': []}
    for m in METHODS:
        vals = [r['recovery_us'] for r in all_results['failure'][m]]
        rec['Method'].append(m)
        rec['Mean_us'].append(round(float(np.mean(vals)), 1))
        rec['Std_us'].append(round(float(np.std(vals)), 1))
    pd.DataFrame(rec).to_csv(os.path.join(RESULTS_DIR, 'failure_recovery.csv'), index=False)

    # 推理时延
    inf_r = {'Method': [], 'Mean_us': [], 'Std_us': []}
    for m in METHODS:
        vals = []
        for sc in SCENARIOS:
            vals += [r['inference_us'] for r in all_results[sc][m]]
        inf_r['Method'].append(m)
        inf_r['Mean_us'].append(round(float(np.mean(vals)), 1))
        inf_r['Std_us'].append(round(float(np.std(vals)), 1))
    pd.DataFrame(inf_r).to_csv(os.path.join(RESULTS_DIR, 'inference_latency.csv'), index=False)

    # 逐run箱线图数据
    for sc in SCENARIOS:
        rows = []
        for m in METHODS:
            for i, r in enumerate(all_results[sc][m]):
                rows.append({'method': m, 'run': i+1,
                             'success_rate': r['success_rate'],
                             'e2e_delay_us': r['e2e_delay_us'],
                             'recovery_us': r['recovery_us'],
                             'inference_us': r['inference_us']})
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, f'{sc}_detail.csv'), index=False)

    # 可视化
    try:
        plot_ch4_success_rate(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_e2e(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_recovery(all_results, METHODS, RESULTS_DIR)
        plot_ch4_inference(all_results, METHODS, RESULTS_DIR)
        print("  可视化图表已生成")
    except Exception as e:
        print(f"  [WARNING] 可视化失败: {e}")

    # 汇总输出
    print("\n" + "="*60)
    print("实验结果汇总")
    print("="*60)
    for sc in SCENARIOS:
        print(f"\n场景: {sc}")
        print(f"{'算法':<12}{'成功率':>8}{'E2E(μs)':>10}{'恢复(μs)':>12}{'推理(μs)':>12}")
        print("-"*48)
        for m in METHODS:
            runs = all_results[sc][m]
            mark = " ◀" if m == PROPOSED_ALGORITHM else ""
            print(f"{m:<12}"
                  f"{np.mean([r['success_rate']  for r in runs]):>8.3f}"
                  f"{np.mean([r['e2e_delay_us']  for r in runs]):>10.1f}"
                  f"{np.mean([r['recovery_us']   for r in runs]):>12.0f}"
                  f"{np.mean([r['inference_us']  for r in runs]):>12.1f}"
                  f"{mark}")


if __name__ == '__main__':
    print("加载拓扑和静态流集...")
    G_base       = build_invehicle_topology()
    static_flows = load_or_generate_flows(G_base, n=CH4_N_STATIC_FLOWS, seed=42)
    dep_matrix   = generate_dep_matrix(static_flows, seed=42)
    print(f"拓扑: {G_base.number_of_nodes()}节点 | 静态流: {len(static_flows)}条")

    methods_dict = train_all_methods(G_base, static_flows, dep_matrix, seed=42)
    all_results  = run_experiments(methods_dict, G_base, static_flows)
    save_results(all_results)
