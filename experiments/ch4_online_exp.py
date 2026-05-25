"""
Chapter 4实验：DA-MPPO在线动态调度

实验流程（对应论文第四章4.4节实验验证）：
  1. 加载初始静态流集 + 构建初始时隙状态
  2. 离线预训练所有算法
  3. 在两种场景下测试：
     - 突发流场景（burst）: 50%TT + 50%BE，无故障
     - 故障场景（failure）: 80%链路故障 + 15%TT + 5%BE
  4. 评估指标：调度成功率、E2E时延、时延抖动、带宽利用率、
              故障恢复时延、推理时延、截止时间违反率

运行方式：
  cd Code/Routing_Scheduling
  python experiments/ch4_online_exp.py

每次实验结果保存在 experiments/results/ch4/<YYYY_MM_DD_HH_MM>/ 子目录。
"""

import sys, os, copy, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime

from network.topology import build_invehicle_topology, get_end_systems, mark_link_failed
from scheduling.online.slot_matrix import SlotMatrix, build_initial_slot_matrix
from scheduling.offline.dep_matrix import generate_dep_matrix
from scheduling.online.algorithms import ALGORITHM_REGISTRY, PROPOSED_ALGORITHM
from data.data_generator import load_or_generate_flows
from network.flow_model import generate_burst_tt_flow, generate_burst_be_flow
from utils.visualization import (plot_ch4_success_rate, plot_ch4_e2e,
                                  plot_ch4_recovery, plot_ch4_inference,
                                  plot_ch4_jitter, plot_ch4_bw_util,
                                  plot_ch4_deadline_viol, plot_training_curve,
                                  plot_radar_ch4)
from config import (CH4_N_TRAIN_EPOCHS, CH4_STEPS_PER_EPOCH,
                    CH4_N_STATIC_FLOWS, CH4_N_TEST_EVENTS, CH4_N_RUNS,
                    BW_BACKBONE_BPS, ETH_OVERHEAD_BYTES,
                    CH4_DYNAMIC_TT_RATIO, CH4_DYNAMIC_BE_RATIO)

_TIMESTAMP  = datetime.now().strftime('%Y_%m_%d_%H_%M')
_BASE_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ch4')
RESULTS_DIR = os.path.join(_BASE_DIR, _TIMESTAMP)
os.makedirs(RESULTS_DIR, exist_ok=True)

METHODS   = list(ALGORITHM_REGISTRY.keys())
SCENARIOS = ['burst', 'failure']

EVENT_TT   = 'burst_tt'
EVENT_BE   = 'burst_be'
EVENT_FAIL = 'link_failure'
EVENT_DEGRADED_BE = 'degraded_be_from_ch3'


def load_ch3_initial_state(path: str, G_base):
    """
    读取第三章导出的 S0/L0/失败降级流。

    返回值分三部分：
    - static_flows: 第三章已成功调度的流，作为第四章正常运行初始背景流。
    - degraded_flows: 第三章调度失败后降级为 BE 的流，作为第四章低优先级 backlog。
    - slot/schedule: 直接由第三章 GCL 转成的链路占用状态，避免第四章重新近似分配。
    """
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    scheduled_ids = set(payload.get('scheduled_flow_ids', []))
    degraded_ids = set(payload.get('degraded_be_flow_ids', []))
    all_flows = payload.get('flows', [])

    static_flows = [f for f in all_flows if f['flow_id'] in scheduled_ids]
    degraded_flows = [f for f in all_flows if f['flow_id'] in degraded_ids]

    slot = SlotMatrix()
    sched = {}
    for entry in payload.get('gcl', []):
        edge = (int(entry['start_segment']), int(entry['end_segment']))
        start_us = float(entry['start_time_ms']) * 1000.0
        end_us = float(entry['end_time_ms']) * 1000.0
        fid = int(entry['flow_id'])
        slot.allocate(edge, start_us, end_us, flow_id=fid)
        info = sched.setdefault(fid, {'path': [], 'records': [], 'start_us': start_us, 'end_us': end_us})
        info['records'].append((edge, start_us, end_us))
        info['start_us'] = min(info['start_us'], start_us)
        info['end_us'] = max(info['end_us'], end_us)

    by_id = {f['flow_id']: f for f in static_flows}
    for fid, info in sched.items():
        if fid in by_id:
            info['path'] = by_id[fid].get('path', [])

    dep_matrix = np.array(payload.get('dep_matrix', []), dtype=int)
    if dep_matrix.size == 0:
        dep_matrix = generate_dep_matrix(static_flows, seed=42)

    print(f"[Ch4Init] 读取第三章初始状态: scheduled={len(static_flows)}, degraded_BE={len(degraded_flows)}")
    return static_flows, degraded_flows, dep_matrix, slot, sched


# ── 动态事件生成 ─────────────────────────────────────────────────
class EventGenerator:
    def __init__(self, prob_tt=CH4_DYNAMIC_TT_RATIO, prob_be=CH4_DYNAMIC_BE_RATIO, prob_fail=0.0, seed=42):
        self.probs = [prob_tt, prob_be, prob_fail]
        self.rng   = np.random.default_rng(seed)
        self._cnt  = 20000
        self._event_idx = 0

    def next_event(self, G, end_systems):
        if self.probs[2] == 0 and abs(self.probs[0] - 0.7) < 1e-9 and abs(self.probs[1] - 0.3) < 1e-9:
            choice = EVENT_TT if (self._event_idx % 10) < 7 else EVENT_BE
            self._event_idx += 1
        else:
            choice = self.rng.choice([EVENT_TT, EVENT_BE, EVENT_FAIL], p=self.probs)
        if choice == EVENT_TT:
            flow = generate_burst_tt_flow(self._cnt, end_systems, self.rng, graph=G)
            self._cnt += 1
            return {'type': EVENT_TT, 'flows': [flow], 'failed_edge': None}
        elif choice == EVENT_BE:
            flow = generate_burst_be_flow(self._cnt, end_systems, self.rng, graph=G)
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
        return edges[int(self.rng.integers(0, len(edges)))]


def expand_dep_matrix_for_dynamic_flow(dep_matrix, flow_index, dynamic_flow, existing_flows):
    """
    动态 TT 流到达后扩展 DEP 矩阵。
    这里按论文依赖语义做增量更新：
      - 同目的节点：建立协作依赖；
      - 已有流 dst == 新流 src：已有流先完成，新流再发送；
      - 新流 dst == 已有流 src：新流先完成，已有流再发送。
    """
    old_n = dep_matrix.shape[0] if dep_matrix is not None and dep_matrix.size else len(flow_index)
    new_n = old_n + 1
    updated = np.zeros((new_n, new_n), dtype=int)
    if dep_matrix is not None and dep_matrix.size:
        updated[:old_n, :old_n] = dep_matrix[:old_n, :old_n]

    new_index = dict(flow_index)
    dyn_idx = old_n
    new_index[dynamic_flow["flow_id"]] = dyn_idx

    for flow in existing_flows:
        fid = flow["flow_id"]
        if fid not in new_index or fid == dynamic_flow["flow_id"]:
            continue
        idx = new_index[fid]
        if flow.get("dst") == dynamic_flow.get("dst"):
            updated[dyn_idx, idx] = 2
            updated[idx, dyn_idx] = 2
        elif flow.get("dst") == dynamic_flow.get("src"):
            updated[idx, dyn_idx] = 1
            updated[dyn_idx, idx] = -1
        elif dynamic_flow.get("dst") == flow.get("src"):
            updated[dyn_idx, idx] = 1
            updated[idx, dyn_idx] = -1

    return updated, new_index


# ── 场景构建 ─────────────────────────────────────────────────────
def _make_scenario(scenario_type: str, n_events: int, seed: int,
                   G_base, static_flows: list, degraded_flows: list = None,
                   initial_slot=None, initial_sched=None) -> dict:
    G   = copy.deepcopy(G_base)
    es  = get_end_systems(G)
    if initial_slot is None or initial_sched is None:
        init_sm, init_sched = build_initial_slot_matrix(static_flows, G)
    else:
        init_sm, init_sched = initial_slot.copy(), dict(initial_sched)
    dep_mat = generate_dep_matrix(static_flows, seed=int(seed))
    fi      = {f['flow_id']: i for i, f in enumerate(static_flows)}

    prob = (
        (CH4_DYNAMIC_TT_RATIO, CH4_DYNAMIC_BE_RATIO, 0.0)
        if scenario_type == 'burst'
        else (0.49, 0.21, 0.30)
    )
    gen    = EventGenerator(*prob, seed=int(seed))
    events = [gen.next_event(G, es) for _ in range(n_events)]
    for flow in degraded_flows or []:
        # 动态事件优先，因此第三章失败降级流追加在本轮动态事件之后处理。
        events.append({'type': EVENT_DEGRADED_BE, 'flows': [flow], 'failed_edge': None})

    type_cnt = {}
    for ev in events:
        type_cnt[ev['type']] = type_cnt.get(ev['type'], 0) + 1
    print(f"    事件分布: {type_cnt}")

    return dict(G=G, static_flows=static_flows, init_sm=init_sm,
                init_sched=init_sched, dep_mat=dep_mat, fi=fi, events=events)


# ── 受影响流查询 ─────────────────────────────────────────────────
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


def _calc_bw_util_online(succ_list, e2e_list, n_events):
    """在线场景带宽利用率近似：成功调度流数 / 总事件数"""
    if not succ_list:
        return 0.0
    return float(np.mean(succ_list))


# ── 单方法运行 ────────────────────────────────────────────────────
def run_method(method_name: str, method_obj, scenario: dict) -> dict:
    method_obj.G = copy.deepcopy(scenario['G'])
    slot    = scenario['init_sm'].copy()
    sched   = dict(scenario['init_sched'])
    dep_mat = scenario['dep_mat']
    fi      = scenario['fi']
    all_flows = {f['flow_id']: f for f in scenario['static_flows']}

    succ_list = []; e2e_list = []; rec_list = []; inf_list = []
    viol_list = []

    for ev in scenario['events']:
        target_flows = list(ev.get('flows', []))
        failed_edge  = ev.get('failed_edge')
        for f in target_flows:
            # New burst flows are inserted as online arrivals. They should not
            # inherit hard collaboration/sequence constraints from every static
            # flow with the same endpoint; otherwise DA-Mask can eliminate the
            # entire action space for independent arrivals. Existing static
            # flows affected by failures keep their original DEP constraints.
            all_flows[f['flow_id']] = f

        if ev['type'] == EVENT_FAIL and not target_flows:
            target_flows = _get_affected_flows(failed_edge, sched, all_flows)

        if not target_flows and failed_edge is None:
            continue

        released_for_failure = []
        if failed_edge is not None:
            from network.topology import restore_link
            released_for_failure = [f['flow_id'] for f in target_flows]
            slot.release_all_flows(released_for_failure)
            for fid in released_for_failure:
                sched.pop(fid, None)

        t0      = time.time()
        results = method_obj.online_inference(
            target_flows, dep_mat, fi, slot, sched, failed_edge)
        elapsed_us = (time.time() - t0) * 1e6

        if failed_edge is not None:
            restore_link(method_obj.G, *failed_edge)

        if not results:
            continue

        n_ok   = sum(1 for r in results.values() if r['success'])
        succ_list.append(n_ok / max(len(results), 1))

        delays = [r['e2e_us'] for r in results.values() if r['success'] and r.get('e2e_us')]
        if delays:
            e2e_list.append(float(np.mean(delays)))

        infs = [r['inference_us'] for r in results.values() if r.get('inference_us')]
        if infs:
            inf_list.append(float(np.mean(infs)))

        if failed_edge is not None:
            rec_list.append(elapsed_us / max(len(results), 1))

        # 截止时间违反率
        n_viol = 0
        for f in target_flows:
            r = results.get(f['flow_id'])
            if r and r['success'] and r.get('e2e_us'):
                dl = f.get('deadline_us') or float('inf')
                if r['e2e_us'] > dl:
                    n_viol += 1
        if target_flows:
            viol_list.append(n_viol / len(target_flows))

    jitter_us = float(np.std(e2e_list)) if len(e2e_list) > 1 else 0.0

    return {
        'success_rate':     float(np.mean(succ_list))  if succ_list else 0.0,
        'e2e_delay_us':     float(np.mean(e2e_list))   if e2e_list  else 0.0,
        'jitter_us':        jitter_us,
        'bw_util':          float(np.mean(succ_list))  if succ_list else 0.0,
        'deadline_viol':    float(np.mean(viol_list))  if viol_list else 0.0,
        'recovery_us':      float(np.mean(rec_list))   if rec_list  else 0.0,
        'inference_us':     float(np.mean(inf_list))   if inf_list  else 0.0,
        'n_events_handled': len(succ_list),
        'success_rate_list': succ_list,
        'e2e_list':          e2e_list,
    }


# ── 训练所有方法 ─────────────────────────────────────────────────
def train_all_methods(G_base, static_flows: list, dep_matrix,
                       seed: int = 42) -> dict:
    print("="*60)
    print("离线训练阶段")
    print("="*60)
    training_curves = {}
    methods_dict    = {}

    for method_name, cls in ALGORITHM_REGISTRY.items():
        obj = cls(seed=seed)
        obj.G = copy.deepcopy(G_base)
        print(f"\n  [{method_name}] 训练中...")
        history = obj.train(
            n_epochs=CH4_N_TRAIN_EPOCHS,
            steps_per_epoch=CH4_STEPS_PER_EPOCH,
            static_flows=static_flows,
            dep_matrix=dep_matrix,
        )
        methods_dict[method_name]    = obj
        if history is not None:
            training_curves[method_name] = history

    # 保存训练曲线
    if training_curves:
        max_ep = max(len(h) for h in training_curves.values())
        rows   = []
        for ep in range(max_ep):
            row = {'epoch': ep + 1}
            for m, h in training_curves.items():
                row[m] = h[ep] if ep < len(h) else None
            rows.append(row)
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, 'training_curves.csv'), index=False)
        try:
            plot_training_curve(training_curves, RESULTS_DIR)
        except Exception as e:
            print(f"  [WARNING] 训练曲线绘图失败: {e}")

    return methods_dict


# ── 实验主循环 ────────────────────────────────────────────────────
def run_experiments(methods_dict: dict, G_base, static_flows: list,
                    degraded_flows: list = None, initial_slot=None,
                    initial_sched=None) -> dict:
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
            scenario = _make_scenario(
                scenario_type,
                CH4_N_TEST_EVENTS,
                seed,
                G_base,
                static_flows,
                degraded_flows=degraded_flows,
                initial_slot=initial_slot,
                initial_sched=initial_sched,
            )
            for m_name in METHODS:
                res = run_method(m_name, methods_dict[m_name], scenario)
                all_results[scenario_type][m_name].append(res)
                print(f"    {m_name:<10} SR={res['success_rate']:.3f} "
                      f"E2E={res['e2e_delay_us']:.1f}μs "
                      f"抖动={res['jitter_us']:.1f}μs "
                      f"Rec={res['recovery_us']:.0f}μs "
                      f"Inf={res['inference_us']:.1f}μs "
                      f"期限违反={res['deadline_viol']:.3f}")

    return all_results


# ── 结果保存 ─────────────────────────────────────────────────────
def save_results(all_results: dict) -> None:
    print(f"\n保存结果 → {RESULTS_DIR}")

    # ── 各场景各指标均值/标准差 ──────────────────────────────────
    metrics_list = [
        ('success_rate',  'Mean'),
        ('e2e_delay_us',  'Mean_us'),
        ('jitter_us',     'Mean_us'),
        ('bw_util',       'Mean'),
        ('deadline_viol', 'Mean'),
    ]
    for sc in SCENARIOS:
        for metric, col in metrics_list:
            rows = {'Method': [], col: [], 'Std': []}
            for m in METHODS:
                vals = [r[metric] for r in all_results[sc][m]]
                rows['Method'].append(m)
                rows[col].append(round(float(np.mean(vals)), 4))
                rows['Std'].append(round(float(np.std(vals)), 4))
            pd.DataFrame(rows).to_csv(
                os.path.join(RESULTS_DIR, f'{sc}_{metric}.csv'), index=False)

    # ── 故障恢复时延 ─────────────────────────────────────────────
    rec = {'Method': [], 'Mean_us': [], 'Std_us': []}
    for m in METHODS:
        vals = [r['recovery_us'] for r in all_results['failure'][m]]
        rec['Method'].append(m)
        rec['Mean_us'].append(round(float(np.mean(vals)), 1))
        rec['Std_us'].append(round(float(np.std(vals)), 1))
    pd.DataFrame(rec).to_csv(
        os.path.join(RESULTS_DIR, 'failure_recovery.csv'), index=False)

    # ── 推理时延 ─────────────────────────────────────────────────
    inf_r = {'Method': [], 'Mean_us': [], 'Std_us': []}
    for m in METHODS:
        vals = []
        for sc in SCENARIOS:
            vals += [r['inference_us'] for r in all_results[sc][m]]
        inf_r['Method'].append(m)
        inf_r['Mean_us'].append(round(float(np.mean(vals)), 1))
        inf_r['Std_us'].append(round(float(np.std(vals)), 1))
    pd.DataFrame(inf_r).to_csv(
        os.path.join(RESULTS_DIR, 'inference_latency.csv'), index=False)

    # ── 逐run详细数据（供matlab/Origin绘图）────────────────────
    for sc in SCENARIOS:
        rows = []
        for m in METHODS:
            for i, r in enumerate(all_results[sc][m]):
                rows.append({
                    'method': m, 'run': i + 1,
                    'success_rate':  r['success_rate'],
                    'e2e_delay_us':  r['e2e_delay_us'],
                    'jitter_us':     r['jitter_us'],
                    'bw_util':       r['bw_util'],
                    'deadline_viol': r['deadline_viol'],
                    'recovery_us':   r['recovery_us'],
                    'inference_us':  r['inference_us'],
                })
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, f'{sc}_detail.csv'), index=False)

    # E2E逐事件序列（供Origin绘折线图）
    for sc in SCENARIOS:
        for m in METHODS:
            series = []
            for i, r in enumerate(all_results[sc][m]):
                for j, v in enumerate(r.get('e2e_list', [])):
                    series.append({'run': i+1, 'event': j+1, 'e2e_us': v})
            if series:
                pd.DataFrame(series).to_csv(
                    os.path.join(RESULTS_DIR, f'{sc}_{m}_e2e_series.csv'),
                    index=False)

    # 配置快照
    cfg_snap = {
        'timestamp': _TIMESTAMP,
        'n_train_epochs': CH4_N_TRAIN_EPOCHS,
        'steps_per_epoch': CH4_STEPS_PER_EPOCH,
        'n_static_flows': CH4_N_STATIC_FLOWS,
        'n_test_events': CH4_N_TEST_EVENTS,
        'n_runs': CH4_N_RUNS,
        'methods': METHODS,
        'proposed': PROPOSED_ALGORITHM,
    }
    with open(os.path.join(RESULTS_DIR, 'config_snapshot.json'), 'w',
              encoding='utf-8') as f:
        json.dump(cfg_snap, f, ensure_ascii=False, indent=2)

    # ── 可视化 ───────────────────────────────────────────────────
    try:
        plot_ch4_success_rate(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_e2e(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_recovery(all_results, METHODS, RESULTS_DIR)
        plot_ch4_inference(all_results, METHODS, RESULTS_DIR)
        plot_ch4_jitter(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_bw_util(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_deadline_viol(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_radar_ch4(all_results, METHODS, RESULTS_DIR)
        print(f"  可视化图表已保存至 {RESULTS_DIR}")
    except Exception as e:
        print(f"  [WARNING] 可视化失败: {e}")

    # ── 控制台汇总 ───────────────────────────────────────────────
    print("\n" + "="*70)
    print(f"实验结果汇总（时间戳={_TIMESTAMP}）")
    print("="*70)
    for sc in SCENARIOS:
        print(f"\n场景: {sc}")
        print(f"{'算法':<12}{'成功率':>8}{'E2E(μs)':>10}{'抖动(μs)':>10}"
              f"{'期限违反':>10}{'恢复(μs)':>12}{'推理(μs)':>12}")
        print("-"*66)
        for m in METHODS:
            runs = all_results[sc][m]
            mark = " <" if m == PROPOSED_ALGORITHM else ""
            print(f"{m:<12}"
                  f"{np.mean([r['success_rate']  for r in runs]):>8.3f}"
                  f"{np.mean([r['e2e_delay_us']  for r in runs]):>10.1f}"
                  f"{np.mean([r['jitter_us']     for r in runs]):>10.1f}"
                  f"{np.mean([r['deadline_viol'] for r in runs]):>10.3f}"
                  f"{np.mean([r['recovery_us']   for r in runs]):>12.0f}"
                  f"{np.mean([r['inference_us']  for r in runs]):>12.1f}"
                  f"{mark}")


if __name__ == '__main__':
    print("加载拓扑和静态流集...")
    G_base       = build_invehicle_topology()
    initial_state_path = os.environ.get('CH4_INITIAL_STATE')
    degraded_flows = []
    initial_slot = None
    initial_sched = None
    if initial_state_path:
        static_flows, degraded_flows, dep_matrix, initial_slot, initial_sched = (
            load_ch3_initial_state(initial_state_path, G_base)
        )
    else:
        static_flows = load_or_generate_flows(G_base, n=CH4_N_STATIC_FLOWS, seed=42)
        dep_matrix   = generate_dep_matrix(static_flows, seed=42)
    print(f"拓扑: {G_base.number_of_nodes()}节点 | 静态流: {len(static_flows)}条")

    methods_dict = train_all_methods(G_base, static_flows, dep_matrix, seed=42)
    all_results  = run_experiments(
        methods_dict,
        G_base,
        static_flows,
        degraded_flows=degraded_flows,
        initial_slot=initial_slot,
        initial_sched=initial_sched,
    )
    save_results(all_results)
