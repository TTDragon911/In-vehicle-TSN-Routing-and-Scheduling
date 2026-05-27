"""
第四章实验：DA-MPPO在线动态调度

实验流程（对应论文第四章4.4节实验验证）：
  1. 加载第三章导出的初始调度表，并恢复静态流占用的时隙状态
  2. 在该初始状态基础上离线预训练所有在线调度算法
  3. 在突发流场景（burst）和故障场景（failure）下测试：
     - burst场景仅生成突发流事件，突发流内部按 TT:BE = 8:2 构造
     - failure场景仅生成故障事件，故障类型按链路故障:节点故障 = 7:3 构造
  4. 评估指标：调度成功率、故障恢复时延、推理时延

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
from utils.visualization import (plot_ch4_success_rate, plot_ch4_recovery,
                                  plot_ch4_inference, plot_training_curve)
from config import (CH4_N_TRAIN_EPOCHS, CH4_STEPS_PER_EPOCH,
                    CH4_N_STATIC_FLOWS, CH4_N_TEST_EVENTS, CH4_N_RUNS,
                    CH4_DYNAMIC_TT_RATIO, CH4_DYNAMIC_BE_RATIO,
                    CH4_FAILURE_LINK_RATIO, CH4_FAILURE_NODE_RATIO,
                    CH4_INITIAL_STATE_PATH)

_TIMESTAMP  = datetime.now().strftime('%Y_%m_%d_%H_%M')
_BASE_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ch4')
RESULTS_DIR = os.path.join(_BASE_DIR, _TIMESTAMP)
os.makedirs(RESULTS_DIR, exist_ok=True)

METHODS   = list(ALGORITHM_REGISTRY.keys())
SCENARIOS = ['burst', 'failure']

EVENT_TT   = 'burst_tt'
EVENT_BE   = 'burst_be'
EVENT_FAIL = 'link_failure'
EVENT_NODE_FAIL = 'node_failure'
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
    """
    第四章动态事件生成器。

    burst场景生成突发TT/BE流；failure场景生成链路故障或节点故障。
    新增业务流通过flow_model中的业务语义规则生成，避免交换机到交换机等
    无业务含义的流。
    """

    def __init__(self, prob_tt=CH4_DYNAMIC_TT_RATIO, prob_be=CH4_DYNAMIC_BE_RATIO,
                 prob_link_fail=0.0, prob_node_fail=0.0, seed=42):
        self.probs = [prob_tt, prob_be, prob_link_fail, prob_node_fail]
        self.rng   = np.random.default_rng(seed)
        self._cnt  = 20000
        self._event_idx = 0

    def next_event(self, G, end_systems):
        """根据当前场景概率生成一个动态事件。"""

        if (self.probs[2] == 0 and self.probs[3] == 0
                and abs(self.probs[0] - 0.8) < 1e-9
                and abs(self.probs[1] - 0.2) < 1e-9):
            choice = EVENT_TT if (self._event_idx % 10) < 8 else EVENT_BE
            self._event_idx += 1
        elif (self.probs[0] == 0 and self.probs[1] == 0
              and abs(self.probs[2] - 0.7) < 1e-9
              and abs(self.probs[3] - 0.3) < 1e-9):
            choice = EVENT_FAIL if (self._event_idx % 10) < 7 else EVENT_NODE_FAIL
            self._event_idx += 1
        else:
            choice = self.rng.choice(
                [EVENT_TT, EVENT_BE, EVENT_FAIL, EVENT_NODE_FAIL],
                p=self.probs,
            )
        if choice == EVENT_TT:
            flow = generate_burst_tt_flow(self._cnt, end_systems, self.rng, graph=G)
            self._cnt += 1
            return {'type': EVENT_TT, 'flows': [flow],
                    'failed_edge': None, 'failed_edges': [], 'failed_node': None}
        elif choice == EVENT_BE:
            flow = generate_burst_be_flow(self._cnt, end_systems, self.rng, graph=G)
            self._cnt += 1
            return {'type': EVENT_BE, 'flows': [flow],
                    'failed_edge': None, 'failed_edges': [], 'failed_node': None}
        elif choice == EVENT_NODE_FAIL:
            node = self._pick_backbone_node(G)
            edges = self._incident_backbone_edges(G, node)
            return {'type': EVENT_NODE_FAIL, 'flows': [], 'failed_edge': None,
                    'failed_edges': edges, 'failed_node': node}
        else:
            edge = self._pick_backbone_link(G)
            return {'type': EVENT_FAIL, 'flows': [], 'failed_edge': edge,
                    'failed_edges': [edge] if edge else [], 'failed_node': None}

    def _pick_backbone_link(self, G):
        """从 VCC/ZCU/Switch 构成的骨干链路中选择故障边。"""

        edges = [(u, v) for u, v, d in G.edges(data=True)
                 if not d.get('failed', False)
                 and G.nodes[u].get('type') in ('VCC', 'ZCU', 'Switch')
                 and G.nodes[v].get('type') in ('VCC', 'ZCU', 'Switch')]
        if not edges:
            return None
        return edges[int(self.rng.integers(0, len(edges)))]

    def _pick_backbone_node(self, G):
        """从ZCU/Switch骨干节点中选择故障节点。"""

        nodes = [
            n for n, d in G.nodes(data=True)
            if d.get('type') in ('ZCU', 'Switch')
        ]
        if not nodes:
            return None
        return nodes[int(self.rng.integers(0, len(nodes)))]

    def _incident_backbone_edges(self, G, node):
        """返回节点故障影响的骨干链路集合。"""

        if node is None:
            return []
        edges = []
        for nbr in set(G.predecessors(node)) | set(G.successors(node)):
            if (G.nodes[nbr].get('type') in ('VCC', 'ZCU', 'Switch')
                    and G.has_edge(node, nbr)):
                edges.append((node, nbr))
        return edges


def expand_dep_matrix_for_dynamic_flow(dep_matrix, flow_index, dynamic_flow, existing_flows):
    """
    动态 TT 流到达后扩展 DEP 矩阵。
    这里按预设依赖语义做增量更新：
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
    """
    构造第四章测试场景。

    若第三章已导出初始 GCL，则直接使用其转换得到的 SlotMatrix 和调度记录；
    否则从静态流集合近似构建初始占用。burst场景生成突发流事件，
    failure场景生成链路故障和节点故障事件。
    """

    G   = copy.deepcopy(G_base)
    es  = get_end_systems(G)
    if initial_slot is None or initial_sched is None:
        init_sm, init_sched = build_initial_slot_matrix(static_flows, G)
    else:
        init_sm, init_sched = initial_slot.copy(), dict(initial_sched)
    dep_mat = generate_dep_matrix(static_flows, seed=int(seed))
    fi      = {f['flow_id']: i for i, f in enumerate(static_flows)}

    if scenario_type == 'burst':
        prob = (CH4_DYNAMIC_TT_RATIO, CH4_DYNAMIC_BE_RATIO, 0.0, 0.0)
    else:
        prob = (
            0.0,
            0.0,
            CH4_FAILURE_LINK_RATIO,
            CH4_FAILURE_NODE_RATIO,
        )
    gen    = EventGenerator(*prob, seed=int(seed))
    events = [gen.next_event(G, es) for _ in range(n_events)]
    for flow in degraded_flows or []:
        # 动态事件优先，因此第三章失败降级流追加在本轮动态事件之后处理。
        events.append({'type': EVENT_DEGRADED_BE, 'flows': [flow],
                       'failed_edge': None, 'failed_edges': [],
                       'failed_node': None})

    type_cnt = {}
    for ev in events:
        type_cnt[ev['type']] = type_cnt.get(ev['type'], 0) + 1
    print(f"    事件分布: {type_cnt}")

    return dict(G=G, static_flows=static_flows, init_sm=init_sm,
                init_sched=init_sched, dep_mat=dep_mat, fi=fi, events=events)


# ── 受影响流查询 ─────────────────────────────────────────────────
def _get_affected_flows(failed_edges, failed_node, scheduled_info, all_flows):
    """根据故障链路或故障节点查找需要释放并重调度的既有业务流。"""

    failed_edge_set = {
        tuple(sorted(edge)) for edge in (failed_edges or []) if edge is not None
    }
    if not failed_edge_set and failed_node is None:
        return []
    affected = []
    for fid, info in scheduled_info.items():
        path = info.get('path', [])
        if failed_node is not None and failed_node in path:
            f = all_flows.get(fid)
            if f:
                affected.append(f)
            continue
        for i in range(len(path) - 1):
            edge = tuple(sorted((path[i], path[i + 1])))
            if edge in failed_edge_set:
                f = all_flows.get(fid)
                if f:
                    affected.append(f)
                break
    return affected


# ── 单方法运行 ────────────────────────────────────────────────────
def run_method(method_name: str, method_obj, scenario: dict) -> dict:
    """
    在给定场景中运行一个在线调度算法并汇总指标。

    每个算法从同一份初始拓扑、SlotMatrix 和 scheduled_info 副本开始，保证 DA-MPPO
    与各对比算法面对一致的资源占用和动态事件序列。
    """

    method_obj.G = copy.deepcopy(scenario['G'])
    slot    = scenario['init_sm'].copy()
    sched   = dict(scenario['init_sched'])
    dep_mat = scenario['dep_mat']
    fi      = scenario['fi']
    all_flows = {f['flow_id']: f for f in scenario['static_flows']}

    succ_list = []; rec_list = []; inf_list = []

    for ev in scenario['events']:
        target_flows = list(ev.get('flows', []))
        failed_edge  = ev.get('failed_edge')
        failed_edges = list(ev.get('failed_edges') or ([failed_edge] if failed_edge else []))
        failed_node  = ev.get('failed_node')
        for f in target_flows:
            # 新突发流作为在线到达业务插入，不继承所有同端点静态流的强依赖；
            # 否则 DA-Mask 可能将独立到达业务的动作空间全部屏蔽。
            # 链路故障影响的既有静态流仍保留原始 DEP 约束。
            all_flows[f['flow_id']] = f

        if ev['type'] in (EVENT_FAIL, EVENT_NODE_FAIL) and not target_flows:
            target_flows = _get_affected_flows(
                failed_edges, failed_node, sched, all_flows)

        if not target_flows and not failed_edges and failed_node is None:
            continue

        released_for_failure = []
        if failed_edges:
            released_for_failure = [f['flow_id'] for f in target_flows]
            for edge in failed_edges:
                mark_link_failed(method_obj.G, *edge)
            slot.release_all_flows(released_for_failure)
            for fid in released_for_failure:
                sched.pop(fid, None)

        t0      = time.time()
        results = method_obj.online_inference(
            target_flows, dep_mat, fi, slot, sched,
            failed_edge if ev['type'] == EVENT_FAIL else None)
        elapsed_us = (time.time() - t0) * 1e6

        if failed_edges:
            from network.topology import restore_link
            for edge in failed_edges:
                restore_link(method_obj.G, *edge)

        if not results:
            continue

        n_ok   = sum(1 for r in results.values() if r['success'])
        succ_list.append(n_ok / max(len(results), 1))

        infs = [r['inference_us'] for r in results.values() if r.get('inference_us')]
        if infs:
            inf_list.append(float(np.mean(infs)))

        if failed_edges or failed_node is not None:
            rec_list.append(elapsed_us / max(len(results), 1))

    return {
        'success_rate':     float(np.mean(succ_list))  if succ_list else 0.0,
        'recovery_us':      float(np.mean(rec_list))   if rec_list  else 0.0,
        'inference_us':     float(np.mean(inf_list))   if inf_list  else 0.0,
        'n_events_handled': len(succ_list),
        'success_rate_list': succ_list,
    }


# ── 训练所有方法 ─────────────────────────────────────────────────
def train_all_methods(G_base, static_flows: list, dep_matrix,
                       seed: int = 42, initial_slot=None,
                       initial_sched=None) -> dict:
    """
    训练第四章所有在线调度算法。

    对需要训练的 RL 方法，训练环境以第三章调度表恢复出的 initial_slot 和
    initial_sched 为起点；无训练阶段的启发式基线仅完成接口初始化。
    """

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
            initial_slot=initial_slot,
            initial_sched=initial_sched,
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
    """按 burst 与 failure 两类场景重复运行所有算法并收集原始结果。"""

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
                      f"Rec={res['recovery_us']:.0f}μs "
                      f"Inf={res['inference_us']:.1f}μs")

    return all_results


# ── 结果保存 ─────────────────────────────────────────────────────
def save_results(all_results: dict) -> None:
    """保存第四章结果 CSV、配置快照和可视化图表。"""

    print(f"\n保存结果 → {RESULTS_DIR}")

    # ── 各场景各指标均值/标准差 ──────────────────────────────────
    metrics_list = [
        ('success_rate',  'Mean'),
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
                    'recovery_us':   r['recovery_us'],
                    'inference_us':  r['inference_us'],
                })
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, f'{sc}_detail.csv'), index=False)

    # 配置快照
    cfg_snap = {
        'timestamp': _TIMESTAMP,
        'n_train_epochs': CH4_N_TRAIN_EPOCHS,
        'steps_per_epoch': CH4_STEPS_PER_EPOCH,
        'n_static_flows': CH4_N_STATIC_FLOWS,
        'n_test_events': CH4_N_TEST_EVENTS,
        'n_runs': CH4_N_RUNS,
        'dynamic_tt_ratio': CH4_DYNAMIC_TT_RATIO,
        'dynamic_be_ratio': CH4_DYNAMIC_BE_RATIO,
        'failure_link_ratio': CH4_FAILURE_LINK_RATIO,
        'failure_node_ratio': CH4_FAILURE_NODE_RATIO,
        'methods': METHODS,
        'proposed': PROPOSED_ALGORITHM,
    }
    with open(os.path.join(RESULTS_DIR, 'config_snapshot.json'), 'w',
              encoding='utf-8') as f:
        json.dump(cfg_snap, f, ensure_ascii=False, indent=2)

    # ── 可视化 ───────────────────────────────────────────────────
    try:
        plot_ch4_success_rate(all_results, METHODS, SCENARIOS, RESULTS_DIR)
        plot_ch4_recovery(all_results, METHODS, RESULTS_DIR)
        plot_ch4_inference(all_results, METHODS, RESULTS_DIR)
        print(f"  可视化图表已保存至 {RESULTS_DIR}")
    except Exception as e:
        print(f"  [WARNING] 可视化失败: {e}")

    # ── 控制台汇总 ───────────────────────────────────────────────
    print("\n" + "="*70)
    print(f"实验结果汇总（时间戳={_TIMESTAMP}）")
    print("="*70)
    for sc in SCENARIOS:
        print(f"\n场景: {sc}")
        print(f"{'算法':<12}{'成功率':>8}{'恢复(μs)':>12}{'推理(μs)':>12}")
        print("-"*44)
        for m in METHODS:
            runs = all_results[sc][m]
            mark = " <" if m == PROPOSED_ALGORITHM else ""
            print(f"{m:<12}"
                  f"{np.mean([r['success_rate']  for r in runs]):>8.3f}"
                  f"{np.mean([r['recovery_us']   for r in runs]):>12.0f}"
                  f"{np.mean([r['inference_us']  for r in runs]):>12.1f}"
                  f"{mark}")


if __name__ == '__main__':
    print("加载拓扑和静态流集...")
    G_base       = build_invehicle_topology()
    initial_state_path = (
        os.environ.get('CH4_INITIAL_STATE') or CH4_INITIAL_STATE_PATH
    )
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

    methods_dict = train_all_methods(
        G_base,
        static_flows,
        dep_matrix,
        seed=42,
        initial_slot=initial_slot,
        initial_sched=initial_sched,
    )
    all_results  = run_experiments(
        methods_dict,
        G_base,
        static_flows,
        degraded_flows=degraded_flows,
        initial_slot=initial_slot,
        initial_sched=initial_sched,
    )
    save_results(all_results)
