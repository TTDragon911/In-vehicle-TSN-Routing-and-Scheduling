"""
GCL浼樺寲鐩爣鍑芥暟涓庤皟搴﹁瘎浼?
鐩爣鍑芥暟锛堣鏂囧紡3-1~3-14锛夛細
  min F = w1路P_norm + w2路(1-SR)^0.5 + w3路D_ratio

  P_norm: 褰掍竴鍖栬皟搴︽儵缃氾紙绾︽潫杩濆弽搴︼級
    - 璧勬簮鍐茬獊鎯╃綒
    - 椤哄簭绾︽潫鎯╃綒锛坮el=1/-1锛?    - 鍗忎綔绾︽潫鎯╃綒锛坮el=2锛?  SR: 鎴愬姛璋冨害鐜?= 宸茶皟搴︽祦鏁?/ 鎬绘祦鏁?  D_ratio: 鎴愬姛璋冨害娴佺殑骞冲潎鏃跺欢姣旓紙total_delay / deadline锛?
浠跨湡绮惧害璇存槑锛堥拡瀵硅瘎瀹℃剰瑙侊級锛?  - 甯т紶杈撴椂寤跺寘鍚互澶綉甯у紑閿€锛圗TH_OVERHEAD_BYTES锛夛紝瑙乼sn_protocol.py
  - 浼犳挱寤惰繜鎸夐摼璺暱搴﹁绠楋紝瑙乼opology.py涓璸rop_delay_us
  - 鏃堕殭鍋忕Щ閲忓搴擨EEE 802.1Qbv闂ㄦ帶绐楀彛鐨勫紑濮嬫椂闂?"""

import numpy as np
import pandas as pd
from math import gcd
from functools import reduce
from typing import List, Tuple, Dict, Optional
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import (OFFLINE_BANDWIDTH_BPS, DELTA_COLLAB_MS,
                    OBJ_W_PENALTY, OBJ_W_FAILURE, OBJ_W_DELAY,
                    ETH_OVERHEAD_BYTES)


# 鈹€鈹€ 瓒呭懆鏈?鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def compute_lcm(periods: List[int]) -> int:
    def lcm2(a, b): return a * b // gcd(a, b)
    return reduce(lcm2, [int(p) for p in periods])


# 鈹€鈹€ 甯т紶杈撴椂寤惰绠楋紙鍚互澶綉甯у紑閿€锛夆攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def calc_transmission_delay_ms(size_bytes: int,
                                bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS) -> float:
    """
    璁＄畻甯т紶杈撴椂寤讹紙ms锛夛紝鍚互澶綉甯уご+FCS+IFG寮€閿€銆?    ETH_OVERHEAD_BYTES = 34瀛楄妭锛圡AC澶?4 + VLAN4 + FCS4 + IFG12锛?    """
    total_bits = (size_bytes + ETH_OVERHEAD_BYTES) * 8
    return total_bits / bandwidth_bps * 1000.0   # ms


# 鈹€鈹€ 绔埌绔椂寤惰绠?鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def calculate_delay(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> List[dict]:
    """
    璁＄畻姣忔潯娴佺殑绔埌绔椂寤朵俊鎭€?
    Args:
        solution: 姣忔潯娴佺殑鍙戦€佹椂闂村亸绉伙紙ms锛夛紝闀垮害=N_flows
        flows_df: 鍚?flow_id, path, size, deadline)鐨凞ataFrame
        flow_index: {flow_id: 鍦╯olution涓殑绱㈠紩}
        bandwidth_bps: 閾捐矾甯﹀锛坆ps锛?
    Returns:
        姣忔潯娴佺殑寤惰繜淇℃伅鍒楄〃
    """
    delays = []
    for _, row in flows_df.iterrows():
        flow_id   = row['flow_id']
        path      = eval(row['path']) if isinstance(row['path'], str) else row['path']
        size      = int(row['size'])
        deadline  = float(row['deadline'])
        n_hops    = max(len(path) - 1, 1)

        # 浼犺緭鏃跺欢 脳 璺虫暟锛堟瘡璺抽噸鏂颁紶杈撲竴娆★級
        hop_delay_ms   = calc_transmission_delay_ms(size, bandwidth_bps)
        total_trans_ms = hop_delay_ms * n_hops

        start_ms  = solution[flow_index[flow_id]]
        # 时隙偏移用于衡量发送偏移没有完全贴合最小传输窗口时带来的等待量。
        slot_gran_ms = hop_delay_ms
        slot_offset_ms = start_ms % slot_gran_ms if slot_gran_ms > 0 else 0.0
        total_delay_ms = total_trans_ms + slot_offset_ms
        end_ms         = start_ms + total_trans_ms

        delays.append({
            'flow_id':        flow_id,
            'start_ms':       start_ms,
            'end_ms':         end_ms,
            'total_delay_ms': total_delay_ms,
            'deadline_ms':    deadline,
            'path':           path,
            'size_bytes':     size,
            'n_hops':         n_hops,
        })
    return delays


# 鈹€鈹€ GCL鐢熸垚 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def generate_gcl(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    bandwidth_bps: int,
    lcm: float,
    initial_link_schedule: Optional[Dict] = None,
) -> Tuple[List[dict], Dict[Tuple, List]]:
    """
    生成GCL（门控控制列表）。

    对每条成功调度的流，在超周期内按周期加入每一跳链路的发送窗口。
    单个周期内必须整条路径都无冲突，避免出现只有前几跳进入GCL的半路径。

    Args:
        initial_link_schedule: 已被前序链流组占用的时隙；None表示从空表开始。

    Returns:
        gcl: 本次调度生成的GCL条目列表。
        link_schedule: 本次调度后的完整链路占用表。
    """
    gcl: List[dict] = []
    # 复制初始占用表，RACFP顺序调度时每个链流组都继承前面链流组的占用。
    link_schedule: Dict[Tuple, List] = (
        {k: list(v) for k, v in initial_link_schedule.items()}
        if initial_link_schedule else {}
    )
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)

    for dinfo in delays:
        flow_id    = dinfo['flow_id']
        path       = dinfo['path']
        size       = dinfo['size_bytes']
        start_ms   = solution[flow_index[flow_id]]

        if start_ms < 0:
            continue

        period_ms = float(flows_df.iloc[flow_index[flow_id]]['period'])

        # 鍗曡烦浼犺緭鏃跺欢
        hop_delay_ms = calc_transmission_delay_ms(size, bandwidth_bps)

        cycle_start = start_ms
        while cycle_start < lcm:
            cur = cycle_start
            conflict = False
            cycle_entries = []
            cycle_link_additions = {}

            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                end_t = cur + hop_delay_ms

                # 璺ㄨ秴鍛ㄦ湡澶勭悊
                if end_t > lcm:
                    rem = end_t - lcm
                    hop_intervals = [(u, v, cur, lcm), (u, v, 0.0, rem)]
                    cur = rem
                else:
                    hop_intervals = [(u, v, cur, end_t)]
                    cur = end_t

                for seg_u, seg_v, seg_start, seg_end in hop_intervals:
                    key = (seg_u, seg_v)
                    occupied = link_schedule.get(key, []) + cycle_link_additions.get(key, [])

                    # 本周期必须整条路径都能放入GCL；如果后续跳冲突，不保留前面已检查的跳。
                    for (s, e) in occupied:
                        if not (seg_end <= s or seg_start >= e):
                            conflict = True
                            break
                    if conflict:
                        break

                    cycle_link_additions.setdefault(key, []).append((seg_start, seg_end))
                    cycle_entries.append({'flow_id': flow_id,
                                          'start_segment': seg_u, 'end_segment': seg_v,
                                          'start_time_ms': seg_start, 'end_time_ms': seg_end})
                if conflict:
                    break

            if conflict:
                break
            for key, intervals in cycle_link_additions.items():
                link_schedule.setdefault(key, []).extend(intervals)
            gcl.extend(cycle_entries)
            cycle_start += period_ms

    return gcl, link_schedule


# 鈹€鈹€ 璋冨害鎯╃綒鍑芥暟 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def calculate_scheduling_penalty(
    solution: List[float],
    flows_df: pd.DataFrame,
    relationship_matrix: np.ndarray,
    flow_index: dict,
    delta_ms: float = DELTA_COLLAB_MS,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> float:
    """
    璁＄畻褰掍竴鍖栬皟搴︽儵缃氬€?P_norm銆?
    鍖呭惈涓夌被鎯╃綒锛?      1. 鍏变韩閾捐矾璧勬簮鍐茬獊鎯╃綒
      2. 椤哄簭绾︽潫鎯╃綒锛坮el=1/-1锛?      3. 鍗忎綔鍚屾绾︽潫鎯╃綒锛坮el=2锛?
    Returns:
        P_norm 鈭?[0, 1]
    """
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    total_penalty = 0.0

    # 1. 璧勬簮鍐茬獊鎯╃綒
    for i, fi in enumerate(delays):
        for j, fj in enumerate(delays):
            if i >= j:
                continue
            if relationship_matrix[fi['flow_id'], fj['flow_id']] != 0:
                path_i = fi['path']
                path_j = fj['path']
                shared = [(a, b) for a, b in zip(path_i[:-1], path_i[1:])
                          if (a, b) in set(zip(path_j[:-1], path_j[1:]))]
                if shared:
                    delta_ij = max(fi['total_delay_ms'], fj['total_delay_ms'])
                    time_diff = abs(fi['start_ms'] - fj['start_ms'])
                    total_penalty += max(0.0, delta_ij - time_diff)

    # 2. 顺序约束惩罚
    for fi in delays:
        for fj in delays:
            rel = relationship_matrix[fi['flow_id'], fj['flow_id']]
            if rel == 1:     # fi -> fj: fi必须先完成
                total_penalty += max(0.0, fi['end_ms'] - fj['start_ms'])
            elif rel == -1:  # fj -> fi
                total_penalty += max(0.0, fj['end_ms'] - fi['start_ms'])

    # 3. 协作约束惩罚
    for fi in delays:
        for fj in delays:
            if relationship_matrix[fi['flow_id'], fj['flow_id']] == 2:
                time_diff = abs(fi['end_ms'] - fj['end_ms'])
                total_penalty += max(0.0, time_diff - delta_ms)

    # 归一化
    max_period = flows_df['period'].max() if 'period' in flows_df.columns else 200.0
    M_P = float(max_period) * 2 + delta_ms
    normalized = total_penalty / (max(len(flows_df), 1) * M_P)
    return min(normalized, 1.0)


def calculate_success_rate(gcl: List[dict], total_flows: int) -> float:
    """计算调度成功率。"""
    scheduled_ids = {e['flow_id'] for e in gcl}
    return len(scheduled_ids) / max(total_flows, 1)


def validate_gcl_constraints(
    gcl: List[dict],
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    relationship_matrix: Optional[np.ndarray] = None,
    lcm: Optional[float] = None,
    delta_ms: float = DELTA_COLLAB_MS,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> Tuple[List[dict], Dict[str, int]]:
    """
    Validate the final GCL and keep only flows satisfying scheduling constraints.

    A flow is counted as successfully scheduled only when:
      1. all periodic instances in the superperiod have complete hop entries;
      2. its end-to-end delay does not exceed the deadline;
      3. its GCL windows do not overlap with other flows on the same link;
      4. dependency and collaboration constraints are satisfied.
    """
    if not gcl:
        return [], {
            'raw_scheduled': 0,
            'valid_scheduled': 0,
            'incomplete_flows': 0,
            'deadline_invalid': 0,
            'resource_invalid': 0,
            'dependency_invalid': 0,
            'collaboration_invalid': 0,
        }

    eps = 1e-9
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    delay_by_id = {int(d['flow_id']): d for d in delays}
    entries_by_flow: Dict[int, List[dict]] = {}
    for entry in gcl:
        entries_by_flow.setdefault(int(entry['flow_id']), []).append(entry)

    invalid = set()
    reasons = {
        'incomplete_flows': set(),
        'deadline_invalid': set(),
        'resource_invalid': set(),
        'dependency_invalid': set(),
        'collaboration_invalid': set(),
    }

    horizon = float(lcm) if lcm is not None else float(flows_df['period'].max())

    for _, row in flows_df.iterrows():
        fid = int(row['flow_id'])
        entries = entries_by_flow.get(fid, [])
        if not entries:
            continue

        path = eval(row['path']) if isinstance(row['path'], str) else row['path']
        n_hops = max(len(path) - 1, 1)
        period_ms = float(row['period'])
        start_ms = float(solution[flow_index[fid]])
        expected_cycles = 0
        cycle_start = start_ms
        while cycle_start < horizon - eps:
            expected_cycles += 1
            cycle_start += period_ms
        expected_min_entries = expected_cycles * n_hops
        if len(entries) < expected_min_entries:
            invalid.add(fid)
            reasons['incomplete_flows'].add(fid)
            continue

        dinfo = delay_by_id.get(fid)
        if dinfo and dinfo['total_delay_ms'] > dinfo['deadline_ms'] + eps:
            invalid.add(fid)
            reasons['deadline_invalid'].add(fid)

    entries_by_link: Dict[Tuple, List[dict]] = {}
    for entry in gcl:
        key = (entry.get('start_segment'), entry.get('end_segment'))
        entries_by_link.setdefault(key, []).append(entry)
    for entries in entries_by_link.values():
        ordered = sorted(entries, key=lambda e: (
            float(e.get('start_time_ms', 0.0)),
            float(e.get('end_time_ms', 0.0)),
        ))
        last_end = None
        last_fid = None
        for entry in ordered:
            fid = int(entry['flow_id'])
            start = float(entry.get('start_time_ms', 0.0))
            end = float(entry.get('end_time_ms', 0.0))
            if last_end is not None and start < last_end - eps:
                invalid.add(fid)
                reasons['resource_invalid'].add(fid)
                if last_fid is not None:
                    reasons['resource_invalid'].add(int(last_fid))
            if last_end is None or end > last_end:
                last_end = end
                last_fid = fid

    if relationship_matrix is not None:
        changed = True
        while changed:
            changed = False
            valid_ids = set(entries_by_flow) - invalid
            for fi in list(valid_ids):
                di = delay_by_id.get(fi)
                if di is None or fi >= relationship_matrix.shape[0]:
                    continue
                for fj in list(valid_ids):
                    if fi == fj:
                        continue
                    dj = delay_by_id.get(fj)
                    if dj is None or fj >= relationship_matrix.shape[1]:
                        continue
                    rel = relationship_matrix[fi, fj]
                    if rel == 1 and di['end_ms'] > dj['start_ms'] + eps:
                        invalid.add(fj)
                        reasons['dependency_invalid'].add(fj)
                        changed = True
                    elif rel == -1 and dj['end_ms'] > di['start_ms'] + eps:
                        invalid.add(fi)
                        reasons['dependency_invalid'].add(fi)
                        changed = True
                    elif rel == 2:
                        time_diff = abs(di['end_ms'] - dj['end_ms'])
                        if time_diff > delta_ms + eps:
                            for fid in (fi, fj):
                                if fid not in invalid:
                                    invalid.add(fid)
                                    reasons['collaboration_invalid'].add(fid)
                                    changed = True

    valid_gcl = [e for e in gcl if int(e['flow_id']) not in invalid]
    report = {
        'raw_scheduled': len(entries_by_flow),
        'valid_scheduled': len({int(e['flow_id']) for e in valid_gcl}),
        'incomplete_flows': len(reasons['incomplete_flows']),
        'deadline_invalid': len(reasons['deadline_invalid']),
        'resource_invalid': len(reasons['resource_invalid']),
        'dependency_invalid': len(reasons['dependency_invalid']),
        'collaboration_invalid': len(reasons['collaboration_invalid']),
    }
    return valid_gcl, report


def calculate_average_delay(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    gcl: List[dict],
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> float:
    """计算成功调度流的平均端到端时延（ms）。"""
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    scheduled_ids = {e['flow_id'] for e in gcl}
    vals = [d['total_delay_ms'] for d in delays if d['flow_id'] in scheduled_ids]
    return float(np.mean(vals)) if vals else float('inf')


# 鈹€鈹€ 鐩爣鍑芥暟宸ュ巶 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def make_objective_function(
    flows_df: pd.DataFrame,
    relationship_matrix: np.ndarray,
    flow_index: dict,
    lcm: float,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
    w1: float = OBJ_W_PENALTY,
    w2: float = OBJ_W_FAILURE,
    w3: float = OBJ_W_DELAY,
    initial_link_schedule: Optional[Dict] = None,
):
    """
    返回可传入mealpy优化器的目标函数。
    目标函数 F = w1*5P_norm + w2*(1-SR)^0.5 + w3*D_ratio

    Args:
        initial_link_schedule: RACFP顺序调度时传入已有占用时隙，
            使优化器感知前序链流组的占用并避免冲突。
    """
    def objective_function(solution: List[float]) -> float:
        sol = [round(s, 6) for s in solution]
        penalty = calculate_scheduling_penalty(
            sol, flows_df, relationship_matrix, flow_index,
            bandwidth_bps=bandwidth_bps
        )
        gcl, _ = generate_gcl(sol, flows_df, flow_index, bandwidth_bps, lcm,
                              initial_link_schedule)
        valid_gcl, _ = validate_gcl_constraints(
            gcl, sol, flows_df, flow_index, relationship_matrix, lcm,
            bandwidth_bps=bandwidth_bps)
        sr = calculate_success_rate(valid_gcl, len(flows_df))
        failure_rate = (1.0 - sr) ** 0.5

        delays = calculate_delay(sol, flows_df, flow_index, bandwidth_bps)
        scheduled_ids = {e['flow_id'] for e in valid_gcl}
        delay_ratios = [
            d['total_delay_ms'] / max(d['deadline_ms'], 1e-9)
            for d in delays if d['flow_id'] in scheduled_ids
        ]
        d_ratio = float(np.mean(delay_ratios)) if delay_ratios else 1.0

        return w1 * 5 * penalty + w2 * failure_rate + w3 * d_ratio

    return objective_function
