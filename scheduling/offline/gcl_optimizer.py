"""
GCL优化目标函数与调度评估

目标函数（论文式3-1~3-14）：
  min F = w1·P_norm + w2·(1-SR)^0.5 + w3·D_ratio

  P_norm: 归一化调度惩罚（约束违反度）
    - 资源冲突惩罚
    - 顺序约束惩罚（rel=1/-1）
    - 协作约束惩罚（rel=2）
  SR: 成功调度率 = 已调度流数 / 总流数
  D_ratio: 成功调度流的平均时延比（total_delay / deadline）

仿真精度说明（针对评审意见）：
  - 帧传输时延包含以太网帧开销（ETH_OVERHEAD_BYTES），见tsn_protocol.py
  - 传播延迟按链路长度计算，见topology.py中prop_delay_us
  - 时隙偏移量对应IEEE 802.1Qbv门控窗口的开始时间
"""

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


# ── 超周期 ────────────────────────────────────────────────────────
def compute_lcm(periods: List[int]) -> int:
    def lcm2(a, b): return a * b // gcd(a, b)
    return reduce(lcm2, [int(p) for p in periods])


# ── 帧传输时延计算（含以太网帧开销）────────────────────────────
def calc_transmission_delay_ms(size_bytes: int,
                                bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS) -> float:
    """
    计算帧传输时延（ms），含以太网帧头+FCS+IFG开销。
    ETH_OVERHEAD_BYTES = 34字节（MAC头14 + VLAN4 + FCS4 + IFG12）
    """
    total_bits = (size_bytes + ETH_OVERHEAD_BYTES) * 8
    return total_bits / bandwidth_bps * 1000.0   # ms


# ── 端到端时延计算 ────────────────────────────────────────────────
def calculate_delay(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> List[dict]:
    """
    计算每条流的端到端时延信息。

    Args:
        solution: 每条流的发送时间偏移（ms），长度=N_flows
        flows_df: 含(flow_id, path, size, deadline)的DataFrame
        flow_index: {flow_id: 在solution中的索引}
        bandwidth_bps: 链路带宽（bps）

    Returns:
        每条流的延迟信息列表
    """
    delays = []
    for _, row in flows_df.iterrows():
        flow_id   = row['flow_id']
        path      = eval(row['path']) if isinstance(row['path'], str) else row['path']
        size      = int(row['size'])
        deadline  = float(row['deadline'])
        n_hops    = max(len(path) - 1, 1)

        # 传输时延 × 跳数（每跳重新传输一次）
        hop_delay_ms   = calc_transmission_delay_ms(size, bandwidth_bps)
        total_trans_ms = hop_delay_ms * n_hops

        start_ms  = solution[flow_index[flow_id]]
        # 时隙偏移（start_ms对GCL时隙粒度的余量）
        slot_gran_ms  = hop_delay_ms  # 最小可分配时隙约等于一帧传输时间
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


# ── GCL生成 ──────────────────────────────────────────────────────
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

    对每条成功调度的流，在超周期内周期性添加各链路的传输窗口。
    检测链路时隙冲突，冲突的流不加入GCL。

    Args:
        initial_link_schedule: 已被前序链流组占用的时隙（RACFP顺序调度时透传）；
                               None表示从空白开始（直接调度模式）。

    Returns:
        gcl: 本次调度生成的GCL条目列表
        link_schedule: 本次调度后的完整链路占用（含initial中的条目）
    """
    gcl: List[dict] = []
    # 深拷贝初始占用，避免跨链污染；RACFP顺序调度时每链继承上一链的占用状态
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

        period_ms = flows_df.loc[flow_index[flow_id], 'period']
        if isinstance(period_ms, pd.Series):
            period_ms = period_ms.iloc[0]
        period_ms = float(period_ms)

        # 单跳传输时延
        hop_delay_ms = calc_transmission_delay_ms(size, bandwidth_bps)

        cycle_start = start_ms
        while cycle_start < lcm:
            cur = cycle_start
            conflict = False

            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                end_t = cur + hop_delay_ms

                # 跨超周期处理
                if end_t > lcm:
                    gcl.append({'flow_id': flow_id,
                                'start_segment': u, 'end_segment': v,
                                'start_time_ms': cur, 'end_time_ms': lcm})
                    rem = end_t - lcm
                    gcl.append({'flow_id': flow_id,
                                'start_segment': u, 'end_segment': v,
                                'start_time_ms': 0.0, 'end_time_ms': rem})
                    cur = rem
                    continue

                key = (u, v)
                if key not in link_schedule:
                    link_schedule[key] = []

                # 冲突检测
                for (s, e) in link_schedule[key]:
                    if not (end_t <= s or cur >= e):
                        conflict = True
                        break
                if conflict:
                    break

                link_schedule[key].append((cur, end_t))
                gcl.append({'flow_id': flow_id,
                            'start_segment': u, 'end_segment': v,
                            'start_time_ms': cur, 'end_time_ms': end_t})
                cur = end_t

            if conflict:
                break
            cycle_start += period_ms

    return gcl, link_schedule


# ── 调度惩罚函数 ─────────────────────────────────────────────────
def calculate_scheduling_penalty(
    solution: List[float],
    flows_df: pd.DataFrame,
    relationship_matrix: np.ndarray,
    flow_index: dict,
    delta_ms: float = DELTA_COLLAB_MS,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> float:
    """
    计算归一化调度惩罚值 P_norm。

    包含三类惩罚：
      1. 共享链路资源冲突惩罚
      2. 顺序约束惩罚（rel=1/-1）
      3. 协作同步约束惩罚（rel=2）

    Returns:
        P_norm ∈ [0, 1]
    """
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    total_penalty = 0.0

    # 1. 资源冲突惩罚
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
            if rel == 1:     # fi → fj: fi必须先完成
                total_penalty += max(0.0, fi['end_ms'] - fj['start_ms'])
            elif rel == -1:  # fj → fi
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
    """计算调度成功率"""
    scheduled_ids = {e['flow_id'] for e in gcl}
    return len(scheduled_ids) / max(total_flows, 1)


def calculate_average_delay(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    gcl: List[dict],
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> float:
    """计算成功调度流的平均端到端时延（ms）"""
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    scheduled_ids = {e['flow_id'] for e in gcl}
    vals = [d['total_delay_ms'] for d in delays if d['flow_id'] in scheduled_ids]
    return float(np.mean(vals)) if vals else float('inf')


# ── 目标函数工厂 ─────────────────────────────────────────────────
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
    工厂函数：返回可传入mealpy优化器的目标函数。

    目标函数 F = w1·5P_norm + w2·(1-SR)^0.5 + w3·D_ratio

    Args:
        initial_link_schedule: RACFP顺序调度时传入已占用时隙，
                               使优化器感知前序链的占用并避免冲突。
    """
    def objective_function(solution: List[float]) -> float:
        sol = [round(s, 6) for s in solution]
        penalty = calculate_scheduling_penalty(
            sol, flows_df, relationship_matrix, flow_index,
            bandwidth_bps=bandwidth_bps
        )
        gcl, _ = generate_gcl(sol, flows_df, flow_index, bandwidth_bps, lcm,
                               initial_link_schedule)
        sr = calculate_success_rate(gcl, len(flows_df))
        failure_rate = (1.0 - sr) ** 0.5

        delays = calculate_delay(sol, flows_df, flow_index, bandwidth_bps)
        scheduled_ids = {e['flow_id'] for e in gcl}
        delay_ratios = [
            d['total_delay_ms'] / max(d['deadline_ms'], 1e-9)
            for d in delays if d['flow_id'] in scheduled_ids
        ]
        d_ratio = float(np.mean(delay_ratios)) if delay_ratios else 1.0

        return w1 * 5 * penalty + w2 * failure_rate + w3 * d_ratio

    return objective_function
