"""
GCL 优化与调度结果评估工具。

该模块由第三章所有离线调度算法共用，主要负责传输时延计算、GCL 条目生成、
最终调度表约束校验，以及构造元启发式优化器使用的目标函数。

单位约定：
    本文件中的离线调度时间均使用毫秒（ms）。

目标函数：
    F = w_delay * D_ratio + w_failure * Failure_rate + w_penalty * Penalty

其中，D_ratio 为有效调度流的平均端到端时延比率，Failure_rate =
sqrt(1 - SR)，Penalty 为周期性、顺序性和协作性三类约束违反惩罚分别
归一化后的综合结果。
"""

import ast
import os
import sys
from functools import reduce
from math import gcd
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import (DELTA_COLLAB_MS, ETH_OVERHEAD_BYTES, OBJ_W_DELAY,
                    OBJ_W_FAILURE, OBJ_W_PENALTY, OFFLINE_BANDWIDTH_BPS)


def _parse_path(path_value):
    """将列表或 CSV 字符串形式的路径转换为节点序列。"""
    if isinstance(path_value, str):
        return ast.literal_eval(path_value)
    return path_value


def compute_lcm(periods: List[int]) -> int:
    """计算所有业务流周期的最小公倍数。"""
    def lcm2(a, b):
        """计算两个周期的最小公倍数。"""

        return a * b // gcd(a, b)

    return reduce(lcm2, [int(p) for p in periods])


def calc_transmission_delay_ms(
    size_bytes: int,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> float:
    """
    计算单跳帧传输时延。

    参数：
        size_bytes: 实验数据中的帧长或负载大小，单位 bytes。
        bandwidth_bps: 链路带宽，单位 bit/s。

    返回：
        单跳传输时延，单位 ms，包含配置中的以太网额外开销。
    """
    total_bits = (size_bytes + ETH_OVERHEAD_BYTES) * 8
    return total_bits / bandwidth_bps * 1000.0


def calculate_delay(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> List[dict]:
    """
    计算每条业务流的端到端时延信息。

    参数：
        solution: 各业务流的发送起始偏移，单位 ms，索引由 flow_index 指定。
        flows_df: 业务流表，至少包含 flow_id、path、size、deadline 字段。
        flow_index: flow_id 到 solution 下标的映射。
        bandwidth_bps: 链路带宽，单位 bit/s。

    返回：
        时延记录列表。每条记录包含 flow_id、起止时刻、总时延、deadline、
        路径、帧长和跳数。
    """
    delays = []
    for _, row in flows_df.iterrows():
        flow_id = int(row['flow_id'])
        path = _parse_path(row['path'])
        size = int(row['size'])
        deadline = float(row['deadline'])
        n_hops = max(len(path) - 1, 1)

        # 存储转发模型下，每一跳都需要重新传输该帧。
        hop_delay_ms = calc_transmission_delay_ms(size, bandwidth_bps)
        total_trans_ms = hop_delay_ms * n_hops

        start_ms = float(solution[flow_index[flow_id]])
        # 偏移余量用于表示门控窗口未完全对齐时引入的等待。
        slot_offset_ms = start_ms % hop_delay_ms if hop_delay_ms > 0 else 0.0
        total_delay_ms = total_trans_ms + slot_offset_ms
        end_ms = start_ms + total_trans_ms

        delays.append({
            'flow_id': flow_id,
            'start_ms': start_ms,
            'end_ms': end_ms,
            'total_delay_ms': total_delay_ms,
            'deadline_ms': deadline,
            'path': path,
            'size_bytes': size,
            'n_hops': n_hops,
        })
    return delays


def generate_gcl(
    solution: List[float],
    flows_df: pd.DataFrame,
    flow_index: dict,
    bandwidth_bps: int,
    lcm: float,
    initial_link_schedule: Optional[Dict] = None,
) -> Tuple[List[dict], Dict[Tuple, List]]:
    """
    为所有可调度的业务流实例生成 GCL 条目。

    对于每一个周期实例，只有整条路径上所有跳均无冲突时才写入 GCL。
    如果后续跳发生冲突，则丢弃该周期实例，避免出现只有部分路径进入 GCL
    的情况。

    参数：
        solution: 各业务流的发送起始偏移，单位 ms。
        flows_df: 当前参与调度的业务流表。
        flow_index: flow_id 到 solution 下标的映射。
        bandwidth_bps: 链路带宽，单位 bit/s。
        lcm: 调度超周期，单位 ms。
        initial_link_schedule: 已有链路占用表，常用于 RACFP 顺序调度中继承
            前序调度单元的占用；None 表示从空表开始。

    返回：
        (gcl, link_schedule)。gcl 为生成的 GCL 条目列表，link_schedule 为插入
        后的完整链路占用表。
    """
    gcl: List[dict] = []
    link_schedule: Dict[Tuple, List] = (
        {k: list(v) for k, v in initial_link_schedule.items()}
        if initial_link_schedule else {}
    )
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)

    for dinfo in delays:
        flow_id = int(dinfo['flow_id'])
        path = dinfo['path']
        size = int(dinfo['size_bytes'])
        start_ms = float(solution[flow_index[flow_id]])

        if start_ms < 0:
            continue

        period_ms = float(flows_df.iloc[flow_index[flow_id]]['period'])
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

                # 如果传输窗口跨越超周期边界，则拆分为两个区间。
                if end_t > lcm:
                    rem = end_t - lcm
                    hop_intervals = [(u, v, cur, lcm), (u, v, 0.0, rem)]
                    cur = rem
                else:
                    hop_intervals = [(u, v, cur, end_t)]
                    cur = end_t

                for seg_u, seg_v, seg_start, seg_end in hop_intervals:
                    key = (seg_u, seg_v)
                    occupied = (
                        link_schedule.get(key, [])
                        + cycle_link_additions.get(key, [])
                    )

                    # 只有该周期实例的每一跳都可放入时，才整体提交。
                    for s, e in occupied:
                        if not (seg_end <= s or seg_start >= e):
                            conflict = True
                            break
                    if conflict:
                        break

                    cycle_link_additions.setdefault(key, []).append(
                        (seg_start, seg_end))
                    cycle_entries.append({
                        'flow_id': flow_id,
                        'start_segment': seg_u,
                        'end_segment': seg_v,
                        'start_time_ms': seg_start,
                        'end_time_ms': seg_end,
                    })
                if conflict:
                    break

            if conflict:
                break
            for key, intervals in cycle_link_additions.items():
                link_schedule.setdefault(key, []).extend(intervals)
            gcl.extend(cycle_entries)
            cycle_start += period_ms

    return gcl, link_schedule


def calculate_scheduling_penalty(
    solution: List[float],
    flows_df: pd.DataFrame,
    relationship_matrix: np.ndarray,
    flow_index: dict,
    delta_ms: float = DELTA_COLLAB_MS,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
) -> float:
    """
    计算约束违反惩罚 Penalty。

    惩罚项由三部分组成：周期性/链路资源冲突惩罚、顺序依赖惩罚和协作
    同步惩罚。每一类惩罚先在流粒度上统计，再除以该类惩罚的最大值进行
    归一化，最后对三类归一化惩罚求和。

    参数：
        solution: 各业务流的发送起始偏移，单位 ms。
        flows_df: 业务流表。
        relationship_matrix: DEP 依赖矩阵。取值含义为：1 顺序依赖，
            -1 反向顺序依赖，2 协作依赖，0 无显式依赖。
        flow_index: flow_id 到 solution 下标的映射。
        delta_ms: 协作流允许的完成时间差，单位 ms。
        bandwidth_bps: 链路带宽，单位 bit/s。

    返回：
        综合约束违反惩罚。三类子惩罚分别归一化到 [0, 1]，综合值越小
        表示调度方案越接近可行。
    """
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    flow_ids = [int(row['flow_id']) for _, row in flows_df.iterrows()]
    if not flow_ids:
        return 0.0

    flow_rows = {
        int(row['flow_id']): row for _, row in flows_df.iterrows()
    }
    periodic_penalty = {fid: 0.0 for fid in flow_ids}
    sequence_penalty = {fid: 0.0 for fid in flow_ids}
    collaboration_penalty = {fid: 0.0 for fid in flow_ids}

    def rel_value(fid_i: int, fid_j: int) -> int:
        """按 flow_id 安全读取 DEP 矩阵关系，越界时视为无依赖。"""

        if relationship_matrix is None:
            return 0
        if fid_i >= relationship_matrix.shape[0] or fid_j >= relationship_matrix.shape[1]:
            return 0
        return int(relationship_matrix[fid_i, fid_j])

    def periodic_distance_ms(t_i: float, t_j: float,
                             period_i: float, period_j: float) -> float:
        """计算两个周期流在共享链路上的最近相位距离。"""

        scale = 1000000
        pi = max(int(round(period_i * scale)), 1)
        pj = max(int(round(period_j * scale)), 1)
        base = gcd(pi, pj) / scale
        if base <= 0:
            return abs(t_i - t_j)
        phase = abs((t_i - t_j) % base)
        return min(phase, base - phase)

    def normalized_category(values: Dict[int, float]) -> float:
        """将某一类约束惩罚归一化到流粒度的均值。"""

        max_value = max(values.values(), default=0.0)
        if max_value <= 1e-12:
            return 0.0
        return sum(v / (max_value + 1e-12) for v in values.values()) / len(values)

    # 周期性/共享链路冲突惩罚。比较共享链路上的周期性发送相位，避免只
    # 检查首个周期实例而遗漏后续周期冲突。
    for i, fi in enumerate(delays):
        fid_i = int(fi['flow_id'])
        row_i = flow_rows.get(fid_i)
        period_i = float(row_i['period']) if row_i is not None and 'period' in row_i else 200.0
        hop_delay_i = calc_transmission_delay_ms(
            int(fi['size_bytes']), bandwidth_bps)
        edges_i = {
            edge: idx for idx, edge in enumerate(zip(fi['path'][:-1], fi['path'][1:]))
        }
        for j, fj in enumerate(delays):
            if i >= j:
                continue
            fid_j = int(fj['flow_id'])
            row_j = flow_rows.get(fid_j)
            period_j = float(row_j['period']) if row_j is not None and 'period' in row_j else 200.0
            hop_delay_j = calc_transmission_delay_ms(
                int(fj['size_bytes']), bandwidth_bps)
            edges_j = {
                edge: idx for idx, edge in enumerate(zip(fj['path'][:-1], fj['path'][1:]))
            }
            shared_edges = set(edges_i).intersection(edges_j)
            for edge in shared_edges:
                start_i = fi['start_ms'] + edges_i[edge] * hop_delay_i
                start_j = fj['start_ms'] + edges_j[edge] * hop_delay_j
                min_gap = max(hop_delay_i, hop_delay_j)
                distance = periodic_distance_ms(start_i, start_j, period_i, period_j)
                violation = max(0.0, min_gap - distance)
                periodic_penalty[fid_i] += violation
                periodic_penalty[fid_j] += violation

    # 顺序依赖惩罚。
    for fi in delays:
        for fj in delays:
            fid_i = int(fi['flow_id'])
            fid_j = int(fj['flow_id'])
            if fid_i == fid_j:
                continue
            rel = rel_value(fid_i, fid_j)
            if rel == 1:
                sequence_penalty[fid_i] += max(0.0, fi['end_ms'] - fj['start_ms'])

    # 协作同步惩罚。
    for i, fi in enumerate(delays):
        for j, fj in enumerate(delays):
            if i >= j:
                continue
            fid_i = int(fi['flow_id'])
            fid_j = int(fj['flow_id'])
            if rel_value(fid_i, fid_j) == 2:
                time_diff = abs(fi['end_ms'] - fj['end_ms'])
                violation = max(0.0, time_diff - delta_ms)
                collaboration_penalty[fid_i] += violation
                collaboration_penalty[fid_j] += violation

    return (
        normalized_category(periodic_penalty)
        + normalized_category(sequence_penalty)
        + normalized_category(collaboration_penalty)
    )


def calculate_success_rate(gcl: List[dict], total_flows: int) -> float:
    """根据给定 GCL 中出现的唯一 flow_id 数量计算调度成功率。"""
    scheduled_ids = {int(e['flow_id']) for e in gcl}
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
    校验最终 GCL，并仅保留满足全部约束的业务流。

    一条业务流只有在超周期内所有周期实例完整、端到端时延不超过 deadline、
    链路窗口不与其他流重叠，并且满足依赖/协作约束时，才被视为有效调度。

    返回：
        valid_gcl: 通过校验的业务流对应的 GCL 条目。
        report: 原始调度数量、有效调度数量以及各类失败原因统计。
    """
    empty_report = {
        'raw_scheduled': 0,
        'valid_scheduled': 0,
        'incomplete_flows': 0,
        'deadline_invalid': 0,
        'resource_invalid': 0,
        'dependency_invalid': 0,
        'collaboration_invalid': 0,
    }
    if not gcl:
        return [], empty_report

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

    # 检查每条已调度流是否覆盖超周期内所有应出现的周期实例。
    for _, row in flows_df.iterrows():
        fid = int(row['flow_id'])
        entries = entries_by_flow.get(fid, [])
        if not entries:
            continue

        path = _parse_path(row['path'])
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

    # 检查每条有向链路上的时间窗口是否冲突。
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
                    invalid.add(int(last_fid))
                    reasons['resource_invalid'].add(int(last_fid))
            if last_end is None or end > last_end:
                last_end = end
                last_fid = fid

    # 依赖校验采用迭代方式，直到不再产生新的无效流。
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
    """计算给定 GCL 中业务流的平均端到端时延。"""
    delays = calculate_delay(solution, flows_df, flow_index, bandwidth_bps)
    scheduled_ids = {int(e['flow_id']) for e in gcl}
    vals = [d['total_delay_ms'] for d in delays if d['flow_id'] in scheduled_ids]
    return float(np.mean(vals)) if vals else float('inf')


def make_objective_function(
    flows_df: pd.DataFrame,
    relationship_matrix: np.ndarray,
    flow_index: dict,
    lcm: float,
    bandwidth_bps: int = OFFLINE_BANDWIDTH_BPS,
    w_penalty: float = OBJ_W_PENALTY,
    w_failure: float = OBJ_W_FAILURE,
    w_delay: float = OBJ_W_DELAY,
    initial_link_schedule: Optional[Dict] = None,
):
    """
    构造传递给元启发式优化器的目标函数。

    参数：
        flows_df: 优化器使用的业务流表。
        relationship_matrix: DEP 依赖矩阵，用于约束惩罚和最终校验。
        flow_index: flow_id 到 solution 下标的映射。
        lcm: 调度超周期，单位 ms。
        bandwidth_bps: 链路带宽，单位 bit/s。
        w_penalty, w_failure, w_delay: 约束惩罚、失败率和时延比率三项权重。
        initial_link_schedule: 顺序调度时继承的已有链路占用表；None 表示空表。

    返回：
        可调用的 objective_function(solution) -> fitness。
    """
    def objective_function(solution: List[float]) -> float:
        """
        评价一组发送偏移量的调度质量。

        目标函数先生成候选 GCL，再执行完整约束校验，最后按论文中的失败率、
        时延比和约束惩罚三项加权得到优化器最小化的 fitness。
        """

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
        scheduled_ids = {int(e['flow_id']) for e in valid_gcl}
        delay_ratios = [
            d['total_delay_ms'] / max(d['deadline_ms'], 1e-9)
            for d in delays if d['flow_id'] in scheduled_ids
        ]
        d_ratio = float(np.mean(delay_ratios)) if delay_ratios else 1.0

        return (
            w_delay * d_ratio
            + w_failure * failure_rate
            + w_penalty * penalty
        )

    return objective_function
