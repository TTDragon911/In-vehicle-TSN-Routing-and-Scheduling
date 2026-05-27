"""
SlotMatrix：链路时隙占用管理

在线调度的核心数据结构，追踪每条链路在每个时刻的占用情况。
支持分配、释放、冲突检测，以及用于故障恢复的流级释放。

所有时间单位：微秒（μs），与第四章在线调度一致。
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from network.tsn_protocol import calc_transmission_us
from config import BW_BACKBONE_BPS, PHI_FIXED
from scheduling.online.time_offset import offset_index_to_us
from typing import Dict, List, Tuple, Optional


class SlotMatrix:
    """
    链路时隙矩阵（占用区间列表）。

    每条链路维护一个 (start_us, end_us) 区间列表，
    调度时检测新区间是否与已有区间冲突（overlap检测）。
    支持流级释放，用于链路故障后的重调度。

    物理含义对应IEEE 802.1Qbv GCL的时间窗口分配。
    """

    def __init__(self):
        # {(u, v): [(start_us, end_us), ...]}  — 无向边用min排序key
        self.occupancy: Dict[Tuple, List[Tuple]] = {}
        # {flow_id: [(edge, start_us, end_us), ...]}  — 用于流级释放
        self._flow_records: Dict[int, List[Tuple]] = {}

    def _key(self, edge: Tuple[int, int]) -> Tuple:
        """
        归一化链路键。

        在线 SlotMatrix 将双向物理链路视为同一资源，故障释放和冲突检测均以
        排序后的无向键进行索引。
        """

        return tuple(sorted(edge))

    def is_conflict(self, edge: Tuple, start_us: float, end_us: float) -> bool:
        """检查区间[start_us, end_us)是否与此链路已有占用冲突"""
        key = self._key(edge)
        for (s, e) in self.occupancy.get(key, []):
            if not (end_us <= s or start_us >= e):
                return True
        return False

    def allocate(self, edge: Tuple, start_us: float, end_us: float,
                 flow_id: Optional[int] = None) -> None:
        """分配时隙，可选传入flow_id以支持后续按流释放"""
        key = self._key(edge)
        self.occupancy.setdefault(key, []).append((start_us, end_us))
        if flow_id is not None:
            self._flow_records.setdefault(flow_id, []).append((edge, start_us, end_us))

    def release_flow(self, flow_id: int,
                     flow_schedule: Optional[dict] = None) -> None:
        """
        释放指定流占用的所有时隙。

        支持两种调用方式：
          1. 仅传flow_id：使用内部记录（需allocate时传入flow_id）
          2. 传flow_schedule dict（兼容旧接口）
        """
        if flow_id in self._flow_records:
            for (edge, s, e) in self._flow_records.pop(flow_id):
                key = self._key(edge)
                try:
                    self.occupancy[key].remove((s, e))
                except (KeyError, ValueError):
                    pass
            return

        # 兼容旧接口：flow_schedule = {flow_id: [(edge, s, e), ...]}
        if flow_schedule and flow_id in flow_schedule:
            for (edge, s, e) in flow_schedule[flow_id]:
                key = self._key(edge)
                try:
                    self.occupancy[key].remove((s, e))
                except (KeyError, ValueError):
                    pass

    def release_all_flows(self, flow_ids: List[int]) -> None:
        """批量释放多条流"""
        for fid in flow_ids:
            self.release_flow(fid)

    def copy(self) -> 'SlotMatrix':
        """深拷贝（实验框架中为每个方法创建独立副本）"""
        m = SlotMatrix()
        for k, v in self.occupancy.items():
            m.occupancy[k] = list(v)
        for k, v in self._flow_records.items():
            m._flow_records[k] = list(v)
        return m

    def stats(self) -> dict:
        """返回当前占用链路、占用窗口和已跟踪流数量的摘要。"""

        return {
            'n_links_occupied': len(self.occupancy),
            'n_slots_total': sum(len(v) for v in self.occupancy.values()),
            'n_tracked_flows': len(self._flow_records),
        }

    def link_load(self, edge: Tuple) -> int:
        """返回链路当前分配的时隙区间数（衡量负载）"""
        return len(self.occupancy.get(self._key(edge), []))


def build_initial_slot_matrix(flows: List[dict], G) -> Tuple['SlotMatrix', dict]:
    """
    根据已知路径为静态流构建初始SlotMatrix。

    对每条流，从delta=0开始试分配，找到第一个无冲突的发送时间。
    当未加载第三章导出的GCL初始状态时，本函数作为降级构造方式，
    用确定性的最早可行插入结果近似静态流的已有时隙占用。

    Returns:
        slot_matrix: 含初始静态流时隙分配的SlotMatrix
        scheduled_info: {flow_id: {path, start_us, end_us, records}}
    """
    slot_matrix = SlotMatrix()
    scheduled_info = {}

    for flow in flows:
        path      = flow.get('path', [])
        size      = flow.get('size_bytes', 64)
        period_us = flow.get('period_us') or 10000

        if len(path) < 2:
            continue

        # 在一个周期内枚举 PHI_FIXED 个候选偏移，使降级构造方式与
        # 第四章动作离散化口径保持一致。
        max_delta = PHI_FIXED
        allocated = False

        for delta_idx in range(max_delta):
            delta = offset_index_to_us(flow, delta_idx, max_delta)
            cur = float(delta)
            conflict = False
            records = []

            for i in range(len(path) - 1):
                edge = (path[i], path[i + 1])
                if not G.has_edge(*edge):
                    conflict = True
                    break
                bw    = G[path[i]][path[i + 1]].get('bandwidth', BW_BACKBONE_BPS)
                trans = calc_transmission_us(size, bw)
                end_t = cur + trans
                if slot_matrix.is_conflict(edge, cur, end_t):
                    conflict = True
                    break
                records.append((edge, cur, end_t))
                cur = end_t

            if not conflict and records:
                for (edge, s, e) in records:
                    slot_matrix.allocate(edge, s, e, flow_id=flow['flow_id'])
                scheduled_info[flow['flow_id']] = {
                    'path':     path,
                    'start_us': float(delta),
                    'end_us':   cur,
                    'records':  records,
                }
                allocated = True
                break

    n_total = len(flows)
    n_ok = len(scheduled_info)
    print(f"[SlotMatrix初始化] {n_ok}/{n_total} 条静态流分配成功")
    return slot_matrix, scheduled_info
