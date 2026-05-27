"""
TSN协议仿真模型

  1. 节点模型：每个交换机端口拥有8个优先级队列（IEEE 802.1Q），
     时间感知整形器（TAS，IEEE 802.1Qbv）通过GCL控制各队列门控开关。
  2. 包模型：以太网帧 = MAC头(14B) + VLAN标签(4B) + 有效载荷 + FCS(4B) + IFG(12B)。
     最小帧64B，最大帧1518B（含VLAN为1522B）。
  3. 接入协议：IEEE 802.1Qbv时间感知整形，GCL周期性开关各优先级队列门控，
     保证TT流在专属时隙内无竞争传输。

GCL条目格式：
  (flow_id, link_u, link_v, start_ms, end_ms)  — 离线调度单位ms
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (ETH_HEADER_BYTES, VLAN_TAG_BYTES, ETH_FCS_BYTES,
                    ETH_IFG_BYTES, ETH_OVERHEAD_BYTES,
                    ETH_MIN_PAYLOAD, ETH_MAX_PAYLOAD,
                    N_QUEUES, GUARD_BAND_US, GCL_SLOT_US,
                    BW_BACKBONE_BPS)
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


# ── 以太网帧模型 ─────────────────────────────────────────────────
@dataclass
class EthernetFrame:
    """
    IEEE 802.3 以太网帧（含802.1Q VLAN标签）

    在TSN中，每条流对应一类周期性以太网帧：
      - 帧包含源/目的MAC、VLAN标签（含PCP优先级位）和有效载荷
      - 帧大小 = payload + ETH_OVERHEAD_BYTES
    """
    payload_bytes: int      # 有效载荷（应用数据）
    priority: int = 0       # IEEE 802.1Q PCP（0-7），越高越优先
    vlan_id: int = 1        # VLAN ID（车载网络通常为单VLAN）

    @property
    def total_bytes(self) -> int:
        """帧总字节数（含所有头部和校验）"""
        payload = max(self.payload_bytes, ETH_MIN_PAYLOAD)  # 最小帧填充
        return payload + ETH_OVERHEAD_BYTES

    @property
    def total_bits(self) -> int:
        """返回实际参与链路传输时间计算的总 bit 数。"""

        return self.total_bytes * 8

    def transmission_time_us(self, bandwidth_bps: int = BW_BACKBONE_BPS) -> float:
        """帧在给定带宽链路上的传输时间（μs）"""
        return self.total_bits / bandwidth_bps * 1_000_000

    def __repr__(self):
        return (f"EthernetFrame(payload={self.payload_bytes}B, "
                f"total={self.total_bytes}B, PCP={self.priority})")


def calc_frame_transmission_us(payload_bytes: int,
                                bandwidth_bps: int = BW_BACKBONE_BPS) -> float:
    """
    计算以太网帧传输时间（μs），含帧开销。

    注意：与简单的 payload*8/bandwidth 相比，
    此函数加入了MAC头、VLAN标签、FCS和帧间隙开销，
    使仿真结果更接近真实网络行为。
    """
    frame = EthernetFrame(payload_bytes)
    return frame.transmission_time_us(bandwidth_bps)


def calc_transmission_us(size_bytes: int, bandwidth_bps: int) -> int:
    """
    计算帧传输时间（μs，向上取整）。
    兼容在线调度模块的调用接口。
    """
    import math
    payload = max(size_bytes, ETH_MIN_PAYLOAD)
    total_bytes = payload + ETH_OVERHEAD_BYTES
    total_bits  = total_bytes * 8
    return max(1, math.ceil(total_bits / bandwidth_bps * 1_000_000))


# ── 交换机端口队列模型 ────────────────────────────────────────────
@dataclass
class PortQueue:
    """
    IEEE 802.1Q交换机端口优先级队列

    TSN交换机每个物理端口维护N_QUEUES=8个队列，
    优先级7(TC8)为最高优先级，优先级0为最低。
    时间感知整形器（TAS）通过GCL控制各队列门控。
    """
    priority: int           # 队列优先级（0-7）
    max_frame_size: int = ETH_MAX_PAYLOAD + ETH_OVERHEAD_BYTES

    # 队列积压（字节，用于性能分析）
    backlog_bytes: int = 0
    frames_enqueued: int = 0
    frames_dropped: int = 0


@dataclass
class SwitchPort:
    """
    TSN交换机端口模型（含8个优先级队列 + TAS门控）

    IEEE 802.1Qbv定义：门控列表（GCL）为时间表，
    每个时隙指定哪些优先级队列的门为开（Open）或关（Close）。
    保护带（Guard Band）防止过长帧跨越时隙边界。
    """
    node_id: int
    port_id: int
    bandwidth_bps: int = BW_BACKBONE_BPS
    guard_band_us: float = GUARD_BAND_US

    queues: List[PortQueue] = field(default_factory=lambda: [
        PortQueue(priority=p) for p in range(N_QUEUES)
    ])

    # GCL：{time_slot: set(open_queue_priorities)}
    gcl: Dict[float, set] = field(default_factory=dict)


# ── GCL数据结构 ──────────────────────────────────────────────────
@dataclass
class GCLEntry:
    """
    门控控制列表条目（IEEE 802.1Qbv）

    记录某条流在某条链路上某时段内的传输窗口，
    满足：start_ms到end_ms期间该链路门控为Open（对应该流优先级队列）。
    """
    flow_id:    int
    link_u:     int         # 链路起点
    link_v:     int         # 链路终点
    start_ms:   float       # 窗口开始时间（ms，离线调度）
    end_ms:     float       # 窗口结束时间（ms）
    priority:   int = 6     # 对应队列优先级

    @property
    def duration_ms(self) -> float:
        """返回该门控窗口的持续时间，单位为 ms。"""

        return self.end_ms - self.start_ms


class GCLSchedule:
    """
    完整GCL调度结果。

    维护每条链路的时隙占用列表，支持冲突检测。
    对应IEEE 802.1Qbv的全局GCL视图。
    """

    def __init__(self):
        self._entries: List[GCLEntry] = []
        # {(u,v): [(start_ms, end_ms, flow_id), ...]}
        self._link_schedule: Dict[Tuple, List] = {}

    def add_entry(self, entry: GCLEntry) -> None:
        """追加一条 GCL 记录，并同步维护按链路索引的占用表。"""

        self._entries.append(entry)
        key = (entry.link_u, entry.link_v)
        self._link_schedule.setdefault(key, []).append(
            (entry.start_ms, entry.end_ms, entry.flow_id)
        )

    def is_conflict(self, u: int, v: int,
                    start_ms: float, end_ms: float) -> bool:
        """检查时隙是否与已分配时隙冲突"""
        for (s, e, _) in self._link_schedule.get((u, v), []):
            if not (end_ms <= s or start_ms >= e):
                return True
        return False

    def get_entries(self) -> List[GCLEntry]:
        """返回当前调度表中的全部 GCL 条目副本。"""

        return list(self._entries)

    def to_list(self) -> List[dict]:
        """转换为实验结果与脚本导出使用的字典列表格式。"""

        return [{'flow_id': e.flow_id, 'start_segment': e.link_u,
                 'end_segment': e.link_v,
                 'start_time_ms': e.start_ms, 'end_time_ms': e.end_ms}
                for e in self._entries]

    def get_scheduled_flow_ids(self) -> set:
        """返回至少拥有一个 GCL 窗口的业务流编号集合。"""

        return {e.flow_id for e in self._entries}

    def link_utilization(self, u: int, v: int, lcm_ms: float) -> float:
        """链路利用率（占超周期的比例）"""
        total = sum(e - s for (s, e, _) in self._link_schedule.get((u, v), []))
        return total / lcm_ms if lcm_ms > 0 else 0.0


# ── 端到端延迟计算 ────────────────────────────────────────────────
def calc_e2e_delay_ms(path: List[int], payload_bytes: int,
                      G, start_time_ms: float = 0.0) -> float:
    """
    计算流的端到端延迟（ms）。

    包含：传输延迟 + 传播延迟 + 节点处理延迟
    注意：链路属性中的传播延迟和处理延迟以微秒为单位，函数内部统一换算为 ms。
    """
    total_delay_ms = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if not G.has_edge(u, v):
            return float('inf')
        bw = G[u][v].get('bandwidth', BW_BACKBONE_BPS)
        # 传输延迟
        trans_us = calc_frame_transmission_us(payload_bytes, bw)
        total_delay_ms += trans_us / 1000.0
        # 传播延迟
        prop_us = G[u][v].get('prop_delay_us', 0.0)
        total_delay_ms += prop_us / 1000.0
        # 处理延迟
        proc_us = G[u][v].get('proc_delay_us', 0.0)
        total_delay_ms += proc_us / 1000.0
    return total_delay_ms


def verify_gcl_schedule(gcl: GCLSchedule, flows_df,
                        bandwidth_bps: int, lcm_ms: float) -> dict:
    """
    GCL调度结果的基础一致性验证。

    当前函数仅检查同一有向链路上的时间窗口重叠，并统计已调度流数量与
    GCL条目数量。第三章论文实验中的完整约束检查（逐跳时序、截止时间、
    依赖关系与超周期边界）由 scheduling.offline.gcl_optimizer 中的
    validate_gcl_constraints 和指标采集逻辑完成，避免在此处形成重复且
    口径不一致的验证实现。

    Returns:
        {'n_conflicts': int, 'scheduled_flows': int,
         'total_gcl_entries': int}
    """
    n_conflicts = 0
    check_schedule: Dict[Tuple, List] = {}
    for e in gcl.get_entries():
        key = (e.link_u, e.link_v)
        for (s, en, _) in check_schedule.get(key, []):
            if not (e.end_ms <= s or e.start_ms >= en):
                n_conflicts += 1
        check_schedule.setdefault(key, []).append(
            (e.start_ms, e.end_ms, e.flow_id)
        )

    return {
        'n_conflicts': n_conflicts,
        'scheduled_flows': len(gcl.get_scheduled_flow_ids()),
        'total_gcl_entries': len(gcl.get_entries()),
    }
