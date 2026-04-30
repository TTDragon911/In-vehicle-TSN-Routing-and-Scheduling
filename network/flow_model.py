"""
车载TSN流量模型

交通类别（Traffic Class）定义参考论文表2-2和表2-3：
  TC8: 安全关键控制  — 周期≤20ms, E2E≤1ms,  不允许丢失, 优先级=7
  TC7: 安全关键感知  — 周期≤10ms, E2E≤1ms,  不允许丢失, 优先级=6
  TC5: 网络管理     — 周期1~50ms,          允许丢失,   优先级=5
  TC4: 事件触发消息  — 事件型,    E2E≤10ms, 允许丢失,   优先级=4
  TC3: 一般控制     — 周期≤200ms, E2E≤50ms, 允许丢失,   优先级=3
  TC2: 普通媒体     — 周期依传感器, E2E≤300ms,允许丢失,  优先级=2
  TC1: 尽力而为     — 事件型,               允许丢失,   优先级=1

帧大小参考表4-2：
  TT控制流: ≤64字节
  TT媒体流: ≤1500字节
  BE流:     ≤1500字节
"""

import random
import numpy as np
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional

# ── 交通类别枚举 ─────────────────────────────────────────────────
class TrafficClass(IntEnum):
    TC8 = 8   # 安全关键控制（制动/转向）
    TC7 = 7   # 安全关键感知（雷达/摄像头）
    TC5 = 5   # 网络管理
    TC4 = 4   # 事件触发消息
    TC3 = 3   # 一般控制
    TC2 = 2   # 普通媒体
    TC1 = 1   # 尽力而为BE

# IEEE 802.1Q优先级映射（PCP位）
TC_TO_PRIORITY = {
    TrafficClass.TC8: 7,
    TrafficClass.TC7: 6,
    TrafficClass.TC5: 5,
    TrafficClass.TC4: 4,
    TrafficClass.TC3: 3,
    TrafficClass.TC2: 2,
    TrafficClass.TC1: 1,
}

# 各TC的典型参数范围（离线调度单位: ms; 在线调度需×1000转为μs）
# 格式: (min_period_ms, max_period_ms, max_deadline_ms, size_bytes_options, loss_tolerant)
TC_PROFILE = {
    TrafficClass.TC8: (5,  20,  1,   [64],              False),
    TrafficClass.TC7: (5,  10,  1,   [250, 500, 1000, 1500], False),
    TrafficClass.TC5: (1,  50,  10,  [64, 128],          True),
    TrafficClass.TC4: (20, 100, 10,  [64, 128],          True),
    TrafficClass.TC3: (50, 200, 50,  [64, 128, 256],     True),
    TrafficClass.TC2: (10, 40,  300, [512, 1000, 1500],  True),
    TrafficClass.TC1: (100,500, None,[64, 128, 512, 1500], True),
}

# 典型周期值（ms），为使超周期可控，应取倍数关系
CANONICAL_PERIODS_MS = {
    TrafficClass.TC8: [5, 10, 20],
    TrafficClass.TC7: [5, 10],
    TrafficClass.TC5: [20, 50, 100],
    TrafficClass.TC4: [20, 50, 100],
    TrafficClass.TC3: [100, 200],
    TrafficClass.TC2: [20, 40],    # 25fps/50fps采样率
    TrafficClass.TC1: [200, 500],
}


@dataclass
class Flow:
    """
    TSN流描述符

    离线调度字段（Chapter 3，单位ms）：
      period_ms, deadline_ms

    在线调度字段（Chapter 4，单位μs）：
      period_us, deadline_us

    两种场景共用 flow_id, src, dst, size_bytes, priority, tc
    """
    flow_id:    int
    src:        int             # 源端系统节点ID
    dst:        int             # 目的端系统节点ID
    size_bytes: int             # 有效载荷大小（不含以太网头）
    tc:         TrafficClass    # 交通类别
    priority:   int             # IEEE 802.1Q PCP优先级（0-7）

    # 离线调度（ms）
    period_ms:   Optional[float] = None
    deadline_ms: Optional[float] = None

    # 在线调度（μs）
    period_us:   Optional[int]   = None
    deadline_us: Optional[int]   = None

    # 路由路径（有序节点列表）
    path: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'flow_id':    self.flow_id,
            'src':        self.src,
            'dst':        self.dst,
            'size':       self.size_bytes,
            'period':     self.period_ms,
            'deadline':   self.deadline_ms,
            'priority':   self.priority,
            'path':       str(self.path) if self.path else '[]',
            'tc':         self.tc.value,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'Flow':
        import ast
        tc_val = d.get('tc', TrafficClass.TC7.value)
        try:
            tc = TrafficClass(int(tc_val))
        except ValueError:
            tc = TrafficClass.TC7
        path = []
        if d.get('path') and str(d['path']) not in ('[]', 'nan', ''):
            try:
                path = ast.literal_eval(str(d['path']))
            except Exception:
                path = []
        return cls(
            flow_id=int(d['flow_id']),
            src=int(d['src']),
            dst=int(d['dst']),
            size_bytes=int(d['size']),
            tc=tc,
            priority=int(d.get('priority', 6)),
            period_ms=float(d['period']) if d.get('period') else None,
            deadline_ms=float(d['deadline']) if d.get('deadline') else None,
            period_us=int(float(d['period']) * 1000) if d.get('period') else None,
            deadline_us=int(float(d['deadline']) * 1000) if d.get('deadline') else None,
            path=path,
        )


# ── 固定拓扑下的基准静态流集 ─────────────────────────────────────
def get_baseline_static_flows() -> List[Flow]:
    """
    返回基于论文图4所描述车载网络拓扑的基准静态流集。
    所有流均为端系统向VCC上报数据，或VCC向执行器下发命令。
    周期设计为5ms倍数，确保超周期=200ms。
    """
    from network.topology import (
        VCC,
        Camera_FR, Radar_FR, Sensor_Speed,
        Camera_MR, Radar_RR, Camera_RR,
        Camera_FL, Radar_FL, Sensor_Alt,
        Camera_ML, Actuator_Brake, Radar_RL,
    )
    flows = []
    fid = 0

    # 摄像头流 → VCC (TC7, 1500B, 10ms, 1ms deadline)
    for cam in [Camera_FR, Camera_MR, Camera_RR, Camera_FL, Camera_ML]:
        flows.append(Flow(
            flow_id=fid, src=cam, dst=VCC,
            size_bytes=1500, tc=TrafficClass.TC7, priority=6,
            period_ms=10.0, deadline_ms=1.0,
            period_us=10000, deadline_us=1000,
        ))
        fid += 1

    # 毫米波雷达 → VCC (TC7, 250B, 10ms, 1ms)
    for radar in [Radar_FR, Radar_RR, Radar_FL, Radar_RL]:
        flows.append(Flow(
            flow_id=fid, src=radar, dst=VCC,
            size_bytes=250, tc=TrafficClass.TC7, priority=6,
            period_ms=10.0, deadline_ms=1.0,
            period_us=10000, deadline_us=1000,
        ))
        fid += 1

    # 速度传感器 → VCC (TC8, 64B, 5ms, 1ms)
    flows.append(Flow(
        flow_id=fid, src=Sensor_Speed, dst=VCC,
        size_bytes=64, tc=TrafficClass.TC8, priority=7,
        period_ms=5.0, deadline_ms=1.0,
        period_us=5000, deadline_us=1000,
    ))
    fid += 1

    # 高度/悬架传感器 → VCC (TC8, 64B, 5ms, 1ms)
    flows.append(Flow(
        flow_id=fid, src=Sensor_Alt, dst=VCC,
        size_bytes=64, tc=TrafficClass.TC8, priority=7,
        period_ms=5.0, deadline_ms=1.0,
        period_us=5000, deadline_us=1000,
    ))
    fid += 1

    # VCC → 制动执行器 (TC8, 64B, 5ms, 1ms) — 控制下行
    flows.append(Flow(
        flow_id=fid, src=VCC, dst=Actuator_Brake,
        size_bytes=64, tc=TrafficClass.TC8, priority=7,
        period_ms=5.0, deadline_ms=1.0,
        period_us=5000, deadline_us=1000,
    ))
    fid += 1

    return flows


def generate_random_flows(
    n: int,
    end_systems: List[int],
    tc_weights: Optional[dict] = None,
    seed: Optional[int] = None,
) -> List[Flow]:
    """
    随机生成N条流（用于Chapter 3可扩展性实验）。

    Args:
        n: 流数量
        end_systems: 可用终端节点列表
        tc_weights: {TrafficClass: 概率权重}，默认TC7/TC8为主
        seed: 随机种子

    Returns:
        Flow列表（无路径，由路由模块填充）
    """
    rng = random.Random(seed)

    if tc_weights is None:
        # 车载网络以安全关键流为主
        tc_weights = {
            TrafficClass.TC8: 0.20,
            TrafficClass.TC7: 0.40,
            TrafficClass.TC5: 0.05,
            TrafficClass.TC4: 0.05,
            TrafficClass.TC3: 0.10,
            TrafficClass.TC2: 0.15,
            TrafficClass.TC1: 0.05,
        }

    tcs    = list(tc_weights.keys())
    probs  = [tc_weights[tc] for tc in tcs]
    total  = sum(probs)
    probs  = [p / total for p in probs]

    flows = []
    for i in range(n):
        tc = rng.choices(tcs, weights=probs)[0]
        _, _, max_dl, size_opts, _ = TC_PROFILE[tc]
        size = rng.choice(size_opts)
        period_choices = CANONICAL_PERIODS_MS[tc]
        period = rng.choice(period_choices)
        deadline = min(period, max_dl) if max_dl else period

        # 随机选取不同源目
        src, dst = rng.sample(end_systems, 2)

        flows.append(Flow(
            flow_id=i, src=src, dst=dst,
            size_bytes=size, tc=tc,
            priority=TC_TO_PRIORITY[tc],
            period_ms=float(period),
            deadline_ms=float(deadline),
            period_us=int(period * 1000),
            deadline_us=int(deadline * 1000),
        ))

    return flows


def generate_burst_tt_flow(flow_id: int, end_systems: List[int], rng) -> dict:
    """
    生成突发TT流（在线场景，单位μs）
    参考表4-2：安全关键TT流
    """
    src, dst = rng.choice(end_systems, 2, replace=False).tolist()
    if rng.random() < 0.6:   # TC8：控制流
        size = 64
        period_ms = int(rng.choice([5, 10, 20]))
        priority  = 7
    else:                     # TC7：感知媒体流
        size = int(rng.choice([250, 500, 1000, 1500]))
        period_ms = int(rng.choice([5, 10]))
        priority  = 6
    return {
        'flow_id':    flow_id,
        'type':       'TT',
        'src':        int(src),
        'dst':        int(dst),
        'size_bytes': size,
        'period_us':  period_ms * 1000,
        'deadline_us': period_ms * 1000,   # deadline = period（TT流）
        'priority':   priority,
    }


def generate_burst_be_flow(flow_id: int, end_systems: List[int], rng) -> dict:
    """
    生成突发BE流（在线场景，单位μs）
    参考表4-2：BE流 ≤1500字节，零星触发
    """
    src, dst = rng.choice(end_systems, 2, replace=False).tolist()
    return {
        'flow_id':    flow_id,
        'type':       'BE',
        'src':        int(src),
        'dst':        int(dst),
        'size_bytes': int(rng.choice([64, 128, 256, 512, 1000, 1500])),
        'period_us':  None,
        'deadline_us': None,
        'priority':   1,
    }
