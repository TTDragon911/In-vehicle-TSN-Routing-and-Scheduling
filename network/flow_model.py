"""
车载 TSN 流量模型。

这个文件只负责“流长什么样”和“如何按论文口径生成流”。路由路径由
data_generator 根据 topology 计算，调度由 offline/online 模块处理。

导师确认后的复现口径：
- 第三章输入流统一按 BE 流处理，截止时间约束相对弱化。
- 第四章优先处理动态事件；第三章调度失败的流可降级为 BE 后进入第四章。
- VCC 可以作为源/目的节点。
- 控制流只能由 ECU/ZCU 或 VCC 发出，目的节点只能是控制器。
"""

import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional


class TrafficClass(IntEnum):
    TC8 = 8
    TC7 = 7
    TC5 = 5
    TC4 = 4
    TC3 = 3
    TC2 = 2
    TC1 = 1


TC_TO_PRIORITY = {
    TrafficClass.TC8: 7,
    TrafficClass.TC7: 6,
    TrafficClass.TC5: 5,
    TrafficClass.TC4: 4,
    TrafficClass.TC3: 3,
    TrafficClass.TC2: 2,
    TrafficClass.TC1: 1,
}


# 参数范围按论文表 4-2 和车载业务语义整理。第三章虽然按 BE 处理，但仍保留
# 业务类型差异，使帧长、周期、路径压力接近论文场景。
SERVICE_PROFILES = {
    "control": {
        "tc": TrafficClass.TC1,
        "sizes": [64],
        "periods_ms": [5, 10, 20],
        "deadline_factor": 5.0,
        "priority": 1,
    },
    "camera": {
        "tc": TrafficClass.TC1,
        "sizes": [500, 1000, 1500],
        "periods_ms": [5, 10],
        "deadline_factor": 5.0,
        "priority": 1,
    },
    "radar": {
        "tc": TrafficClass.TC1,
        "sizes": [250, 500],
        "periods_ms": [5, 10],
        "deadline_factor": 5.0,
        "priority": 1,
    },
    "sensor": {
        "tc": TrafficClass.TC1,
        "sizes": [64, 128],
        "periods_ms": [5, 10, 20],
        "deadline_factor": 5.0,
        "priority": 1,
    },
    "be": {
        "tc": TrafficClass.TC1,
        "sizes": [64, 128, 256, 512, 1000, 1500],
        "periods_ms": [20, 50, 100, 200],
        "deadline_factor": 5.0,
        "priority": 1,
    },
}


@dataclass
class Flow:
    """一条端到端数据流，离线实验用 ms，在线实验用 us。"""

    flow_id: int
    src: int
    dst: int
    size_bytes: int
    tc: TrafficClass
    priority: int
    service_type: str = "be"
    traffic_kind: str = "BE"
    period_ms: Optional[float] = None
    deadline_ms: Optional[float] = None
    period_us: Optional[int] = None
    deadline_us: Optional[int] = None
    path: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "flow_id": self.flow_id,
            "src": self.src,
            "dst": self.dst,
            "size": self.size_bytes,
            "period": self.period_ms,
            "deadline": self.deadline_ms,
            "priority": self.priority,
            "path": str(self.path) if self.path else "[]",
            "tc": self.tc.value,
            "service_type": self.service_type,
            "traffic_kind": self.traffic_kind,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Flow":
        import ast

        tc_val = d.get("tc", TrafficClass.TC1.value)
        try:
            tc = TrafficClass(int(tc_val))
        except ValueError:
            tc = TrafficClass.TC1

        path = []
        if d.get("path") and str(d["path"]) not in ("[]", "nan", ""):
            try:
                path = ast.literal_eval(str(d["path"]))
            except Exception:
                path = []

        period = d.get("period")
        deadline = d.get("deadline")
        return cls(
            flow_id=int(d["flow_id"]),
            src=int(d["src"]),
            dst=int(d["dst"]),
            size_bytes=int(d["size"]),
            tc=tc,
            priority=int(d.get("priority", 1)),
            service_type=str(d.get("service_type", "be")),
            traffic_kind=str(d.get("traffic_kind", d.get("type", "BE"))),
            period_ms=float(period) if period not in (None, "") else None,
            deadline_ms=float(deadline) if deadline not in (None, "") else None,
            period_us=int(float(period) * 1000) if period not in (None, "") else None,
            deadline_us=int(float(deadline) * 1000) if deadline not in (None, "") else None,
            path=path,
        )


def _weighted_choice(rng: random.Random, weights: dict) -> str:
    labels = list(weights.keys())
    values = [float(weights[k]) for k in labels]
    return rng.choices(labels, weights=values, k=1)[0]


def _pick_src_dst(service_type: str, all_nodes: List[int], rng: random.Random, graph=None):
    if service_type == "control" and graph is not None:
        from network.topology import get_control_destinations, get_control_sources

        src_pool = get_control_sources(graph)
        dst_pool = get_control_destinations(graph)
        src = rng.choice(src_pool)
        dst_choices = [node for node in dst_pool if node != src]
        dst = rng.choice(dst_choices or dst_pool)
        return int(src), int(dst)

    src, dst = rng.sample(all_nodes, 2)
    return int(src), int(dst)


def generate_random_flows(
    n: int,
    end_systems: List[int],
    tc_weights: Optional[dict] = None,
    seed: Optional[int] = None,
    profile: Optional[dict] = None,
    graph=None,
) -> List[Flow]:
    """
    按论文复现实验口径生成第三章静态流集合。

    参数名 end_systems 为了兼容旧调用保留；在 thesis profile 下它实际代表
    “允许作为普通业务端点的节点池”，其中可以包含 VCC 和 ZCU。
    """
    rng = random.Random(seed)

    if profile is None:
        service_weights = {"camera": 0.35, "radar": 0.25, "sensor": 0.15, "control": 0.15, "be": 0.10}
        traffic_kind = "BE"
        deadline_relax = 5.0
    else:
        service_weights = profile.get("service_weights", {})
        traffic_kind = profile.get("chapter3_traffic_kind", "BE")
        deadline_relax = float(profile.get("chapter3_deadline_relax", 5.0))

    flows: List[Flow] = []
    for i in range(n):
        service_type = _weighted_choice(rng, service_weights)
        prof = SERVICE_PROFILES.get(service_type, SERVICE_PROFILES["be"])
        size = int(rng.choice(prof["sizes"]))
        period = int(rng.choice(prof["periods_ms"]))
        deadline = float(period) * float(prof.get("deadline_factor", deadline_relax))
        src, dst = _pick_src_dst(service_type, end_systems, rng, graph=graph)

        flows.append(
            Flow(
                flow_id=i,
                src=src,
                dst=dst,
                size_bytes=size,
                tc=prof["tc"],
                priority=int(prof.get("priority", 1)),
                service_type=service_type,
                traffic_kind=traffic_kind,
                period_ms=float(period),
                deadline_ms=float(deadline),
                period_us=period * 1000,
                deadline_us=int(deadline * 1000),
            )
        )

    return flows


def get_baseline_static_flows() -> List[Flow]:
    """固定小规模基准流，主要用于快速调试和第四章初始状态构建。"""
    from network.topology import (
        VCC,
        ZCU_FL,
        ZCU_FR,
        ZCU_ML,
        ZCU_MR,
        ZCU_RL,
        ZCU_RR,
    )

    controllers = [ZCU_FR, ZCU_MR, ZCU_RR, ZCU_FL, ZCU_ML, ZCU_RL]
    flows = []
    for fid, dst in enumerate(controllers):
        flows.append(
            Flow(
                flow_id=fid,
                src=VCC,
                dst=dst,
                size_bytes=64,
                tc=TrafficClass.TC1,
                priority=1,
                service_type="control",
                traffic_kind="BE",
                period_ms=20.0,
                deadline_ms=100.0,
                period_us=20000,
                deadline_us=100000,
            )
        )
    return flows


def generate_burst_tt_flow(flow_id: int, end_systems: List[int], rng) -> dict:
    """生成第四章动态突发 TT 流，仍保留强截止时间约束。"""
    src, dst = rng.choice(end_systems, 2, replace=False).tolist()
    if rng.random() < 0.6:
        size = 64
        period_ms = int(rng.choice([5, 10, 20]))
        priority = 7
    else:
        size = int(rng.choice([250, 500, 1000, 1500]))
        period_ms = int(rng.choice([5, 10]))
        priority = 6
    return {
        "flow_id": flow_id,
        "type": "TT",
        "src": int(src),
        "dst": int(dst),
        "size_bytes": size,
        "period_us": period_ms * 1000,
        "deadline_us": 1000,
        "priority": priority,
    }


def generate_burst_be_flow(flow_id: int, end_systems: List[int], rng) -> dict:
    """生成第四章动态 BE 流：零星触发，不设置严格 deadline。"""
    src, dst = rng.choice(end_systems, 2, replace=False).tolist()
    return {
        "flow_id": flow_id,
        "type": "BE",
        "src": int(src),
        "dst": int(dst),
        "size_bytes": int(rng.choice([64, 128, 256, 512, 1000, 1500])),
        "period_us": None,
        "deadline_us": None,
        "priority": 1,
    }
