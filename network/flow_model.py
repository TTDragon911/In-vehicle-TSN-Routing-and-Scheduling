"""
车载 TSN 流量模型。

这个文件只负责定义数据流字段，以及生成 TT 流和
第四章动态 TT/BE 流。路由路径由 data_generator 根据 topology 计算，
离线/在线调度由 scheduling 模块处理。

"""

import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional


class TrafficClass(IntEnum):
    """IEEE 802.1Q 优先级语义下的业务类别枚举。"""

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


SERVICE_PROFILES = {
    "control": {
        "tc": TrafficClass.TC8,
        "sizes": [32, 48, 64],
        "periods_ms": [5, 10, 20],
        "deadlines_ms": [1.0],
        "priority": 7,
    },
    "camera": {
        "tc": TrafficClass.TC7,
        "sizes": [500, 1000, 1500],
        "periods_ms": [10, 20],
        "deadlines_ms": [5.0, 10.0],
        "priority": 6,
    },
    "radar": {
        "tc": TrafficClass.TC7,
        "sizes": [250, 500],
        "periods_ms": [5, 10],
        "deadlines_ms": [2.0, 5.0],
        "priority": 6,
    },
    "sensor": {
        "tc": TrafficClass.TC8,
        "sizes": [64, 128, 250],
        "periods_ms": [5, 10, 20],
        "deadlines_ms": [2.0, 5.0, 10.0],
        "priority": 7,
    },
    "periodic_tt": {
        "tc": TrafficClass.TC5,
        "sizes": [64, 128, 256, 512, 1000, 1500],
        "periods_ms": [20, 50, 100, 200],
        "deadlines_ms": [10.0, 20.0, 50.0, 100.0],
        "priority": 5,
    },
    "be": {
        "tc": TrafficClass.TC1,
        "sizes": [64, 128, 256, 512, 1000, 1500],
        "periods_ms": [],
        "deadlines_ms": [],
        "priority": 1,
    },
}


@dataclass
class Flow:
    """一条端到端数据流。"""

    flow_id: int
    src: int
    dst: int
    size_bytes: int
    tc: TrafficClass
    priority: int
    service_type: str = "be"
    traffic_kind: str = "TT"
    period_ms: Optional[float] = None
    deadline_ms: Optional[float] = None
    period_us: Optional[int] = None
    deadline_us: Optional[int] = None
    path: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转换为实验 CSV 与调度模块统一使用的字典字段。"""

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
        """从 CSV/JSON 读取后的字典恢复为 Flow 对象。"""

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
            traffic_kind=str(d.get("traffic_kind", d.get("type", "TT"))),
            period_ms=float(period) if period not in (None, "") else None,
            deadline_ms=float(deadline) if deadline not in (None, "") else None,
            period_us=int(float(period) * 1000) if period not in (None, "") else None,
            deadline_us=int(float(deadline) * 1000) if deadline not in (None, "") else None,
            path=path,
        )


def _weighted_choice(rng: random.Random, weights: dict) -> str:
    """按给定权重抽取业务类型，用于保持仿真场景中的业务比例。"""

    labels = list(weights.keys())
    values = [float(weights[k]) for k in labels]
    return rng.choices(labels, weights=values, k=1)[0]


def _sample_period_deadline(rng: random.Random, prof: dict) -> tuple[float, float]:
    """在业务类型允许范围内抽取周期和截止时间，并保证deadline不大于period。"""
    period = float(rng.choice(prof["periods_ms"]))
    deadline_choices = [
        float(deadline)
        for deadline in prof.get("deadlines_ms", [])
        if float(deadline) <= period
    ]
    if deadline_choices:
        deadline = float(rng.choice(deadline_choices))
    else:
        deadline = period * float(prof.get("deadline_factor", 1.0))
    return period, min(deadline, period)


def _pick_src_dst(service_type: str, all_nodes: List[int], rng: random.Random, graph=None):
    """
    根据业务类型选择有语义的源宿节点。

    传入拓扑图时使用节点类型和设备类型约束：感知类业务从对应传感器/摄像头/雷达
    指向控制器，控制类业务限定在 VCC/ZCU 控制域内。未传入拓扑图时仅作为兼容
    路径，按节点编号范围近似区分控制器和端系统。
    """

    if graph is not None:
        from network.topology import (
            get_control_destinations,
            get_control_sources,
            get_controller_nodes,
        )

    if service_type == "control" and graph is not None:
        src_pool = get_control_sources(graph)
        dst_pool = get_control_destinations(graph)
        src = rng.choice(src_pool)
        dst_choices = [node for node in dst_pool if node != src]
        return int(src), int(rng.choice(dst_choices or dst_pool))

    if graph is not None:
        controllers = get_controller_nodes(graph)
        matching_sources = [
            n for n, d in graph.nodes(data=True)
            if d.get("device_type") == service_type
        ]
        if service_type in {"camera", "radar", "sensor"} and matching_sources:
            return int(rng.choice(matching_sources)), int(rng.choice(controllers))

        actuators = [
            n for n, d in graph.nodes(data=True)
            if d.get("device_type") == "actuator"
        ]
        src_pool = list(dict.fromkeys(all_nodes))
        dst_pool = list(dict.fromkeys(controllers + actuators))
        src = rng.choice(src_pool)
        dst_choices = [node for node in dst_pool if node != src]
        return int(src), int(rng.choice(dst_choices or dst_pool))

    # 未传入拓扑图时的类型感知降级路径。
    # 在论文拓扑中，控制器为 VCC/ZCU 节点0..6，端系统为节点13..24。
    controllers = [node for node in all_nodes if 0 <= int(node) <= 6]
    end_devices = [node for node in all_nodes if int(node) >= 13]
    if service_type == "control" and controllers:
        src = rng.choice(controllers)
        dst_pool = [node for node in all_nodes if node != src]
        return int(src), int(rng.choice(dst_pool or all_nodes))
    if service_type in {"camera", "radar", "sensor"} and end_devices and controllers:
        return int(rng.choice(end_devices)), int(rng.choice(controllers))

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
    生成第三章静态 TT 流集合。

    """
    rng = random.Random(seed)

    if profile is None:
        service_weights = {
            "camera": 0.35,
            "radar": 0.25,
            "sensor": 0.15,
            "control": 0.15,
            "periodic_tt": 0.10,
        }
        traffic_kind = "TT"
        deadline_relax = 1.0
    else:
        service_weights = profile.get("service_weights", {})
        traffic_kind = profile.get("chapter3_traffic_kind", "TT")
        deadline_relax = float(profile.get("chapter3_deadline_relax", 1.0))

    flows: List[Flow] = []
    for i in range(n):
        service_type = _weighted_choice(rng, service_weights)
        prof = SERVICE_PROFILES.get(service_type, SERVICE_PROFILES["periodic_tt"])
        size = int(rng.choice(prof["sizes"]))
        period, deadline = _sample_period_deadline(rng, prof)
        deadline = deadline * deadline_relax
        if traffic_kind == "TT":
            deadline = min(deadline, float(period))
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
                period_us=int(period * 1000),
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
                tc=TrafficClass.TC8,
                priority=7,
                service_type="control",
                traffic_kind="TT",
                period_ms=20.0,
                deadline_ms=1.0,
                period_us=20000,
                deadline_us=1000,
            )
        )
    return flows


def _pick_dynamic_endpoint_pair(end_systems: List[int], rng, graph=None):
    """
    为第四章动态 TT/BE 事件选择业务端点。

    该函数避免生成交换机到交换机等缺乏业务含义的流。传入拓扑图时，大部分动态
    流建模为感知节点到控制器，其余为控制器到控制器或执行器。
    """

    if graph is not None:
        from network.topology import get_controller_nodes

        controllers = get_controller_nodes(graph)
        perception_nodes = [
            n for n, d in graph.nodes(data=True)
            if d.get("device_type") in ("camera", "radar", "sensor")
        ]
        actuator_nodes = [
            n for n, d in graph.nodes(data=True)
            if d.get("device_type") == "actuator"
        ]
        if float(rng.random()) < 0.75 and perception_nodes:
            return int(rng.choice(perception_nodes)), int(rng.choice(controllers))
        src_pool = controllers
        dst_pool = list(dict.fromkeys(controllers + actuator_nodes))
        src = int(rng.choice(src_pool))
        dst_choices = [node for node in dst_pool if node != src]
        return src, int(rng.choice(dst_choices or dst_pool))

    src, dst = rng.choice(end_systems, 2, replace=False).tolist()
    return int(src), int(dst)


def generate_burst_tt_flow(flow_id: int, end_systems: List[int], rng, graph=None) -> dict:
    """生成第四章动态 TT 流，保留周期、deadline 和优先级约束。"""
    if rng.random() < 0.6:
        service_type = "control"
        prof = SERVICE_PROFILES["control"]
        if graph is not None:
            src, dst = _pick_src_dst(service_type, end_systems, rng, graph=graph)
        else:
            src, dst = _pick_dynamic_endpoint_pair(end_systems, rng, graph=graph)
    else:
        service_type = str(rng.choice(["camera", "radar", "sensor", "periodic_tt"]))
        prof = SERVICE_PROFILES[service_type]
        if graph is not None and service_type != "periodic_tt":
            src, dst = _pick_src_dst(service_type, end_systems, rng, graph=graph)
        else:
            src, dst = _pick_dynamic_endpoint_pair(end_systems, rng, graph=graph)

    size = int(rng.choice(prof["sizes"]))
    period_ms, deadline_ms = _sample_period_deadline(rng, prof)
    return {
        "flow_id": flow_id,
        "type": "TT",
        "src": int(src),
        "dst": int(dst),
        "size_bytes": size,
        "period_us": int(period_ms * 1000),
        "deadline_us": int(deadline_ms * 1000),
        "priority": int(prof.get("priority", 1)),
        "service_type": service_type,
    }


def generate_burst_be_flow(flow_id: int, end_systems: List[int], rng, graph=None) -> dict:
    """生成第四章动态 BE 流；BE 不设置严格 deadline。"""
    src, dst = _pick_dynamic_endpoint_pair(end_systems, rng, graph=graph)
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
