"""
车载TSN网络拓扑定义

拓扑结构（共25个节点）：
  节点 0   : VCC  — 车辆中央控制器（Vehicle Central Controller）
  节点 1-6 : ZCU  — 区域控制单元（Zone Control Unit）
              ZCU_FR(1) 前右, ZCU_MR(2) 中右, ZCU_RR(3) 后右
              ZCU_FL(4) 前左, ZCU_ML(5) 中左, ZCU_RL(6) 后左
  节点 7-12: SW   — TSN交换机（IEEE 802.1Qbv交换机）
              SW_FR(7)  前右, SW_MR(8)  中右, SW_RR(9)  后右
              SW_FL(10) 前左, SW_ML(11) 中左, SW_RL(12) 后左
  节点13-24: 终端设备（端系统 EndSystem）
              SW_FR(7) → Camera_FR(13), Radar_FR(14), Sensor_Speed(15)
              SW_MR(8) → Camera_MR(16)
              SW_RR(9) → Radar_RR(17), Camera_RR(18)
              SW_FL(10)→ Camera_FL(19), Radar_FL(20), Sensor_Alt(21)
              SW_ML(11)→ Camera_ML(22), Actuator_Brake(23)
              SW_RL(12)→ Radar_RL(24)

连接规则：
  VCC    ↔  ZCU_i   (星形，VCC直连6个ZCU)
  ZCU_i  ↔  SW_i    (每个ZCU直连本区域交换机)
  SW环形 : FR→MR→RR→RL→ML→FL→FR  (6台交换机形成冗余环)
  SW_i   ↔  终端设备  (接入链路)

物理参数（仿真要素）：
  - 链路带宽：骨干1 Gbps，接入1 Gbps（符合802.3bp/cg车载以太网标准）
  - 传播延迟：约0.005μs/m（铜缆，约0.5×光速）
  - 节点处理延迟：交换机 ~2μs（符合车规级TSN芯片规格）
  - 接口优先级队列：8个（IEEE 802.1Q优先级0-7）
"""

import networkx as nx
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (BW_BACKBONE_BPS, BW_ACCESS_BPS,
                    PROP_DELAY_US_PER_M, CABLE_LENGTH_BACKBONE_M,
                    CABLE_LENGTH_ACCESS_M, SW_PROC_DELAY_US, N_QUEUES)

# ── 节点ID常量 ───────────────────────────────────────────────────
VCC    = 0
ZCU_FR, ZCU_MR, ZCU_RR = 1, 2, 3
ZCU_FL, ZCU_ML, ZCU_RL = 4, 5, 6
SW_FR,  SW_MR,  SW_RR  = 7, 8, 9
SW_FL,  SW_ML,  SW_RL  = 10, 11, 12

# 终端设备
Camera_FR   = 13   # 前右摄像头（前向ADAS感知）
Radar_FR    = 14   # 前右毫米波雷达（77GHz ADAS）
Sensor_Speed= 15   # 速度传感器（车轮转速编码器）
Camera_MR   = 16   # 中右摄像头（侧向盲区监测）
Radar_RR    = 17   # 后右毫米波雷达（后向碰撞预警）
Camera_RR   = 18   # 后右摄像头（倒车影像）
Camera_FL   = 19   # 前左摄像头（前向ADAS感知）
Radar_FL    = 20   # 前左毫米波雷达（77GHz ADAS）
Sensor_Alt  = 21   # 高度/悬架传感器（车身姿态控制）
Camera_ML   = 22   # 中左摄像头（侧向盲区监测）
Actuator_Brake = 23  # 制动执行器（电液制动控制单元）
Radar_RL    = 24   # 后左毫米波雷达（后向碰撞预警）

# 设备按接入交换机分组（用于路径生成和流量建模）
SWITCH_DEVICES = {
    SW_FR:  [Camera_FR, Radar_FR, Sensor_Speed],
    SW_MR:  [Camera_MR],
    SW_RR:  [Radar_RR, Camera_RR],
    SW_FL:  [Camera_FL, Radar_FL, Sensor_Alt],
    SW_ML:  [Camera_ML, Actuator_Brake],
    SW_RL:  [Radar_RL],
}

# 设备节点类型元数据
DEVICE_META = {
    Camera_FR:    {'label': '前右摄像头',  'device_type': 'camera',   'zone': 'FR'},
    Radar_FR:     {'label': '前右毫米波',  'device_type': 'radar',    'zone': 'FR'},
    Sensor_Speed: {'label': '速度传感器',  'device_type': 'sensor',   'zone': 'FR'},
    Camera_MR:    {'label': '中右摄像头',  'device_type': 'camera',   'zone': 'MR'},
    Radar_RR:     {'label': '后右毫米波',  'device_type': 'radar',    'zone': 'RR'},
    Camera_RR:    {'label': '后右摄像头',  'device_type': 'camera',   'zone': 'RR'},
    Camera_FL:    {'label': '前左摄像头',  'device_type': 'camera',   'zone': 'FL'},
    Radar_FL:     {'label': '前左毫米波',  'device_type': 'radar',    'zone': 'FL'},
    Sensor_Alt:   {'label': '高度传感器',  'device_type': 'sensor',   'zone': 'FL'},
    Camera_ML:    {'label': '中左摄像头',  'device_type': 'camera',   'zone': 'ML'},
    Actuator_Brake: {'label': '制动执行器', 'device_type': 'actuator', 'zone': 'ML'},
    Radar_RL:     {'label': '后左毫米波',  'device_type': 'radar',    'zone': 'RL'},
}

N_NODES = 25  # 总节点数


def build_invehicle_topology() -> nx.DiGraph:
    """
    构建车载TSN网络拓扑。

    返回有向图（双向边），每条边携带：
      bandwidth : 链路带宽（bps）
      prop_delay_us : 传播延迟（μs）
      proc_delay_us : 节点处理延迟（μs），终端设备为0
      n_queues  : 交换机接口优先级队列数（IEEE 802.1Q）
      failed    : 链路故障标志（默认False）
      link_type : 'backbone' | 'access'

    节点属性：
      type  : 'VCC' | 'ZCU' | 'Switch' | 'EndSystem'
      label : 可读名称
    """
    G = nx.DiGraph()

    # ── 添加节点 ─────────────────────────────────────────────────
    G.add_node(VCC,    type='VCC',    label='VCC')
    G.add_node(ZCU_FR, type='ZCU',   label='ZCU_FR')
    G.add_node(ZCU_MR, type='ZCU',   label='ZCU_MR')
    G.add_node(ZCU_RR, type='ZCU',   label='ZCU_RR')
    G.add_node(ZCU_FL, type='ZCU',   label='ZCU_FL')
    G.add_node(ZCU_ML, type='ZCU',   label='ZCU_ML')
    G.add_node(ZCU_RL, type='ZCU',   label='ZCU_RL')
    G.add_node(SW_FR,  type='Switch', label='SW_FR')
    G.add_node(SW_MR,  type='Switch', label='SW_MR')
    G.add_node(SW_RR,  type='Switch', label='SW_RR')
    G.add_node(SW_FL,  type='Switch', label='SW_FL')
    G.add_node(SW_ML,  type='Switch', label='SW_ML')
    G.add_node(SW_RL,  type='Switch', label='SW_RL')

    for node_id, meta in DEVICE_META.items():
        G.add_node(node_id, type='EndSystem',
                   label=meta['label'], device_type=meta['device_type'])

    # ── 辅助：添加双向链路 ───────────────────────────────────────
    def _add_link(u, v, bw, length_m, link_type='backbone'):
        prop_us = length_m * PROP_DELAY_US_PER_M
        # 交换机转发延迟：若目的节点为Switch或ZCU则加上处理延迟
        proc_us = SW_PROC_DELAY_US if G.nodes[v]['type'] in ('Switch', 'ZCU', 'VCC') else 0.0
        attrs = dict(bandwidth=bw, prop_delay_us=prop_us,
                     proc_delay_us=proc_us, n_queues=N_QUEUES,
                     failed=False, link_type=link_type)
        G.add_edge(u, v, **attrs)
        G.add_edge(v, u, **attrs)

    # ── VCC ↔ ZCU（骨干：星形）──────────────────────────────────
    for zcu in [ZCU_FR, ZCU_MR, ZCU_RR, ZCU_FL, ZCU_ML, ZCU_RL]:
        _add_link(VCC, zcu, BW_BACKBONE_BPS, CABLE_LENGTH_BACKBONE_M, 'backbone')

    # ── ZCU ↔ SW（骨干：每区域直连）────────────────────────────
    for zcu, sw in [(ZCU_FR, SW_FR), (ZCU_MR, SW_MR), (ZCU_RR, SW_RR),
                    (ZCU_FL, SW_FL), (ZCU_ML, SW_ML), (ZCU_RL, SW_RL)]:
        _add_link(zcu, sw, BW_BACKBONE_BPS, CABLE_LENGTH_BACKBONE_M, 'backbone')

    # ── SW环形冗余互连（骨干：相邻区域直连）─────────────────────
    # 顺序：FR→MR→RR→RL→ML→FL→FR（沿车身外围顺时针）
    ring = [SW_FR, SW_MR, SW_RR, SW_RL, SW_ML, SW_FL]
    for i in range(len(ring)):
        _add_link(ring[i], ring[(i+1) % len(ring)],
                  BW_BACKBONE_BPS, CABLE_LENGTH_BACKBONE_M, 'backbone')

    # ── SW ↔ 终端设备（接入链路）───────────────────────────────
    for sw, devices in SWITCH_DEVICES.items():
        for dev in devices:
            _add_link(sw, dev, BW_ACCESS_BPS, CABLE_LENGTH_ACCESS_M, 'access')

    return G


def get_active_graph(G: nx.DiGraph) -> nx.DiGraph:
    """返回去除故障链路后的活跃拓扑视图"""
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        if not d.get('failed', False):
            H.add_edge(u, v, **d)
    return H


def get_end_systems(G: nx.DiGraph) -> list:
    """返回所有终端设备节点ID列表"""
    return [n for n, d in G.nodes(data=True) if d.get('type') == 'EndSystem']


def get_ecu_nodes(G: nx.DiGraph) -> list:
    """
    返回论文口径下的 ECU 节点。

    本项目拓扑中没有再单独拆出 ECU 类型，区域控制单元 ZCU 承担 ECU/区域
    控制器的角色，所以控制流的 ECU 源节点用 ZCU 集合表示。
    """
    return [n for n, d in G.nodes(data=True) if d.get('type') == 'ZCU']


def get_controller_nodes(G: nx.DiGraph) -> list:
    """
    返回控制器节点集合。

    控制器包括 VCC 与六个 ZCU。控制类业务的目的节点必须落在这个集合内，
    这样生成的数据流才符合“控制流发往控制器”的论文口径。
    """
    return [n for n, d in G.nodes(data=True) if d.get('type') in ('VCC', 'ZCU')]


def get_control_sources(G: nx.DiGraph) -> list:
    """控制流源节点：只能从 ECU/ZCU 或 VCC 发出。"""
    return [VCC] + get_ecu_nodes(G)


def get_control_destinations(G: nx.DiGraph) -> list:
    """控制流目的节点：只能发往控制器。"""
    return get_controller_nodes(G)


def get_thesis_flow_nodes(G: nx.DiGraph) -> list:
    """
    论文仿真允许作为普通业务流端点的节点集合。

    旧代码只从 EndSystem 抽取源/目的节点；现在按导师确认口径允许 VCC 作为
    源/目的，并允许 ZCU 参与控制相关通信。具体控制流再由 flow_model 施加
    ECU/VCC -> 控制器 的方向约束。
    """
    nodes = [VCC] + get_end_systems(G) + get_ecu_nodes(G)
    return list(dict.fromkeys(nodes))


def mark_link_failed(G: nx.DiGraph, u: int, v: int) -> None:
    """标记链路为故障状态（双向）"""
    if G.has_edge(u, v):
        G[u][v]['failed'] = True
    if G.has_edge(v, u):
        G[v][u]['failed'] = True


def restore_link(G: nx.DiGraph, u: int, v: int) -> None:
    """恢复链路（双向）"""
    if G.has_edge(u, v):
        G[u][v]['failed'] = False
    if G.has_edge(v, u):
        G[v][u]['failed'] = False


def calc_link_delay_us(G: nx.DiGraph, u: int, v: int) -> float:
    """
    计算单跳链路总延迟（μs）= 传播延迟 + 节点处理延迟
    注意：传输延迟与帧大小相关，由调度层计算，此处不包含
    """
    if not G.has_edge(u, v):
        return float('inf')
    d = G[u][v]
    return d.get('prop_delay_us', 0.0) + d.get('proc_delay_us', 0.0)


def topology_summary(G: nx.DiGraph) -> dict:
    """返回拓扑摘要信息"""
    type_count = {}
    for _, d in G.nodes(data=True):
        t = d.get('type', 'Unknown')
        type_count[t] = type_count.get(t, 0) + 1
    return {
        'n_nodes': G.number_of_nodes(),
        'n_edges': G.number_of_edges() // 2,  # 双向边/2
        'node_types': type_count,
        'end_systems': get_end_systems(G),
    }
