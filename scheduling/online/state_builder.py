"""
状态特征构建

论文第四章：DA-MPPO的状态空间 S = (S_res, S_topo, S_dep)，总维度=245

  S_res  (RES_DIM=200)  : GCL资源位图，编码候选路径第一条路径上各链路时隙占用情况
  S_topo (TOPO_DIM=25)  : 拓扑连通性向量，各节点归一化度数（故障时度数下降，Agent感知故障）
  S_dep  (DEP_DIM=20)   : 流依赖特征，三类依赖计数归一化（前3维有效，其余备用）

状态维度与config.py中保持一致，确保训练/推理时维度对齐。
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import RES_DIM, TOPO_DIM, DEP_DIM


def build_state_vector(
    flow_i: dict,
    candidate_paths: list,
    slot_matrix,
    G,
    dep_matrix: np.ndarray,
    flow_index: dict,
) -> tuple:
    """
    构建三类状态特征向量。

    Args:
        flow_i: 待调度流字典
        candidate_paths: K条候选路径列表
        slot_matrix: 当前时隙占用矩阵
        G: 网络拓扑图
        dep_matrix: 依赖关系矩阵（可为None）
        flow_index: {flow_id: 矩阵行索引}

    Returns:
        (s_res, s_topo, s_dep) — 三个numpy数组
    """
    # ── S_res：链路时隙占用位图 ─────────────────────────────────
    # 只取第一条候选路径编码资源占用，Agent通过此向量判断当前网络拥塞情况
    # 将μs时间轴等比压缩到RES_DIM=200个槽位（每槽对应 LCM/200 的时间分辨率）
    s_res = np.zeros(RES_DIM, dtype=np.float32)
    if candidate_paths and len(candidate_paths) > 0 and candidate_paths[0]:
        path = candidate_paths[0]
        for e_idx in range(len(path) - 1):
            edge = tuple(sorted((path[e_idx], path[e_idx + 1])))   # 无向化，统一(小,大)格式
            for (s, e) in slot_matrix.occupancy.get(edge, []):
                # 取模映射：将绝对时间映射到位图索引，超过RES_DIM的部分折回
                s_idx  = min(int(s) % RES_DIM, RES_DIM - 1)
                e_idx2 = min(int(e) % RES_DIM, RES_DIM - 1)
                s_res[s_idx:e_idx2 + 1] = 1.0   # 占用区间标记为1

    # ── S_topo：拓扑连通性 ──────────────────────────────────────
    # 每个节点的活跃链路数归一化；链路故障时对应节点度数降低，Agent据此感知故障位置
    s_topo = np.zeros(TOPO_DIM, dtype=np.float32)
    max_degree = max(dict(G.degree()).values(), default=1)
    for node in G.nodes():
        if node < TOPO_DIM:   # 节点ID超出TOPO_DIM时忽略（拓扑扩展场景的防御）
            d = G.in_degree(node) if G.is_directed() else G.degree(node)
            # 只统计未故障的链路，故障链路（failed=True）不计入度数
            active_edges = [1 for _, _, data in G.edges(node, data=True)
                            if not data.get('failed', False)]
            s_topo[node] = len(active_edges) / max(max_degree, 1)   # 归一化到[0,1]

    # ── S_dep：依赖特征 ─────────────────────────────────────────
    # 描述当前待调度流与已调度流之间的约束关系类型及强度
    # s_dep[0]: 顺序依赖(rel=1)比例  — 我必须在某些流之后传输
    # s_dep[1]: 逆序依赖(rel=-1)比例 — 某些流必须在我之后传输
    # s_dep[2]: 协作依赖(rel=2)比例  — 我必须与某些流在0.1ms内同时到达
    # s_dep[3..19]: 保留（全零），供后续引入更细粒度依赖特征时扩展
    s_dep = np.zeros(DEP_DIM, dtype=np.float32)
    if dep_matrix is not None:
        fi_idx = flow_index.get(flow_i['flow_id'], -1)
        if 0 <= fi_idx < dep_matrix.shape[0]:
            row = dep_matrix[fi_idx]
            n   = max(len(row), 1)
            s_dep[0] = float(np.sum(row == 1))  / n   # 顺序依赖比例
            s_dep[1] = float(np.sum(row == -1)) / n   # 逆序依赖比例
            s_dep[2] = float(np.sum(row == 2))  / n   # 协作依赖比例

    return s_res, s_topo, s_dep
