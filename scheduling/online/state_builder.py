"""
在线调度状态特征构造模块。

状态向量由三部分组成：
  S_res  (RES_DIM=200): GCL资源位图，描述候选路径第一条路径上的
      链路时隙占用情况。
  S_topo (TOPO_DIM=25): 拓扑连通性向量，使用各节点活动链路数进行
      归一化表示，链路故障会反映为相关节点度数下降。
  S_dep  (DEP_DIM=20): 业务流依赖特征，前3维分别表示顺序、逆序和
      协作依赖比例，其余维度预留。

状态维度与config.py保持一致，保证训练和推理阶段的输入维度对齐。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import DEP_DIM, RES_DIM, TOPO_DIM


def build_state_vector(
    flow_i: dict,
    candidate_paths: list,
    slot_matrix,
    G,
    dep_matrix: np.ndarray,
    flow_index: dict,
) -> tuple:
    """
    构建在线调度使用的三类状态特征。

    参数：
        flow_i: 当前待调度业务流字典。
        candidate_paths: K条候选路径列表。
        slot_matrix: 当前时隙占用矩阵。
        G: 网络拓扑图。
        dep_matrix: DEP依赖关系矩阵，可为None。
        flow_index: flow_id到依赖矩阵行号的映射。

    返回：
        (s_res, s_topo, s_dep)，分别为资源、拓扑和依赖特征数组。
    """
    # S_res：链路资源占用位图。这里只编码第一条候选路径上的占用情况，
    # 用于让智能体感知当前网络资源紧张程度。
    s_res = np.zeros(RES_DIM, dtype=np.float32)
    if candidate_paths and len(candidate_paths) > 0 and candidate_paths[0]:
        path = candidate_paths[0]
        for e_idx in range(len(path) - 1):
            edge = tuple(sorted((path[e_idx], path[e_idx + 1])))
            for (s, e) in slot_matrix.occupancy.get(edge, []):
                # 采用取模方式将绝对时刻压缩到固定长度资源位图。
                s_idx = min(int(s) % RES_DIM, RES_DIM - 1)
                e_idx2 = min(int(e) % RES_DIM, RES_DIM - 1)
                s_res[s_idx:e_idx2 + 1] = 1.0

    # S_topo：拓扑连通性。故障链路不计入活动度数，因此故障位置会在
    # 相关节点的归一化度数中体现出来。
    s_topo = np.zeros(TOPO_DIM, dtype=np.float32)
    max_degree = max(dict(G.degree()).values(), default=1)
    for node in G.nodes():
        if node < TOPO_DIM:
            active_edges = [
                1 for _, _, data in G.edges(node, data=True)
                if not data.get('failed', False)
            ]
            s_topo[node] = len(active_edges) / max(max_degree, 1)

    # S_dep：当前业务流与其他业务流之间的依赖比例。
    # s_dep[0]：顺序依赖(rel=1)比例；s_dep[1]：逆序依赖(rel=-1)比例；
    # s_dep[2]：协作依赖(rel=2)比例；其余维度保留。
    s_dep = np.zeros(DEP_DIM, dtype=np.float32)
    if dep_matrix is not None:
        fi_idx = flow_index.get(flow_i['flow_id'], -1)
        if 0 <= fi_idx < dep_matrix.shape[0]:
            row = dep_matrix[fi_idx]
            n = max(len(row), 1)
            s_dep[0] = float(np.sum(row == 1)) / n
            s_dep[1] = float(np.sum(row == -1)) / n
            s_dep[2] = float(np.sum(row == 2)) / n

    return s_res, s_topo, s_dep
