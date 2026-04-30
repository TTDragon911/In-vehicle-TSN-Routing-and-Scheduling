"""
依赖关系矩阵（DEP Matrix）生成

论文第三章：链流划分前置步骤。
根据网络中流的源目关系，建立三类依赖约束：
  rel = 0  : 无依赖
  rel = 1  : 顺序依赖（flow_i 必须在 flow_j 开始前完成）
  rel = -1 : 逆顺序依赖（flow_j 必须在 flow_i 开始前完成）
  rel = 2  : 协作依赖（flow_i 与 flow_j 需在Δt内同步到达目的节点）

生成规则（参考论文算法3-1）：
  - 协作依赖（rel=2）：目的节点相同的流，表示多路传感数据需融合处理
    当 2 ≤ S_des < 4 时，选2条流建立协作关系
    当 S_des ≥ 4 时，选 λ·S_des 条流建立协作关系
  - 顺序依赖（rel=1/-1）：源节点相同的流，表示处理管线中有先后顺序
    当 S_src > 2 时，选 λ·(S_src-1) 条流与其接收流建立顺序关系
"""

import numpy as np
import random
from typing import List, Union
import pandas as pd


def generate_dep_matrix(
    flows,
    lambda_val: float = 0.5,
    seed: int = None,
) -> np.ndarray:
    """
    生成依赖关系矩阵。

    Args:
        flows: pandas DataFrame (含'src','dst'列) 或 Flow列表
        lambda_val: 协作/顺序依赖流的选取比例，默认0.5
        seed: 随机种子（保证实验可重复）

    Returns:
        relationship_matrix: ndarray shape (N, N), 值∈{-1, 0, 1, 2}
    """
    rng = random.Random(seed)

    # 统一处理DataFrame和列表两种输入格式
    if isinstance(flows, pd.DataFrame):
        srcs = flows['src'].tolist()
        dsts = flows['dst'].tolist()
        num_flows = len(flows)
    else:
        # Flow对象列表或dict列表
        srcs = [f['src'] if isinstance(f, dict) else f.src for f in flows]
        dsts = [f['dst'] if isinstance(f, dict) else f.dst for f in flows]
        num_flows = len(flows)

    relationship_matrix = np.zeros((num_flows, num_flows), dtype=int)

    # ── 协作依赖：同目的节点的流 ────────────────────────────────
    dst_groups: dict = {}
    for idx, dst in enumerate(dsts):
        dst_groups.setdefault(dst, []).append(idx)

    for dst_node, dest_flows in dst_groups.items():
        S_des = len(dest_flows)
        if S_des < 2:
            continue
        if 2 <= S_des < 4:
            selected = rng.sample(dest_flows, 2)
            relationship_matrix[selected[0], selected[1]] = 2
            relationship_matrix[selected[1], selected[0]] = 2
        else:  # S_des >= 4
            k = max(2, int(lambda_val * S_des))
            k = min(k, S_des)
            selected = rng.sample(dest_flows, k)
            for i in range(len(selected) - 1):
                relationship_matrix[selected[i], selected[i + 1]] = 2
                relationship_matrix[selected[i + 1], selected[i]] = 2

    # ── 顺序依赖：同源节点的流 ──────────────────────────────────
    src_groups: dict = {}
    for idx, src in enumerate(srcs):
        src_groups.setdefault(src, []).append(idx)

    for src_node, src_flows in src_groups.items():
        S_src = len(src_flows)
        if S_src <= 2:
            continue
        k = max(1, int(lambda_val * (S_src - 1)))
        k = min(k, S_src)
        selected = rng.sample(src_flows, k)
        # 找目的节点与src相同的流（接收流）
        incoming = [i for i, dst in enumerate(dsts) if dst == src_node]
        if not incoming:
            continue
        for fi in selected:
            related_flow = rng.choice(incoming)
            if relationship_matrix[fi, related_flow] == 0:
                relationship_matrix[fi, related_flow] = -1
                relationship_matrix[related_flow, fi] = 1

    return relationship_matrix


def dep_matrix_from_numpy(arr: np.ndarray) -> np.ndarray:
    """从已有numpy数组构建DEP矩阵（校验类型）"""
    return arr.astype(int)


def get_dep_pairs(dep_matrix: np.ndarray) -> dict:
    """
    返回依赖对集合：
    {
      'seq':   [(i, j), ...],   # rel=1（i先于j）
      'rseq':  [(i, j), ...],   # rel=-1（j先于i）
      'collab':[(i, j), ...],   # rel=2（协作同步）
    }
    """
    n = dep_matrix.shape[0]
    result = {'seq': [], 'rseq': [], 'collab': []}
    for i in range(n):
        for j in range(n):
            v = dep_matrix[i, j]
            if v == 1:
                result['seq'].append((i, j))
            elif v == -1:
                result['rseq'].append((i, j))
            elif v == 2 and i < j:
                result['collab'].append((i, j))
    return result


def dep_matrix_stats(dep_matrix: np.ndarray) -> dict:
    """返回DEP矩阵统计信息"""
    pairs = get_dep_pairs(dep_matrix)
    n = dep_matrix.shape[0]
    n_dep = sum(1 for i in range(n) for j in range(n) if dep_matrix[i, j] != 0)
    return {
        'n_flows': n,
        'n_seq_pairs': len(pairs['seq']),
        'n_collab_pairs': len(pairs['collab']),
        'n_dep_entries': n_dep,
        'density': n_dep / (n * n) if n > 0 else 0.0,
    }
