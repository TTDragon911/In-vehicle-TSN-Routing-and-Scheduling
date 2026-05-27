"""
依赖关系矩阵（DEP Matrix）生成

论文第三章：链流划分前置步骤。
根据网络中流的源目关系，建立三类依赖约束：
  rel = 0  : 无依赖
  rel = 1  : 顺序依赖（flow_i 必须在 flow_j 开始前完成）
  rel = -1 : 逆顺序依赖（flow_j 必须在 flow_i 开始前完成）
  rel = 2  : 协作依赖（flow_i 与 flow_j 需在Δt内同步到达目的节点）

生成规则：
  - 协作依赖（rel=2）：目的节点相同的流，表示多路传感数据需融合处理
    当 2 ≤ S_des < 4 时，选2条流建立协作关系
    当 S_des ≥ 4 时，选 λ·S_des 条流建立协作关系
  - 顺序依赖（rel=1/-1）：前序流的目的节点等于后序流的源节点，
    表示数据先到达某控制/融合节点，再由该节点发出后续控制流
    对候选链路按 λ 比例抽样建立顺序关系
"""

import numpy as np
import random
from collections import defaultdict
from typing import List, Union
import pandas as pd


PERCEPTION_SERVICES = {"camera", "radar", "sensor"}
CONTROL_SERVICES = {"control"}
VCC_NODE_ID = 0
AVM_CAMERA_NODES = {13, 16, 18, 19, 22}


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
        services = flows['service_type'].tolist() if 'service_type' in flows else [""] * len(flows)
        num_flows = len(flows)
    else:
        # Flow对象列表或dict列表
        srcs = [f['src'] if isinstance(f, dict) else f.src for f in flows]
        dsts = [f['dst'] if isinstance(f, dict) else f.dst for f in flows]
        services = [
            f.get('service_type', '') if isinstance(f, dict)
            else getattr(f, 'service_type', '')
            for f in flows
        ]
        num_flows = len(flows)

    relationship_matrix = np.zeros((num_flows, num_flows), dtype=int)

    has_service_semantics = any(str(service).strip() for service in services)
    if not has_service_semantics:
        chain_candidates = [
            (pre_idx, post_idx)
            for pre_idx, pre_dst in enumerate(dsts)
            for post_idx, post_src in enumerate(srcs)
            if pre_idx != post_idx and pre_dst == post_src
        ]
        for pre_idx, post_idx in chain_candidates:
            relationship_matrix[pre_idx, post_idx] = 1
            relationship_matrix[post_idx, pre_idx] = -1
        return relationship_matrix

    # ── 业务链模板化依赖 ────────────────────────────────────────
    """ 
        按“融合输入 + 后续控制”的小业务任务建 DEP。这样每个任务形成一条短链，未进入任务的流保持独立。
    """
    dst_groups = defaultdict(list)
    outgoing_by_src = defaultdict(list)
    for idx, (src, dst) in enumerate(zip(srcs, dsts)):
        dst_groups[dst].append(idx)
        outgoing_by_src[src].append(idx)

    used_count = [0] * num_flows
    max_dep_per_flow = 2

    def _can_use(idx: int) -> bool:
        """限制单条流参与的依赖数量，避免 DEP 图退化为过密连接。"""

        return used_count[idx] < max_dep_per_flow

    def _mark(*idxs: int) -> None:
        """记录已写入依赖的流编号，用于控制依赖矩阵稀疏度。"""

        for idx in idxs:
            used_count[idx] += 1

    # AVM环视融合：车身周围摄像头发往VCC时，需要在极小窗口内同步到达。
    # 这里按相邻流链式连接协作关系，既能表达同一融合任务，又避免全连接过密。
    avm_candidates = [
        idx for idx, (src, dst, service) in enumerate(zip(srcs, dsts, services))
        if int(dst) == VCC_NODE_ID
        and int(src) in AVM_CAMERA_NODES
        and str(service).lower() == "camera"
        and _can_use(idx)
    ]
    rng.shuffle(avm_candidates)
    for left, right in zip(avm_candidates, avm_candidates[1:]):
        if not (_can_use(left) and _can_use(right)):
            continue
        relationship_matrix[left, right] = 2
        relationship_matrix[right, left] = 2
        _mark(left, right)

    for dst_node, incoming in dst_groups.items():
        perception = [
            idx for idx in incoming
            if str(services[idx]).lower() in PERCEPTION_SERVICES and _can_use(idx)
        ]
        controls = [
            idx for idx in outgoing_by_src.get(dst_node, [])
            if str(services[idx]).lower() in CONTROL_SERVICES and _can_use(idx)
        ]

        # 没有“到达控制/融合节点后的后续流”时，不把同目的流强行连成链。
        if not controls:
            continue

        rng.shuffle(perception)
        rng.shuffle(controls)
        n_tasks = min(len(controls), max(1, int(lambda_val * len(perception))))

        for task_i in range(n_tasks):
            if len(perception) < 1:
                break
            post_idx = controls[task_i]
            n_inputs = 2 if len(perception) >= 2 and rng.random() < 0.6 else 1
            inputs = [perception.pop(0) for _ in range(min(n_inputs, len(perception)))]

            if len(inputs) == 2 and relationship_matrix[inputs[0], inputs[1]] == 0:
                relationship_matrix[inputs[0], inputs[1]] = 2
                relationship_matrix[inputs[1], inputs[0]] = 2
                _mark(inputs[0], inputs[1])

            for pre_idx in inputs:
                if relationship_matrix[pre_idx, post_idx] == 0 and _can_use(pre_idx) and _can_use(post_idx):
                    relationship_matrix[pre_idx, post_idx] = 1
                    relationship_matrix[post_idx, pre_idx] = -1
                    _mark(pre_idx, post_idx)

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
