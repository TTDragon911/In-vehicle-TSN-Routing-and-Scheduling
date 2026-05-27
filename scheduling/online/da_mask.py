"""
DA-Mask依赖感知动作掩码生成模块。

输入包括待调度业务流、候选路径集合、链路时隙占用、依赖关系矩阵和
当前已调度业务流信息。输出为动作掩码M_t，其中合法动作取0，非法动作
取NEG_INF，便于在策略采样前屏蔽不可行动作。

动作合法性主要检查三类约束：
  1. 路径可行性：候选路径存在，且路径链路可用。
  2. 资源冲突：候选发送偏移不能与已占用时隙冲突。
  3. 依赖约束：顺序依赖和协作同步约束需要满足。
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import BW_BACKBONE_BPS, DELTA_COLLAB_US, K_PATHS, PHI_FIXED
from network.tsn_protocol import calc_transmission_us
from scheduling.online.time_offset import offset_index_to_us

NEG_INF = -1e9


def check_sequence_constraint(fi_start_us: float, fi_end_us: float,
                              fj_start_us: float, fj_end_us: float,
                              dep_val: int) -> bool:
    """
    检查顺序依赖约束。

    dep=1表示fi必须在fj开始前完成；dep=-1表示fj必须在fi开始前完成。
    """
    if dep_val == 1:
        return fi_end_us <= fj_start_us
    if dep_val == -1:
        return fi_start_us >= fj_end_us
    return True


def check_collab_constraint(fi_end_us: float, fj_end_us: float,
                            delta_us: float = DELTA_COLLAB_US) -> bool:
    """检查协作同步约束，两条业务流到达目的节点的时间差不超过delta_us。"""
    return abs(fi_end_us - fj_end_us) <= delta_us


def generate_mask(
    flow_i: dict,
    candidate_paths: list,
    slot_matrix,
    dep_matrix: np.ndarray,
    flow_index: dict,
    scheduled_info: dict,
    G,
    K: int = K_PATHS,
    delta_us: float = DELTA_COLLAB_US,
    phi_override: int = None,
) -> tuple:
    """
    为路径和时间偏移动作生成DA-Mask。

    动作空间表示为A={(k, delta)}，其中k为候选路径编号，delta为周期内
    离散发送偏移编号。delta_idx会根据业务流周期映射为实际微秒偏移。

    返回：
        mask: 形状为(K, phi_i)的动作掩码，0表示合法，NEG_INF表示非法。
        phi_i: 当前业务流的时间偏移离散维度。
    """
    flow_id = flow_i['flow_id']
    size_bytes = flow_i['size_bytes']
    period_us = flow_i.get('period_us')

    phi_i = (
        phi_override
        if phi_override is not None
        else (min(int(period_us), PHI_FIXED) if period_us else PHI_FIXED)
    )

    mask = np.zeros((K, phi_i), dtype=np.float32)
    fi_idx = flow_index.get(flow_id, -1)

    for k in range(K):
        # 第一类约束：路径可行性。
        if (k >= len(candidate_paths)
                or not candidate_paths[k]
                or len(candidate_paths[k]) == 0):
            mask[k, :] = NEG_INF
            continue

        path = candidate_paths[k]

        for delta in range(phi_i):
            # 第二类约束：资源冲突。
            conflict = False
            fi_start_us = offset_index_to_us(flow_i, delta, phi_i)
            cur_us = fi_start_us
            for e_idx in range(len(path) - 1):
                edge = (path[e_idx], path[e_idx + 1])
                bw = G[path[e_idx]][path[e_idx + 1]].get(
                    'bandwidth', BW_BACKBONE_BPS)
                trans_us = calc_transmission_us(size_bytes, bw)
                end_us = cur_us + trans_us
                if slot_matrix.is_conflict(edge, cur_us, end_us):
                    conflict = True
                    break
                cur_us = end_us

            if conflict:
                mask[k, delta] = NEG_INF
                continue

            # 当前动作下fi的到达时刻，即最后一跳结束时刻。
            fi_end_us = cur_us

            # 第三类约束：依赖关系。
            if fi_idx >= 0 and dep_matrix is not None:
                n_dep = dep_matrix.shape[0]
                dep_violated = False

                for fj_id, fj_info in scheduled_info.items():
                    fj_idx = flow_index.get(fj_id, -1)
                    if fj_idx < 0 or fi_idx >= n_dep or fj_idx >= n_dep:
                        continue
                    dep_val = dep_matrix[fi_idx, fj_idx]
                    if dep_val == 0:
                        continue

                    fj_start_us = fj_info['start_us']
                    fj_end_us = fj_info['end_us']

                    if dep_val in (1, -1):
                        if not check_sequence_constraint(
                                fi_start_us, fi_end_us,
                                fj_start_us, fj_end_us, dep_val):
                            dep_violated = True
                            break
                    elif dep_val == 2:
                        if not check_collab_constraint(
                                fi_end_us, fj_end_us, delta_us):
                            dep_violated = True
                            break

                if dep_violated:
                    mask[k, delta] = NEG_INF

    return mask, phi_i
