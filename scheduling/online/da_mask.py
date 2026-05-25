"""
DA-Mask：依赖感知动作掩码生成（算法4-1）

输入：待调度流、候选路径集、链路时隙占用、依赖关系矩阵
输出：动作掩码向量 M_t（合法动作=0，非法动作=NEG_INF）

三类检验（论文第四章）：
  第一类：路径可行性（路径存在且所有链路正常）
  第二类：资源冲突（时隙占用检测，含以太网帧开销）
  第三类：依赖约束（顺序/协作约束满足性检验）
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from network.tsn_protocol import calc_transmission_us
from config import BW_BACKBONE_BPS, DELTA_COLLAB_US, PHI_FIXED, K_PATHS
from scheduling.online.time_offset import offset_index_to_us

NEG_INF = -1e9


def check_sequence_constraint(fi_start_us: float, fi_end_us: float,
                              fj_start_us: float, fj_end_us: float,
                              dep_val: int) -> bool:
    """
    顺序约束检验（论文式3-9）
    dep=1 : fi必须在fj开始前完成（fi_end ≤ fj_start）
    dep=-1: fj必须在fi开始前完成（对fi的调度时刻无约束，在fj调度时检验）
    """
    if dep_val == 1:
        return fi_end_us <= fj_start_us
    if dep_val == -1:
        return fi_start_us >= fj_end_us
    return True


def check_collab_constraint(fi_end_us: float, fj_end_us: float,
                             delta_us: float = DELTA_COLLAB_US) -> bool:
    """
    协作同步约束检验（论文式3-12）
    两流到达目的节点时间差 ≤ delta_us
    """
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
    DA-Mask掩码生成（算法4-1）。

    动作空间 A = {(k, delta): k∈[0,K), delta∈[0,phi_i)}
    phi_i = PHI_FIXED（周期内离散候选数，delta_idx 映射为实际微秒偏移）

    Returns:
        mask : ndarray shape (K, phi_i)，0=合法，NEG_INF=非法
        phi_i: 时隙偏移维度大小（与ACTION_DIM计算一致）
    """
    flow_id    = flow_i['flow_id']
    size_bytes = flow_i['size_bytes']
    period_us  = flow_i.get('period_us')

    phi_i = (phi_override if phi_override is not None
             else (min(int(period_us), PHI_FIXED) if period_us else PHI_FIXED))

    mask   = np.zeros((K, phi_i), dtype=np.float32)
    fi_idx = flow_index.get(flow_id, -1)

    for k in range(K):
        # ── 第一类：路径可行性 ──────────────────────────────────
        if (k >= len(candidate_paths)
                or not candidate_paths[k]
                or len(candidate_paths[k]) == 0):
            mask[k, :] = NEG_INF
            continue

        path = candidate_paths[k]

        for delta in range(phi_i):
            # ── 第二类：资源冲突 ────────────────────────────────
            conflict = False
            fi_start_us = offset_index_to_us(flow_i, delta, phi_i)
            cur_us = fi_start_us
            for e_idx in range(len(path) - 1):
                edge = (path[e_idx], path[e_idx + 1])
                bw   = G[path[e_idx]][path[e_idx + 1]].get(
                    'bandwidth', BW_BACKBONE_BPS)
                # 含以太网帧开销的传输时延
                trans_us = calc_transmission_us(size_bytes, bw)
                end_us   = cur_us + trans_us
                if slot_matrix.is_conflict(edge, cur_us, end_us):
                    conflict = True
                    break
                cur_us = end_us

            if conflict:
                mask[k, delta] = NEG_INF
                continue

            # fi在此(k,delta)下的到达时间（最后一跳结束时刻）
            fi_end_us = cur_us  # 已在上方循环中累积

            # ── 第三类：依赖约束 ────────────────────────────────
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
                    fj_end_us   = fj_info['end_us']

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
