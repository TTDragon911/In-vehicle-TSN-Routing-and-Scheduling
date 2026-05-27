"""第四章动作时间离散化辅助函数。"""

from config import PHI_FIXED


def offset_index_to_us(flow_i: dict, offset_idx: int,
                       phi: int = PHI_FIXED) -> float:
    """
    将动作中的偏移索引映射为实际发送偏移量（μs）。

    第四章中 PHI_FIXED 表示单条流周期内的候选偏移数量，而不是固定的
    微秒上界。例如周期为10 ms且 PHI_FIXED=100 时，候选偏移为
    0、100、...、9900 μs。
    """
    period_us = float(flow_i.get("period_us") or flow_i.get("deadline_us") or 20000.0)
    phi = max(int(phi), 1)
    idx = max(0, min(int(offset_idx), phi - 1))
    return idx * period_us / phi


def action_to_path_offset(action_idx: int, phi: int = PHI_FIXED) -> tuple:
    """将扁平动作编号解码为（路径索引，偏移索引）。"""
    phi = max(int(phi), 1)
    return int(action_idx // phi), int(action_idx % phi)
