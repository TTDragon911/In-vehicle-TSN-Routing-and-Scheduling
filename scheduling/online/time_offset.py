"""Helpers for Chapter 4 action-time discretization."""

from config import PHI_FIXED


def offset_index_to_us(flow_i: dict, offset_idx: int,
                       phi: int = PHI_FIXED) -> float:
    """Map an action offset index to an actual release offset in microseconds.

    Chapter 4 defines PHI_FIXED as the number of candidate offsets within a
    flow period, not as a raw microsecond bound. For example, a 10 ms flow with
    PHI_FIXED=100 has candidate offsets 0, 100, ..., 9900 us.
    """
    period_us = float(flow_i.get("period_us") or flow_i.get("deadline_us") or 20000.0)
    phi = max(int(phi), 1)
    idx = max(0, min(int(offset_idx), phi - 1))
    return idx * period_us / phi


def action_to_path_offset(action_idx: int, phi: int = PHI_FIXED) -> tuple:
    """Decode a flat action into (path_index, offset_index)."""
    phi = max(int(phi), 1)
    return int(action_idx // phi), int(action_idx % phi)
