"""
RACFP：路由感知链流划分算法（Route-Aware Chain Flow Partition）

论文第三章提出算法，核心步骤：
  1. 生成依赖关系矩阵（见 dep_matrix.py）
  2. DFS遍历依赖关系图，将有依赖的流划分为链流组（Chain Flow）
  3. 按加权优先级对链流组和孤立流排序
  4. 按序调度（优先保证高优先级链流的截止时间约束）

优先级计算（三维加权归一化）：
  W_chain = w1×norm(priority) + w2×norm(size) + w3×norm(1/deadline)
  w1=0.4, w2=0.4, w3=0.2（论文实验取值）
"""

import numpy as np
import pandas as pd
import networkx as nx
import os
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import RACFP_LAMBDA, RACFP_W1, RACFP_W2, RACFP_W3


def _normalize_priority(priority: float, min_priority: float = 0.0,
                        max_priority: float = 7.0) -> float:
    """Normalize PCP-style priority where a larger value means higher priority."""
    return (priority - min_priority) / max(max_priority - min_priority, 1e-6)


# ── 链流划分 ─────────────────────────────────────────────────────
def partition_chain_flows(
    relationship_matrix: np.ndarray,
    num_flows: int,
) -> Tuple[List[List[int]], List[int]]:
    """
    基于依赖关系矩阵，用DFS划分链流组。

    Args:
        relationship_matrix: (N,N) DEP矩阵，值∈{-1,0,1,2}
        num_flows: 流总数

    Returns:
        chain_flows: 链流组列表，每组为flow_index列表
        unrelated_flows: 未参与任何链的孤立流index列表
    """
    visited = [False] * num_flows
    chain_flows = []

    def dfs(idx: int, current_chain: List[int]):
        visited[idx] = True
        current_chain.append(idx)
        for next_idx in range(num_flows):
            if not visited[next_idx] and relationship_matrix[idx][next_idx] != 0:
                dfs(next_idx, current_chain)

    for flow_idx in range(num_flows):
        if not visited[flow_idx]:
            chain = []
            dfs(flow_idx, chain)
            if len(chain) > 1:
                chain_flows.append(chain)

    chain_member_set = {fi for chain in chain_flows for fi in chain}
    unrelated_flows = [i for i in range(num_flows)
                       if i not in chain_member_set]

    return chain_flows, unrelated_flows


# ── 链流优先级计算 ────────────────────────────────────────────────
def calculate_weighted_priority_chain(
    chain_flows: List[List[int]],
    flows_df: pd.DataFrame,
    w1: float = RACFP_W1,
    w2: float = RACFP_W2,
    w3: float = RACFP_W3,
) -> Tuple[List[List[int]], List[Tuple[int, float]]]:
    """
    计算链流组的加权优先级并排序（降序）。

    归一化说明：
      priority: 反转后归一化（7→0, 0→1；高优先级数值小→归一化后大）
      size:     正向归一化（越大越先调度，占用资源多需优先）
      deadline: 倒数归一化（deadline越小→紧迫度越高→排序靠前）
    """
    if flows_df.index.name != 'flow_id' and 'flow_id' in flows_df.columns:
        flows_df = flows_df.set_index('flow_id')

    max_priority = 7
    min_priority = 0
    max_size     = flows_df['size'].max() if 'size' in flows_df else 1500.0
    min_size     = flows_df['size'].min() if 'size' in flows_df else 64.0
    max_deadline = flows_df['deadline'].max() if 'deadline' in flows_df else 200.0
    min_deadline = flows_df['deadline'].min() if 'deadline' in flows_df else 1.0

    size_range     = max(max_size - min_size, 1e-6)
    deadline_range = max((1/min_deadline) - (1/max_deadline), 1e-6)

    weighted_priorities = []
    for chain_id, chain in enumerate(chain_flows):
        total = 0.0
        for flow_id in chain:
            row = flows_df.loc[flow_id]
            p   = float(row['priority']) if 'priority' in row else 6.0
            s   = float(row['size'])     if 'size'     in row else 1500.0
            d   = float(row['deadline']) if 'deadline' in row else 1.0

            norm_p = _normalize_priority(p, min_priority, max_priority)
            norm_s = (s - min_size) / size_range
            norm_d = ((1.0/d) - (1.0/max_deadline)) / deadline_range
            total += w1 * norm_p + w2 * norm_s + w3 * norm_d

        avg = total / len(chain)
        weighted_priorities.append((chain_id, avg))

    weighted_priorities.sort(key=lambda x: x[1], reverse=True)
    sorted_chains = [chain_flows[cid] for cid, _ in weighted_priorities]

    return sorted_chains, weighted_priorities


def calculate_weighted_priority_single(
    unrelated_flow_ids: List[int],
    flows_df: pd.DataFrame,
    w1: float = RACFP_W1,
    w2: float = RACFP_W2,
    w3: float = RACFP_W3,
) -> Tuple[List[int], List[Tuple[int, float]]]:
    """
    计算孤立流的加权优先级并排序（降序）。
    归一化方法与链流相同，保持一致性。
    """
    if flows_df.index.name != 'flow_id' and 'flow_id' in flows_df.columns:
        flows_df = flows_df.set_index('flow_id')

    max_priority = 7; min_priority = 0
    max_size = flows_df['size'].max() if 'size' in flows_df else 1500.0
    min_size = flows_df['size'].min() if 'size' in flows_df else 64.0
    max_dl   = flows_df['deadline'].max() if 'deadline' in flows_df else 200.0
    min_dl   = flows_df['deadline'].min() if 'deadline' in flows_df else 1.0
    size_range = max(max_size - min_size, 1e-6)
    dl_range   = max((1/min_dl) - (1/max_dl), 1e-6)

    priority_list = []
    for flow_id in unrelated_flow_ids:
        row = flows_df.loc[flow_id]
        p = float(row.get('priority', 6))
        s = float(row.get('size', 1500))
        d = float(row.get('deadline', 1))
        norm_p = _normalize_priority(p, min_priority, max_priority)
        norm_s = (s - min_size) / size_range
        norm_d = ((1.0/d) - (1.0/max_dl)) / dl_range
        w = w1*norm_p + w2*norm_s + w3*norm_d
        priority_list.append((flow_id, w))

    priority_list.sort(key=lambda x: x[1], reverse=True)
    sorted_ids = [fid for fid, _ in priority_list]
    return sorted_ids, priority_list


def calculate_scheduling_units_priority(
    scheduling_units: List[List[int]],
    flows_df: pd.DataFrame,
    w1: float = RACFP_W1,
    w2: float = RACFP_W2,
    w3: float = RACFP_W3,
) -> Tuple[List[List[int]], List[Tuple[int, float]]]:
    """
    将链流组和单独流都视为调度单元，统一计算加权优先级。

    论文中的孤立流并不是“链流全部排完之后再处理”的尾部任务，而是长度为1
    的链流单元，也需要和多流链一起参与优先级排序。
    """
    if flows_df.index.name != 'flow_id' and 'flow_id' in flows_df.columns:
        flows_df = flows_df.set_index('flow_id')

    max_priority = 7
    min_priority = 0
    max_size = flows_df['size'].max() if 'size' in flows_df else 1500.0
    min_size = flows_df['size'].min() if 'size' in flows_df else 64.0
    max_dl = flows_df['deadline'].max() if 'deadline' in flows_df else 200.0
    min_dl = flows_df['deadline'].min() if 'deadline' in flows_df else 1.0
    size_range = max(max_size - min_size, 1e-6)
    dl_range = max((1/min_dl) - (1/max_dl), 1e-6)

    priorities = []
    for unit_id, unit in enumerate(scheduling_units):
        total = 0.0
        for flow_id in unit:
            row = flows_df.loc[flow_id]
            p = float(row.get('priority', 6))
            s = float(row.get('size', 1500))
            d = float(row.get('deadline', 1))
            norm_p = _normalize_priority(p, min_priority, max_priority)
            norm_s = (s - min_size) / size_range
            norm_d = ((1.0/d) - (1.0/max_dl)) / dl_range
            total += w1*norm_p + w2*norm_s + w3*norm_d
        priorities.append((unit_id, total / len(unit)))

    priorities.sort(key=lambda x: x[1], reverse=True)
    sorted_units = [scheduling_units[unit_id] for unit_id, _ in priorities]
    return sorted_units, priorities


# ── RACFP主流程 ──────────────────────────────────────────────────
class RACFP:
    """
    RACFP算法主类，封装完整链流划分与优先级排序流程。
    """

    def __init__(self, w1=RACFP_W1, w2=RACFP_W2, w3=RACFP_W3,
                 lambda_val=RACFP_LAMBDA):
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.lambda_val = lambda_val

    def run(
        self,
        flows_df: pd.DataFrame,
        relationship_matrix: np.ndarray,
    ) -> dict:
        """
        执行RACFP算法。

        Args:
            flows_df: 含(flow_id, src, dst, size, period, deadline, priority)的DataFrame
            relationship_matrix: DEP矩阵

        Returns:
            {
              'chain_flows': 排序后的链流组列表（flow_id列表的列表）,
              'unrelated_flows': 排序后的孤立流flow_id列表,
              'chain_priorities': 链流组权重列表,
              'unrelated_priorities': 孤立流权重列表,
              'scheduling_order': 完整调度顺序（链流组和孤立流合并）,
            }
        """
        num_flows = len(flows_df)

        # Step 1: 链流划分
        chain_flows, unrelated_ids = partition_chain_flows(
            relationship_matrix, num_flows
        )

        # Step 2: 将flow_index转为flow_id
        idx_to_id = {i: row['flow_id']
                     for i, (_, row) in enumerate(flows_df.iterrows())}

        chain_flows_by_id = [
            [idx_to_id[idx] for idx in chain] for chain in chain_flows
        ]
        unrelated_ids_by_id = [idx_to_id[idx] for idx in unrelated_ids]

        # Step 3: 分别保留链流和孤立流内部排序信息，便于日志和结果分析
        df_idx = flows_df.set_index('flow_id') if 'flow_id' in flows_df.columns \
                 else flows_df
        sorted_chains, chain_priorities = calculate_weighted_priority_chain(
            chain_flows_by_id, df_idx, self.w1, self.w2, self.w3
        )
        sorted_unrelated, unrelated_priorities = calculate_weighted_priority_single(
            unrelated_ids_by_id, df_idx, self.w1, self.w2, self.w3
        )

        # Step 4: 链流组和孤立流统一作为调度单元排序
        unit_candidates = chain_flows_by_id + [[fid] for fid in unrelated_ids_by_id]
        scheduling_order, unit_priorities = calculate_scheduling_units_priority(
            unit_candidates, df_idx, self.w1, self.w2, self.w3
        )

        return {
            'chain_flows': sorted_chains,
            'unrelated_flows': sorted_unrelated,
            'chain_priorities': chain_priorities,
            'unrelated_priorities': unrelated_priorities,
            'unit_priorities': unit_priorities,
            'scheduling_order': scheduling_order,
            'n_chains': len(sorted_chains),
            'n_unrelated': len(sorted_unrelated),
            'n_flows_in_chains': sum(len(c) for c in sorted_chains),
        }

    def print_summary(self, result: dict) -> None:
        print(f"链流组数量: {result['n_chains']}")
        print(f"  链流组内流数: {result['n_flows_in_chains']}")
        print(f"孤立流数量: {result['n_unrelated']}")
        for i, chain in enumerate(result['chain_flows'][:5]):
            print(f"  Chain-{i}: {chain}")
        if result['n_chains'] > 5:
            print(f"  ... 共{result['n_chains']}组")


# ── 结果保存 ─────────────────────────────────────────────────────
def save_racfp_result(result: dict, flows_df: pd.DataFrame,
                      output_dir: str) -> None:
    """保存RACFP划分结果到CSV"""
    os.makedirs(output_dir, exist_ok=True)
    if 'flow_id' in flows_df.columns:
        df = flows_df.set_index('flow_id')
    else:
        df = flows_df

    # 链流详情
    chain_rows = []
    for chain_id, chain in enumerate(result['chain_flows']):
        for flow_id in chain:
            row = df.loc[flow_id].to_dict()
            chain_rows.append({'chain_id': chain_id, 'flow_id': flow_id, **row})
    if chain_rows:
        pd.DataFrame(chain_rows).to_csv(
            os.path.join(output_dir, 'chain_flows.csv'), index=False)

    # 孤立流
    un_rows = []
    max_chain_id = result['n_chains']
    for i, flow_id in enumerate(result['unrelated_flows']):
        row = df.loc[flow_id].to_dict()
        un_rows.append({'chain_id': max_chain_id + i, 'flow_id': flow_id, **row})
    if un_rows:
        pd.DataFrame(un_rows).to_csv(
            os.path.join(output_dir, 'unrelated_flows.csv'), index=False)
