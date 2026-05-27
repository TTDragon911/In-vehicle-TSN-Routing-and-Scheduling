"""
RACFP链流划分模块。

该模块根据DEP依赖矩阵将业务流划分为链流组和孤立流，并进一步生成
有序调度单元。每个调度单元可以是包含多条业务流的依赖链，也可以是
单条孤立业务流。调度顺序由优先级、帧长度和截止期紧迫程度综合确定。
"""

import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from config import RACFP_LAMBDA, RACFP_W1, RACFP_W2, RACFP_W3


def _normalize_priority(priority: float, min_priority: float = 0.0,
                        max_priority: float = 7.0) -> float:
    """归一化PCP优先级，数值越大表示业务优先级越高。"""
    return (priority - min_priority) / max(max_priority - min_priority, 1e-6)


def partition_chain_flows(
    relationship_matrix: np.ndarray,
    num_flows: int,
) -> Tuple[List[List[int]], List[int]]:
    """
    基于依赖关系矩阵，使用DFS划分链流组。

    参数：
        relationship_matrix: 形状为(N,N)的DEP矩阵，取值为{-1,0,1,2}。
        num_flows: 业务流总数。

    返回：
        chain_flows: 链流组列表，每个链流组由业务流行号组成。
        unrelated_flows: 未归入多流链的业务流行号列表。
    """
    visited = [False] * num_flows
    chain_flows = []

    def dfs(idx: int, current_chain: List[int]) -> None:
        """沿 DEP 非零边遍历同一连通业务链。"""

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
    unrelated_flows = [
        i for i in range(num_flows) if i not in chain_member_set
    ]

    return chain_flows, unrelated_flows


def calculate_weighted_priority_chain(
    chain_flows: List[List[int]],
    flows_df: pd.DataFrame,
    w1: float = RACFP_W1,
    w2: float = RACFP_W2,
    w3: float = RACFP_W3,
) -> Tuple[List[List[int]], List[Tuple[int, float]]]:
    """
    计算链流组综合优先级，并按优先级从高到低排序。

    计算前分别对优先级、帧长度和截止期倒数进行归一化。帧越大、截止期
    越紧的链流组会获得更高的调度优先级。

    """
    if flows_df.index.name != 'flow_id' and 'flow_id' in flows_df.columns:
        flows_df = flows_df.set_index('flow_id')

    max_priority = 7
    min_priority = 0
    max_size = flows_df['size'].max() if 'size' in flows_df else 1500.0
    min_size = flows_df['size'].min() if 'size' in flows_df else 64.0
    max_deadline = (
        flows_df['deadline'].max() if 'deadline' in flows_df else 200.0
    )
    min_deadline = (
        flows_df['deadline'].min() if 'deadline' in flows_df else 1.0
    )

    size_range = max(max_size - min_size, 1e-6)
    deadline_range = max((1 / min_deadline) - (1 / max_deadline), 1e-6)

    weighted_priorities = []
    for chain_id, chain in enumerate(chain_flows):
        total = 0.0
        for flow_id in chain:
            row = flows_df.loc[flow_id]
            p = float(row['priority']) if 'priority' in row else 6.0
            s = float(row['size']) if 'size' in row else 1500.0
            d = float(row['deadline']) if 'deadline' in row else 1.0

            norm_p = _normalize_priority(p, min_priority, max_priority)
            norm_s = (s - min_size) / size_range
            norm_d = ((1.0 / d) - (1.0 / max_deadline)) / deadline_range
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
    """计算孤立流综合优先级，并按优先级从高到低排序。"""
    if flows_df.index.name != 'flow_id' and 'flow_id' in flows_df.columns:
        flows_df = flows_df.set_index('flow_id')

    max_priority = 7
    min_priority = 0
    max_size = flows_df['size'].max() if 'size' in flows_df else 1500.0
    min_size = flows_df['size'].min() if 'size' in flows_df else 64.0
    max_dl = flows_df['deadline'].max() if 'deadline' in flows_df else 200.0
    min_dl = flows_df['deadline'].min() if 'deadline' in flows_df else 1.0
    size_range = max(max_size - min_size, 1e-6)
    dl_range = max((1 / min_dl) - (1 / max_dl), 1e-6)

    priority_list = []
    for flow_id in unrelated_flow_ids:
        row = flows_df.loc[flow_id]
        p = float(row.get('priority', 6))
        s = float(row.get('size', 1500))
        d = float(row.get('deadline', 1))
        norm_p = _normalize_priority(p, min_priority, max_priority)
        norm_s = (s - min_size) / size_range
        norm_d = ((1.0 / d) - (1.0 / max_dl)) / dl_range
        w = w1 * norm_p + w2 * norm_s + w3 * norm_d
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
    将链流组和孤立流统一视为调度单元进行排序。

    孤立流会被表示为长度为1的调度单元，从而与多流链使用同一套
    综合优先级排序规则。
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
    dl_range = max((1 / min_dl) - (1 / max_dl), 1e-6)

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
            norm_d = ((1.0 / d) - (1.0 / max_dl)) / dl_range
            total += w1 * norm_p + w2 * norm_s + w3 * norm_d
        priorities.append((unit_id, total / len(unit)))

    priorities.sort(key=lambda x: x[1], reverse=True)
    sorted_units = [scheduling_units[unit_id] for unit_id, _ in priorities]
    return sorted_units, priorities


class RACFP:
    """执行链流划分和调度单元优先级排序。"""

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
        对业务流表和依赖矩阵执行RACFP划分。

        参数：
            flows_df: 业务流表，包含flow_id、size、deadline、priority
                以及路径相关字段。
            relationship_matrix: DEP矩阵，行列顺序与flows_df行顺序一致。

        返回：
            包含链流组、孤立流、优先级记录和最终调度顺序的字典。
        """
        num_flows = len(flows_df)

        # 先根据DEP矩阵提取存在依赖连接的链流组。
        chain_flows, unrelated_ids = partition_chain_flows(
            relationship_matrix, num_flows
        )

        # 将行号转换为稳定的flow_id，便于后续模块按业务流编号处理。
        idx_to_id = {
            i: row['flow_id'] for i, (_, row) in enumerate(flows_df.iterrows())
        }

        chain_flows_by_id = [
            [idx_to_id[idx] for idx in chain] for chain in chain_flows
        ]
        unrelated_ids_by_id = [idx_to_id[idx] for idx in unrelated_ids]

        # 分别保留链流组和孤立流的优先级记录，用于实验结果分析。
        df_idx = (
            flows_df.set_index('flow_id')
            if 'flow_id' in flows_df.columns
            else flows_df
        )
        sorted_chains, chain_priorities = calculate_weighted_priority_chain(
            chain_flows_by_id, df_idx, self.w1, self.w2, self.w3
        )
        sorted_unrelated, unrelated_priorities = (
            calculate_weighted_priority_single(
                unrelated_ids_by_id, df_idx, self.w1, self.w2, self.w3
            )
        )

        # 将链流组和孤立流统一作为调度单元，得到最终调度顺序。
        unit_candidates = chain_flows_by_id + [
            [fid] for fid in unrelated_ids_by_id
        ]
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
        """打印RACFP划分结果摘要，主要用于命令行调试。"""
        print(f"链流组数量: {result['n_chains']}")
        print(f"  链流组内业务流数量: {result['n_flows_in_chains']}")
        print(f"孤立流数量: {result['n_unrelated']}")
        for i, chain in enumerate(result['chain_flows'][:5]):
            print(f"  Chain-{i}: {chain}")
        if result['n_chains'] > 5:
            print(f"  ... 共{result['n_chains']}组")


def save_racfp_result(result: dict, flows_df: pd.DataFrame,
                      output_dir: str) -> None:
    """将RACFP划分结果保存为CSV文件。"""
    os.makedirs(output_dir, exist_ok=True)
    if 'flow_id' in flows_df.columns:
        df = flows_df.set_index('flow_id')
    else:
        df = flows_df

    # 保存链流组详情。
    chain_rows = []
    for chain_id, chain in enumerate(result['chain_flows']):
        for flow_id in chain:
            row = df.loc[flow_id].to_dict()
            chain_rows.append({'chain_id': chain_id, 'flow_id': flow_id, **row})
    if chain_rows:
        pd.DataFrame(chain_rows).to_csv(
            os.path.join(output_dir, 'chain_flows.csv'), index=False)

    # 保存孤立流详情。
    un_rows = []
    max_chain_id = result['n_chains']
    for i, flow_id in enumerate(result['unrelated_flows']):
        row = df.loc[flow_id].to_dict()
        un_rows.append({'chain_id': max_chain_id + i, 'flow_id': flow_id, **row})
    if un_rows:
        pd.DataFrame(un_rows).to_csv(
            os.path.join(output_dir, 'unrelated_flows.csv'), index=False)
