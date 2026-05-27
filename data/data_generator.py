"""
车载TSN数据生成器

功能：
  1. 基于固定拓扑生成的静态流集（含最短路径）→ CSV文件
  2. 为不同规模（50/100/150/200/250/300条流）生成实验数据集
  3. 为在线调度实验生成带有依赖关系的初始静态流集

"""

import os, sys, pandas as pd, numpy as np, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from network.topology import build_invehicle_topology, get_end_systems, get_thesis_flow_nodes, topology_summary
from network.flow_model import generate_random_flows, get_baseline_static_flows, TrafficClass
from scheduling.offline.dep_matrix import generate_dep_matrix
from thesis_profile import THESIS_PROFILE
from config import (
    BW_BACKBONE_BPS,
    N_QUEUES,
    PROP_DELAY_US_PER_M,
    CABLE_LENGTH_BACKBONE_M,
    SW_PROC_DELAY_US,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_GENERATED_DIR = os.path.join(_HERE, 'generated')


def _shortest_path_safe(G, src, dst):
    """
    在当前拓扑上为业务流计算基础路由路径。

    数据集生成阶段只为合法业务端点计算端到端路径；若端点组合在活动拓扑上不可达，
    返回空路径，后续调度阶段会将该流视为不可调度输入。
    """

    active = nx.DiGraph()
    active.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        if not d.get('failed', False):
            active.add_edge(u, v, **d)
    try:
        return nx.shortest_path(active.to_undirected(), src, dst)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def generate_flowset_csv(
    n: int,
    output_dir: str = None,
    seed: int = 42,
    include_path: bool = True,
) -> pd.DataFrame:
    """
    生成包含N条流的数据集并保存为CSV。

    CSV列格式（兼容原有RACFP.py的读取接口）：
      flow_id, src, dst, size, period, deadline, priority, path, tc

    Args:
        n: 流数量
        output_dir: 输出目录（默认为 data/generated/{n}flows/）
        seed: 随机种子
        include_path: 是否计算并包含最短路径

    Returns:
        flows_df: pandas DataFrame
    """
    if output_dir is None:
        output_dir = os.path.join(_GENERATED_DIR, f'{n}flows')
    os.makedirs(output_dir, exist_ok=True)

    G = build_invehicle_topology()
    flow_nodes = get_thesis_flow_nodes(G)

    flows = generate_random_flows(
        n,
        flow_nodes,
        seed=seed,
        profile=THESIS_PROFILE,
        graph=G,
    )

    if include_path:
        for flow in flows:
            path = _shortest_path_safe(G, flow.src, flow.dst)
            flow.path = path

    rows = [f.to_dict() for f in flows]
    df   = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, '1_flowset.csv'), index=False)
    print(f"[DataGen] 生成 {n} 条流 → {output_dir}/1_flowset.csv")
    return df


def generate_topology_csv(output_dir: str) -> None:
    """
    生成拓扑CSV文件（节点表 + 边表），格式兼容原有CSV加载接口。
    """
    os.makedirs(output_dir, exist_ok=True)
    G = build_invehicle_topology()

    # 节点表
    node_rows = []
    for n, d in G.nodes(data=True):
        ntype = d.get('type', 'EndSystem')
        # 映射回原有CSV的type字符串
        type_map = {'VCC': 'Center Server', 'ZCU': 'Region Controller',
                    'Switch': 'Switch', 'EndSystem': 'EndSystem'}
        node_rows.append({'node': n, 'type': type_map.get(ntype, ntype),
                          'label': d.get('label', str(n))})
    pd.DataFrame(node_rows).to_csv(os.path.join(output_dir, '1_nodes.csv'), index=False)

    # 边表（无向边，每条边只保存一次）
    seen = set()
    edge_rows = []
    for u, v, d in G.edges(data=True):
        key = tuple(sorted((u, v)))
        if key in seen:
            continue
        seen.add(key)
        edge_rows.append({
            'src': u, 'dst': v,
            'rate': d.get('bandwidth', BW_BACKBONE_BPS),
            'q_num': d.get('n_queues', N_QUEUES),
            't_proc': d.get('proc_delay_us', SW_PROC_DELAY_US),
            't_prop': d.get('prop_delay_us', PROP_DELAY_US_PER_M * CABLE_LENGTH_BACKBONE_M),
        })
    pd.DataFrame(edge_rows).to_csv(os.path.join(output_dir, '1_topo.csv'), index=False)
    print(f"[DataGen] 拓扑文件已保存至 {output_dir}/")


def generate_dep_matrix_csv(flows_df: pd.DataFrame, output_dir: str,
                              seed: int = 42) -> np.ndarray:
    """生成依赖关系矩阵并保存为CSV"""
    os.makedirs(output_dir, exist_ok=True)
    rel_mat = generate_dep_matrix(flows_df, seed=seed)
    pd.DataFrame(rel_mat).to_csv(
        os.path.join(output_dir, 'relationship_matrix.csv'),
        header=False, index=False)
    print(f"[DataGen] 依赖矩阵已保存至 {output_dir}/relationship_matrix.csv")
    return rel_mat


def load_or_generate_flows(G, n: int = 100, seed: int = 42) -> list:
    """
    加载或随机生成在线调度用的静态流列表（dict格式，含path）。
    优先从生成目录加载；若缓存不存在，则按需生成。
    """
    csv_path = os.path.join(_GENERATED_DIR, f'{n}flows', '1_flowset.csv')

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        flows = []
        for _, row in df.iterrows():
            import ast
            path = []
            try:
                path = ast.literal_eval(str(row.get('path', '[]')))
            except Exception:
                path = []
            flows.append({
                'flow_id':    int(row['flow_id']),
                'type':       str(row.get('traffic_kind', row.get('type', 'BE'))),
                'src':        int(row['src']),
                'dst':        int(row['dst']),
                'size_bytes': int(row['size']),
                'period_us':  int(float(row['period']) * 1000),
                'deadline_us': int(float(row['deadline']) * 1000),
                'priority':   int(row['priority']),
                'service_type': str(row.get('service_type', 'be')),
                'path':       path,
            })
        return flows

    # Cache miss: generate the requested static flow set on demand.
    flow_nodes = get_thesis_flow_nodes(G)
    rand_flows = generate_random_flows(
        n,
        flow_nodes,
        seed=seed,
        profile=THESIS_PROFILE,
        graph=G,
    )
    flows = []
    for f in rand_flows:
        path = _shortest_path_safe(G, f.src, f.dst)
        flows.append({
            'flow_id':    f.flow_id,
            'type':       f.traffic_kind,
            'src':        f.src,
            'dst':        f.dst,
            'size_bytes': f.size_bytes,
            'period_us':  int(f.period_ms * 1000),
            'deadline_us': int(f.deadline_ms * 1000),
            'priority':   f.priority,
            'service_type': f.service_type,
            'path':       path,
        })
    return flows


def setup_all_datasets(sizes=None):
    """
    批量生成所有实验数据集（第三章用）。
    包含：流集CSV、拓扑CSV、依赖矩阵CSV
    """
    if sizes is None:
        try:
            from config import CH3_FLOW_SIZES
            sizes = CH3_FLOW_SIZES
        except ImportError:
            # 正常运行时优先读取 config.CH3_FLOW_SIZES。
            sizes = [50, 100, 150, 200, 250, 300]

    # 拓扑CSV（所有规模共用同一拓扑）
    topo_dir = os.path.join(_GENERATED_DIR, 'topology')
    generate_topology_csv(topo_dir)

    for n in sizes:
        out_dir = os.path.join(_GENERATED_DIR, f'{n}flows')
        df = generate_flowset_csv(n, out_dir, seed=42)
        generate_dep_matrix_csv(df, out_dir, seed=42)
        print(f"[DataGen] {n}flows数据集准备完成")

    print("\n[DataGen] 所有数据集生成完成")
    print(f"目录：{_GENERATED_DIR}")


if __name__ == '__main__':
    setup_all_datasets()
