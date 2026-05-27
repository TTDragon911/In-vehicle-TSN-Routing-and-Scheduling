"""
LB-KPR+GA对比算法调度器。

该调度器包含两个阶段：
  1. LB-KPR路由阶段：从K条最短路径候选中，结合路径长度和当前链路负载
     为每条业务流选择传输路径。
  2. GA调度阶段：在选定路径上搜索业务流发送偏移量，并使用统一的离线GCL
     目标函数进行评价。
"""

import itertools
import os
import sys
import time

import networkx as nx
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler

sys.path.insert(0, os.path.normpath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', '..')))
from config import OFFLINE_BANDWIDTH_BPS

_GA_PARAMS = {
    'epoch': 30,
    'pop_size': 100,
    'pc': 0.9,    # 交叉概率
    'pm': 0.05,   # 变异概率
}


class LBKPRGAScheduler(BaseOfflineScheduler):
    """
    负载均衡K最短路径路由与GA门控调度联合求解器。

    参数：
        flows_df: 业务流表。启用路径选择时必须提供。
        G: NetworkX拓扑图。启用路径选择时必须提供。
        rel_mat: 用于目标函数评价的DEP依赖矩阵。
        flow_index: flow_id到解向量位置的映射。
        lcm_ms: 调度超周期，单位为毫秒。
        K: 每条业务流考虑的最短路径候选数量。
        initial_link_schedule: 顺序调度时继承的已有链路占用。
    """

    def __init__(self, flows_df=None, G=None,
                 rel_mat=None, flow_index=None, lcm_ms=None,
                 seed=42, K=3, initial_link_schedule=None, **kwargs):
        params = {**_GA_PARAMS, **kwargs}
        super().__init__(name='LB-KPR+GA', **params)
        self.flows_df = flows_df
        self.G = G
        self.rel_mat = rel_mat
        self.flow_index = flow_index
        self.lcm_ms = lcm_ms
        self.K = K
        self.initial_link_schedule = initial_link_schedule
        self._modified_flows_df = None

    def _lbkpr_routing(self) -> pd.DataFrame:
        """
        为全部业务流选择负载均衡路径。

        返回：
            返回flows_df的副本，其中path列被替换为每条业务流选出的路径；
            原始flows_df不会被修改。
        """
        df = self.flows_df.copy()
        # 候选路径在无向拓扑视图上计算，便于复用双向物理链路。
        G_ud = self.G.to_undirected() if self.G.is_directed() else self.G
        link_load: dict = {}
        routes: dict = {}

        # 周期较短的业务流优先选路，后续业务流会感知已累积的链路负载。
        for _, row in df.sort_values('period').iterrows():
            fid = int(row['flow_id'])
            src = int(row['src'])
            dst = int(row['dst'])

            if src == dst:
                routes[fid] = [src]
                continue

            try:
                cands = list(itertools.islice(
                    nx.shortest_simple_paths(G_ud, src, dst), self.K))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                cands = []

            if not cands:
                routes[fid] = []
                continue

            best, best_cost = cands[0], float('inf')
            for path in cands:
                edges = list(zip(path[:-1], path[1:]))
                # 无向链路的两个方向共享同一份负载统计。
                load = sum(link_load.get(e, link_load.get((e[1], e[0]), 0))
                           for e in edges)
                cost = len(path) + load
                if cost < best_cost:
                    best, best_cost = path, cost

            for e in zip(best[:-1], best[1:]):
                link_load[e] = link_load.get(e, 0) + 1
            routes[fid] = best

        df['path'] = df['flow_id'].apply(lambda fid: routes.get(int(fid), []))
        return df

    def get_modified_flows_df(self) -> pd.DataFrame:
        """返回solve()后的选路业务流表；若尚未选路则返回原始业务流表。"""
        return (self._modified_flows_df
                if self._modified_flows_df is not None
                else self.flows_df)

    def solve(self, problem) -> tuple:
        """
        若提供拓扑数据，则先执行LB-KPR选路，再执行GA调度。

        参数：
            problem: mealpy的Problem对象。选路完成后会重建Problem，
                使目标函数使用LB-KPR选择后的路径。

        返回：
            三元组(solution, fitness, runtime_s)，分别表示最优解、
            适应度值和运行时间。
        """
        try:
            from mealpy.evolutionary_based.GA import BaseGA
        except ImportError:
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__),
                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.evolutionary_based.GA import BaseGA

        t0 = time.time()

        active_problem = problem
        if self.flows_df is not None and self.G is not None:
            self._modified_flows_df = self._lbkpr_routing()
            active_problem = self._rebuild_problem(problem)

        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'pc', 'pm')}
        model = BaseGA(**params)
        sol = model.solve(active_problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime

    def _rebuild_problem(self, original_problem):
        """重建mealpy Problem，使目标函数基于选路后的业务流表计算。"""
        if self.rel_mat is None or self.flow_index is None or self.lcm_ms is None:
            return original_problem

        try:
            from mealpy.utils.problem import Problem
        except ImportError:
            return original_problem

        try:
            from scheduling.offline.gcl_optimizer import make_objective_function
        except ImportError:
            sys.path.insert(0, os.path.normpath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..')))
            from scheduling.offline.gcl_optimizer import make_objective_function

        new_flow_index = {
            int(row['flow_id']): idx
            for idx, row in self._modified_flows_df.iterrows()
        }
        obj_fn = make_objective_function(
            self._modified_flows_df, self.rel_mat,
            new_flow_index, self.lcm_ms, OFFLINE_BANDWIDTH_BPS,
            initial_link_schedule=self.initial_link_schedule)

        return Problem(obj_func=obj_fn,
                       bounds=original_problem.bounds,
                       minmax='min',
                       log_to='none')
