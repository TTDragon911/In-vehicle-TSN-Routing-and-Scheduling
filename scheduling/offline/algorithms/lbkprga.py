"""
LB-KPR+GA：负载均衡K最短路径路由 + 遗传算法GCL调度

复现论文: "A Joint Routing and Time-Slot Scheduling Load Balancing
Algorithm for In-Vehicle TSN" (IEEE, 2025)
在本项目25节点车内拓扑和数据集上适配复现。

Stage 1 (LB-KPR): 负载均衡K最短路径路由
  - 按period升序分配路径（周期短的流优先）
  - cost = 路径跳数 + 路径上已有流数量之和
  - 用networkx.shortest_simple_paths替代论文中缺失的new_version_ksp04模块

Stage 2 (GA):     遗传算法GCL时隙偏移优化
  - 使用与IPSO/PSO/GSKA/IGWO相同的目标函数，保证比较公平性
  - mealpy.evolutionary_based.GA.BaseGA
"""

import time, sys, os, itertools
import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler

sys.path.insert(0, os.path.normpath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', '..')))
from config import OFFLINE_BANDWIDTH_BPS

_GA_PARAMS = {
    'epoch':    30,
    'pop_size': 100,
    'pc':       0.9,    # 交叉概率
    'pm':       0.05,   # 变异概率
}


class LBKPRGAScheduler(BaseOfflineScheduler):
    """
    负载均衡K最短路径路由 + 遗传算法调度基线。

    Reference: "A Joint Routing and Time-Slot Scheduling Load Balancing
    Algorithm for In-Vehicle TSN", IEEE Transactions, 2025.
    """

    def __init__(self, flows_df=None, G=None,
                 rel_mat=None, flow_index=None, lcm_ms=None,
                 seed=42, K=3, initial_link_schedule=None, **kwargs):
        params = {**_GA_PARAMS, **kwargs}
        super().__init__(name='LB-KPR+GA', **params)
        self.flows_df   = flows_df
        self.G          = G
        self.rel_mat    = rel_mat
        self.flow_index = flow_index
        self.lcm_ms     = lcm_ms
        self.K          = K
        self.initial_link_schedule = initial_link_schedule
        self._modified_flows_df = None

    # ── Stage 1: LB-KPR路由 ──────────────────────────────────────

    def _lbkpr_routing(self) -> pd.DataFrame:
        """
        负载均衡K最短路径路由。
        返回更新了path列的flows_df副本（不修改原始DataFrame）。
        """
        df = self.flows_df.copy()
        # 转无向图：链路双向可用，与论文拓扑模型一致
        G_ud = self.G.to_undirected() if self.G.is_directed() else self.G
        link_load: dict = {}   # {(u,v): 已分配流数量}，用于实时更新负载
        routes: dict = {}

        # 按period升序分配路径：周期短的TT流（如雷达5ms）实时性更强，优先获得负载低的路径
        for _, row in df.sort_values('period').iterrows():
            fid = int(row['flow_id'])
            src = int(row['src'])
            dst = int(row['dst'])

            if src == dst:   # 本地流无需路由（不应出现，防御性处理）
                routes[fid] = [src]
                continue

            try:
                # 取前K条最短简单路径（无重复节点），替代论文中已丢失的new_version_ksp04模块
                cands = list(itertools.islice(
                    nx.shortest_simple_paths(G_ud, src, dst), self.K))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                cands = []

            if not cands:    # 拓扑不连通时该流无法调度
                routes[fid] = []
                continue

            best, best_cost = cands[0], float('inf')
            for path in cands:
                edges = list(zip(path[:-1], path[1:]))
                # link_load同时查(u,v)和(v,u)：无向图中两个方向共享同一链路容量
                load  = sum(link_load.get(e, link_load.get((e[1], e[0]), 0))
                            for e in edges)
                cost  = len(path) + load   # 论文式：cost = 路径跳数 + 路径总负载
                if cost < best_cost:
                    best, best_cost = path, cost

            # 选定路径后更新链路负载，影响后续流的cost计算（负载均衡的关键）
            for e in zip(best[:-1], best[1:]):
                link_load[e] = link_load.get(e, 0) + 1
            routes[fid] = best

        df['path'] = df['flow_id'].apply(lambda fid: routes.get(int(fid), []))
        return df

    def get_modified_flows_df(self) -> pd.DataFrame:
        """返回LB-KPR路由后的flows_df，供ch3_offline_exp中generate_gcl使用。"""
        return self._modified_flows_df if self._modified_flows_df is not None \
               else self.flows_df

    # ── Stage 2: GA求解 ──────────────────────────────────────────

    def solve(self, problem) -> tuple:
        try:
            from mealpy.evolutionary_based.GA import BaseGA
        except ImportError:
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__),
                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.evolutionary_based.GA import BaseGA

        t0 = time.time()

        # Stage 1: 路由 — 在有拓扑信息时运行，否则降级为原problem路由
        active_problem = problem
        if self.flows_df is not None and self.G is not None:
            self._modified_flows_df = self._lbkpr_routing()
            active_problem = self._rebuild_problem(problem)

        # Stage 2: GA调度
        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'pc', 'pm')}
        model = BaseGA(**params)
        sol   = model.solve(active_problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime

    def _rebuild_problem(self, original_problem):
        """用LB-KPR路由后的路径重建mealpy Problem，目标函数使用新paths。"""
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

        # _modified_flows_df只改了path列，flow_id和行顺序与原flows_df完全一致
        # 因此new_flow_index与原flow_index映射相同，但显式重建避免隐式依赖
        new_flow_index = {int(row['flow_id']): idx
                          for idx, row in self._modified_flows_df.iterrows()}
        obj_fn = make_objective_function(
            self._modified_flows_df, self.rel_mat,
            new_flow_index, self.lcm_ms, OFFLINE_BANDWIDTH_BPS,
            initial_link_schedule=self.initial_link_schedule)

        return Problem(obj_func=obj_fn,
                       bounds=original_problem.bounds,
                       minmax='min',
                       log_to='none')
