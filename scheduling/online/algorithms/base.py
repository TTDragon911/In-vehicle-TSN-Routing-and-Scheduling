"""
在线调度算法基类接口

新增在线对比算法步骤：
  1. 新建 <algo>.py，继承 BaseOnlineScheduler
  2. 实现 train() 和 online_inference() 两个方法
  3. 在 __init__.py 中注册

统一接口保证所有算法可在 ch4_online_exp.py 中无缝切换。
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseOnlineScheduler(ABC):
    """
    在线调度算法基类。

    子类需实现：
      train(n_epochs, steps_per_epoch)   — 离线预训练
      online_inference(...)              — 在线推理决策

    在线推理返回格式（固定）：
      {flow_id: {'success': bool, 'e2e_us': float|None, 'inference_us': float}}
    """

    def __init__(self, name: str, seed: int = 42):
        self.name    = name
        self.seed    = seed
        self.trained = False
        self.G       = None    # 网络拓扑（由实验框架注入）
        self.rng     = np.random.default_rng(seed)

    @abstractmethod
    def train(self, n_epochs: int = 500, steps_per_epoch: int = 64, **kwargs):
        """离线预训练（Chapter 4：在动态场景前的预热）"""

    @abstractmethod
    def online_inference(
        self,
        target_flows: list,
        dep_matrix: np.ndarray,
        flow_index: dict,
        slot_matrix,
        scheduled_info: dict,
        failed_edge=None,
    ) -> dict:
        """
        在线推理：对target_flows进行快速调度决策。

        Args:
            target_flows: 待调度流列表（TT突发流或故障后重调度流）
            dep_matrix:   依赖关系矩阵
            flow_index:   {flow_id: dep_matrix行索引}
            slot_matrix:  当前时隙占用状态（可读写）
            scheduled_info: {flow_id: {path, start_us, end_us}} 已调度流信息
            failed_edge:  故障链路 (u,v) 或 None

        Returns:
            {flow_id: {'success': bool, 'e2e_us': float|None, 'inference_us': float}}
        """

    def _get_candidate_paths(self, flow_i: dict, K: int = 3) -> list:
        """
        获取flow_i的K条候选路径（活跃图上的K最短路径）。
        子类可重写以使用预计算路径库。
        """
        from itertools import islice
        import networkx as nx
        from network.topology import get_active_graph

        src, dst = flow_i['src'], flow_i['dst']
        active_G = get_active_graph(self.G)
        try:
            paths = list(islice(
                nx.shortest_simple_paths(active_G, src, dst), K))
        except Exception:
            paths = []
        while len(paths) < K:
            paths.append([])
        return paths

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}', trained={self.trained})"
