"""IGWO：改进灰狼优化算法（对比算法）"""

import time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler
sys.path.insert(0, os.path.normpath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', '..')))
from config import IGWO_PARAMS


class IGWOScheduler(BaseOfflineScheduler):
    """IGWO 离线调度基线，用于检验不同元启发式优化器的调度效果。"""

    def __init__(self, **kwargs):
        params = {**IGWO_PARAMS, **kwargs}
        super().__init__(name='IGWO', **params)

    def solve(self, problem) -> tuple:
        """使用 ImprovedGWO 搜索满足 GCL 约束的发送偏移量。"""

        try:
            from mealpy.swarm_based.IGWO import ImprovedGWO
        except ImportError:
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.swarm_based.IGWO import ImprovedGWO

        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'a_min', 'a_max', 'tabu_size')}
        model = ImprovedGWO(**params)
        t0 = time.time()
        sol = model.solve(problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime
