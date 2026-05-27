"""PSO：标准粒子群优化（对比算法）"""

import time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler
sys.path.insert(0, os.path.normpath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', '..')))
from config import PSO_PARAMS


class PSOScheduler(BaseOfflineScheduler):
    """标准 PSO 离线调度基线，用于隔离 IPSO 改进机制的贡献。"""

    def __init__(self, **kwargs):
        params = {**PSO_PARAMS, **kwargs}
        super().__init__(name='PSO', **params)

    def solve(self, problem) -> tuple:
        """使用 OriginalPSO 在统一目标函数上搜索发送偏移量。"""

        try:
            from mealpy.swarm_based.PSO import OriginalPSO
        except ImportError:
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.swarm_based.PSO import OriginalPSO

        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'c1', 'c2', 'w')}
        model = OriginalPSO(**params)
        t0 = time.time()
        sol = model.solve(problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime
