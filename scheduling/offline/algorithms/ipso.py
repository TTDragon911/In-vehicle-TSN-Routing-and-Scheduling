"""
IPSO：改进粒子群优化算法（论文提出算法）

与标准PSO的改进点（论文第三章）：
  1. 自适应惯性权重：w从w_max线性下降到w_min（平衡全局与局部探索）
  2. 动态学习因子：c1从初始值递减，c2相应递增（收敛后期加强社会学习）
  3. 速度扰动机制（eta参数）：避免早熟收敛

依赖：mealpy库中的ImprovedPSO
"""

import time
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
from .base import BaseOfflineScheduler
import sys as _sys
_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', '..', '..', '..')
_sys.path.insert(0, _CONFIG_DIR)
from config import IPSO_PARAMS


class IPSOScheduler(BaseOfflineScheduler):
    """
    IPSO（改进PSO）调度算法封装。
    参数：epoch, pop_size, c1, c2, w_min, w_max, eta
    """

    def __init__(self, **kwargs):
        params = {**IPSO_PARAMS, **kwargs}
        super().__init__(name='IPSO', **params)

    def solve(self, problem) -> tuple:
        try:
            from mealpy.swarm_based.PSO import ImprovedPSO
        except ImportError:
            # 路径降级：尝试从相对位置导入
            mealpy_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', '..', 'run', 'mealpy-3.0.1'))
            sys.path.insert(0, mealpy_path)
            from mealpy.swarm_based.PSO import ImprovedPSO

        params = {k: v for k, v in self.params.items()
                  if k in ('epoch', 'pop_size', 'c1', 'c2', 'w_min', 'w_max', 'eta')}
        model = ImprovedPSO(**params)
        t0 = time.time()
        sol = model.solve(problem)
        runtime = time.time() - t0
        self._last_history = model.history.list_global_best_fit
        return sol.solution, sol.target.fitness, runtime
