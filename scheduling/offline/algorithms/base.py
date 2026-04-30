"""
离线调度算法基类接口

新增对比算法只需：
  1. 继承 BaseOfflineScheduler
  2. 实现 solve(problem) 方法
  3. 在 algorithms/__init__.py 中注册算法名

接口规范保证所有算法可在实验框架中无缝替换。
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseOfflineScheduler(ABC):
    """
    离线调度算法基类（Strategy模式接口）

    子类需实现:
      solve(problem) → (solution, fitness, runtime_s)
    """

    def __init__(self, name: str, **kwargs):
        self.name = name
        self.params = kwargs
        self._last_history = None   # 收敛曲线（epoch→fitness列表）

    @abstractmethod
    def solve(self, problem) -> tuple:
        """
        求解调度问题。

        Args:
            problem: mealpy Problem对象（含obj_func和bounds）

        Returns:
            (solution, fitness, runtime_s)
            solution: List[float]，每条流的发送时间偏移
            fitness:  float，目标函数值
            runtime_s: float，运行时间（秒）
        """

    def get_fitness_history(self) -> list:
        """返回优化过程中全局最优fitness变化历史（用于收敛曲线对比）"""
        return self._last_history or []

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}', params={self.params})"
