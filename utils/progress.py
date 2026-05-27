"""训练进度条兼容层。"""


class _SilentProgress:
    """tqdm 不可用时的轻量替代对象，保留 set_postfix 接口。"""

    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, *args, **kwargs):
        """兼容 tqdm.set_postfix 调用，在静默模式下不产生输出。"""

        return None


def get_tqdm():
    """
    返回 tqdm；如果环境未安装 tqdm，则返回静默进度条。

    在线算法训练代码会调用 set_postfix 更新状态，因此不能简单退化为 range。
    """
    try:
        from tqdm import tqdm
        return tqdm
    except ImportError:
        def _tqdm(iterable, **kwargs):
            """返回静默进度条包装器。"""

            return _SilentProgress(iterable)
        return _tqdm
