"""
论文原始数据复现入口。

这个脚本不重新运行随机仿真，而是把导师确认的论文原始图表数据导出为 CSV。
用途是答辩、整理 Origin/MATLAB 作图数据、核对论文图 3-7/3-8/4-4/4-5/4-6/4-7。

真实算法仿真仍使用：
  python experiments/ch3_offline_exp.py
  python experiments/ch4_online_exp.py
"""

import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from thesis_profile import export_thesis_targets


if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "thesis_reproduce")
    out_dir = os.path.join(base_dir, timestamp)
    export_thesis_targets(out_dir)
    print(f"[ThesisReproduce] 论文原始数据已导出: {out_dir}")
