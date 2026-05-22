"""
论文原始数据复现入口。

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
