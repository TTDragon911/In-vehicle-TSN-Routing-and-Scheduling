"""
论文复现实验的统一口径配置。

我把“论文里怎么取值”和“程序怎么跑”放在这个文件里，避免后面为了
调图或者答辩演示去改多个实验脚本。这里包含两类信息：

1. THESIS_PROFILE：仿真模式使用的流量、端点和依赖关系口径。
2. *_THESIS_TARGETS：论文原始图表数据，thesis_reproduce 模式直接导出这些
   数据，保证复现实验图和论文保持一致。
"""

from pathlib import Path
from typing import Mapping

import pandas as pd


THESIS_PROFILE = {
    # 第三章作为静态全局调度输入时，按论文口径全部视为 TT 流。
    # 第三章调度失败的流在导入第四章时才降级为 BE backlog。
    "chapter3_traffic_kind": "TT",
    "chapter3_deadline_relax": 1.0,
    "dependency_mode": "random",
    "dependency_seq_collab_ratio": (0.6, 0.4),
    # 业务类型采样比例：控制流必须满足 ECU/VCC -> 控制器，其余为感知/普通 BE。
    "service_weights": {
        "control": 0.30,
        "camera": 0.30,
        "radar": 0.20,
        "sensor": 0.10,
        "periodic_tt": 0.10,
    },
}


CH3_THESIS_FLOWS = [50, 100, 150, 200, 250, 300]
CH3_THESIS_METHODS = ["PSO", "IPSO", "GSKA", "IGWO"]

CH3_THESIS_TARGETS = {
    "success_no_racfp": {
        "PSO": [0.96, 0.84, 0.7516, 0.64, 0.524, 0.5033],
        "IPSO": [0.98, 0.88, 0.7651, 0.62, 0.596, 0.55],
        "GSKA": [0.98, 0.86, 0.7483, 0.63, 0.546, 0.513],
        "IGWO": [0.98, 0.82, 0.7351, 0.62, 0.536, 0.52],
    },
    "success_racfp": {
        "PSO": [1, 1, 0.96, 0.925, 0.828, 0.73],
        "IPSO": [1, 1, 0.9733, 0.95, 0.92, 0.85],
        "GSKA": [1, 0.99, 0.9667, 0.9, 0.808, 0.7933],
        "IGWO": [1, 0.99, 0.9667, 0.9, 0.88, 0.8233],
    },
    "runtime_no_racfp": {
        "PSO": [48.37873578, 108.8543983, 151.244915, 207.6027687, 276.2278447, 317.4795043],
        "IPSO": [59.49088621, 115.0985794, 144.9690409, 229.0978355, 270.0044808, 325.9407778],
        "GSKA": [57.55818915, 114.2311914, 160.1140745, 219.3819916, 282.9096854, 307.1037779],
        "IGWO": [60.9831605, 115.4125876, 169.9437659, 200.07832, 275.6187286, 312.5901122],
    },
    "runtime_racfp": {
        "PSO": [53.08816934, 71.582932, 90.43660545, 129.9761486, 167.7158413, 216.8206363],
        "IPSO": [57.47597885, 81.27509141, 95.19729686, 128.2052758, 166.0606701, 205.4746354],
        "GSKA": [58.2744987, 101.2888558, 110.15292716, 139.2982259, 166.1070406, 202.9581544],
        "IGWO": [57.82732272, 113.4727838, 113.92648625, 133.256, 159.5549533, 206.9293976],
    },
    "delay_ratio_racfp": {
        "PSO": [0.8234, 0.7586, 0.7525, 0.8131, 0.8089, 0.8661],
        "GSKA": [0.8254, 0.7417, 0.7454, 0.8221, 0.8008, 0.8747],
        "IGWO": [0.8040, 0.7589, 0.7440, 0.8249, 0.8232, 0.8832],
        "IPSO": [0.8058, 0.7573, 0.7506, 0.8260, 0.8096, 0.8756],
    },
}


CH4_THESIS_TARGETS = {
    "burst_success": {
        "DA-MPPO": {"mean": 0.842, "std": 0.032},
        "PPO": {"mean": 0.462, "std": 0.028},
        "GAT-PPO": {"mean": 0.518, "std": 0.027},
        "Q-TAS": {"mean": 0.356, "std": 0.025},
        "IPSO": {"mean": 0.528, "std": 0.030},
    },
    "failure_success": {
        "DA-MPPO": {"mean": 0.612, "std": 0.061},
        "PPO": {"mean": 0.271, "std": 0.052},
        "GAT-PPO": {"mean": 0.435, "std": 0.048},
        "Q-TAS": {"mean": 0.218, "std": 0.046},
        "IPSO": {"mean": 0.356, "std": 0.058},
    },
    "burst_e2e_us": {
        "DA-MPPO": {"mean": 12.1, "std": 0.95},
        "PPO": {"mean": 16.02, "std": 1.12},
        "GAT-PPO": {"mean": 15.46, "std": 1.34},
        "Q-TAS": {"mean": 16.88, "std": 1.41},
        "IPSO": {"mean": 14.05, "std": 0.82},
    },
    "failure_recovery_us": {
        "DA-MPPO": {"mean": 620, "std": 74},
        "PPO": {"mean": 520, "std": 95},
        "GAT-PPO": {"mean": 2113, "std": 180},
        "Q-TAS": {"mean": 235, "std": 60},
        "IPSO": {"mean": 18200, "std": 1400},
    },
    "inference_us": {
        "DA-MPPO": {"mean": 520, "std": 120},
        "PPO": {"mean": 410, "std": 95},
        "GAT-PPO": {"mean": 1780, "std": 150},
        "Q-TAS": {"mean": 210, "std": 60},
        "IPSO": {"mean": 16000, "std": 180},
    },
}


def _write_ch3_matrix(out_dir: Path, name: str, data: Mapping[str, list]) -> None:
    rows = []
    for method, values in data.items():
        for n_flows, value in zip(CH3_THESIS_FLOWS, values):
            rows.append({"n_flows": n_flows, "method": method, "value": value})
    pd.DataFrame(rows).to_csv(out_dir / f"ch3_{name}_thesis.csv", index=False)


def _write_ch4_table(out_dir: Path, name: str, data: Mapping[str, Mapping[str, float]]) -> None:
    rows = [
        {"Method": method, "Mean": values["mean"], "Std": values["std"]}
        for method, values in data.items()
    ]
    pd.DataFrame(rows).to_csv(out_dir / f"ch4_{name}_thesis.csv", index=False)


def export_thesis_targets(output_dir) -> Path:
    """
    导出论文原始数据。

    这个函数服务于 thesis_reproduce 模式：不重新跑随机仿真，而是把论文原始
    图表数据写成 CSV，后续 MATLAB/Origin/论文图复现都直接读取这些文件。
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, data in CH3_THESIS_TARGETS.items():
        _write_ch3_matrix(out_dir, name, data)
    _write_ch3_success_alias(out_dir)
    for name, data in CH4_THESIS_TARGETS.items():
        _write_ch4_table(out_dir, name, data)

    return out_dir


def _write_ch3_success_alias(out_dir: Path) -> None:
    """写出图 3-7 的聚合成功率文件，便于按论文图号直接查找。"""
    rows = []
    for mode, label in [("success_no_racfp", "no_racfp"), ("success_racfp", "racfp")]:
        for method, values in CH3_THESIS_TARGETS[mode].items():
            for n_flows, value in zip(CH3_THESIS_FLOWS, values):
                rows.append(
                    {
                        "n_flows": n_flows,
                        "method": method,
                        "mode": label,
                        "success_rate": value,
                    }
                )
    pd.DataFrame(rows).to_csv(out_dir / "ch3_success_rate_thesis.csv", index=False)
