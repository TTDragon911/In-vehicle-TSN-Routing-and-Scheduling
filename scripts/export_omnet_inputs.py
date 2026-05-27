"""
导出OMNeT++轻量回放仿真所需输入文件。

脚本读取第三章实验导出的初始状态JSON，并生成OMNeT++项目可直接读取的
CSV文件：
  - topology_nodes.csv: 车载网络节点信息
  - topology_edges.csv: 车载网络链路信息
  - flows.csv: TT业务流参数
  - routes.csv: 各业务流逐跳路由
  - gcl.csv: 第三章调度算法生成的链路发送窗口
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from network.topology import build_invehicle_topology  # noqa: E402


DEFAULT_WORKSPACE = Path(
    r"F:\00_ROOT\02_Work_Project\02_Project_TSN\omnet_vehicle_tsn"
)


def _latest_initial_state() -> Path:
    """查找最近一次第三章导出的第四章初始状态文件。"""

    candidates = sorted(
        (ROOT / "experiments" / "results" / "ch3").glob(
            "*/ch4_initial_states/ch4_initial_state_50flows_seed42.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "未在experiments/results/ch3下找到"
            "ch4_initial_state_50flows_seed42.json。请先运行第三章50流"
            "RACFP+IPSO实验。"
        )
    return candidates[0]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """按固定字段顺序写出 UTF-8 CSV 文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _export_topology(out_dir: Path) -> None:
    """导出 OMNeT++ 回放工程需要的节点表和物理链路表。"""

    graph = build_invehicle_topology()

    node_rows = [
        {
            "node_id": node,
            "type": data.get("type", ""),
            "label": data.get("label", str(node)),
            "device_type": data.get("device_type", ""),
        }
        for node, data in graph.nodes(data=True)
    ]
    _write_csv(
        out_dir / "topology_nodes.csv",
        ["node_id", "type", "label", "device_type"],
        node_rows,
    )

    seen = set()
    edge_rows = []
    for u, v, data in graph.edges(data=True):
        edge_key = tuple(sorted((u, v)))
        if edge_key in seen:
            continue
        seen.add(edge_key)
        edge_rows.append(
            {
                "src": u,
                "dst": v,
                "bandwidth_bps": data.get("bandwidth", ""),
                "link_type": data.get("link_type", ""),
                "prop_delay_us": data.get("prop_delay_us", 0.0),
                "proc_delay_us": data.get("proc_delay_us", 0.0),
                "n_queues": data.get("n_queues", 8),
            }
        )
    _write_csv(
        out_dir / "topology_edges.csv",
        [
            "src",
            "dst",
            "bandwidth_bps",
            "link_type",
            "prop_delay_us",
            "proc_delay_us",
            "n_queues",
        ],
        edge_rows,
    )


def _export_initial_state(initial_state: Path, out_dir: Path) -> dict:
    """
    将第三章初始状态 JSON 转换为 flows/routes/gcl 三类 CSV。

    仅导出第三章中成功调度的 TT 流；
    """

    payload = json.loads(initial_state.read_text(encoding="utf-8"))
    scheduled_ids = set(int(fid) for fid in payload.get("scheduled_flow_ids", []))

    flows = [
        flow
        for flow in payload.get("flows", [])
        if int(flow["flow_id"]) in scheduled_ids
    ]
    flow_rows = [
        {
            "flow_id": int(flow["flow_id"]),
            "type": flow.get("type", "TT"),
            "src": int(flow["src"]),
            "dst": int(flow["dst"]),
            "size_bytes": int(flow["size_bytes"]),
            "period_us": flow.get("period_us", ""),
            "deadline_us": flow.get("deadline_us", ""),
            "priority": int(flow.get("priority", 0)),
            "service_type": flow.get("service_type", ""),
        }
        for flow in flows
    ]
    _write_csv(
        out_dir / "flows.csv",
        [
            "flow_id",
            "type",
            "src",
            "dst",
            "size_bytes",
            "period_us",
            "deadline_us",
            "priority",
            "service_type",
        ],
        flow_rows,
    )

    route_rows = []
    for flow in flows:
        path = flow.get("path", [])
        for hop_index, (u, v) in enumerate(zip(path[:-1], path[1:])):
            route_rows.append(
                {
                    "flow_id": int(flow["flow_id"]),
                    "hop_index": hop_index,
                    "src": int(u),
                    "dst": int(v),
                }
            )
    _write_csv(out_dir / "routes.csv", ["flow_id", "hop_index", "src", "dst"], route_rows)

    gcl_rows = [
        {
            "flow_id": int(entry["flow_id"]),
            "src": int(entry["start_segment"]),
            "dst": int(entry["end_segment"]),
            "start_us": round(float(entry["start_time_ms"]) * 1000.0, 6),
            "end_us": round(float(entry["end_time_ms"]) * 1000.0, 6),
        }
        for entry in payload.get("gcl", [])
        if int(entry["flow_id"]) in scheduled_ids
    ]
    _write_csv(out_dir / "gcl.csv", ["flow_id", "src", "dst", "start_us", "end_us"], gcl_rows)

    return {
        "initial_state": str(initial_state),
        "n_flows": len(flow_rows),
        "n_route_hops": len(route_rows),
        "n_gcl_entries": len(gcl_rows),
        "n_degraded_be": len(payload.get("degraded_be_flow_ids", [])),
    }


def _write_readme(out_dir: Path, summary: dict) -> None:
    """为导出的 OMNeT++ 输入文件生成字段说明文档。"""

    text = f"""# Vehicle TSN OMNeT++ Replay Inputs

源初始状态文件：
{summary["initial_state"]}

文件说明：
- topology_nodes.csv: 25个车载网络节点
- topology_edges.csv: 物理链路信息，包含带宽和时延字段
- flows.csv: {summary["n_flows"]}条已调度TT业务流
- routes.csv: {summary["n_route_hops"]}条逐跳路由记录
- gcl.csv: {summary["n_gcl_entries"]}条门控/发送窗口，单位为微秒

说明：
- 源数据来自第三章RACFP+IPSO的50流调度结果。
- 业务流长度按发送帧长度处理，与Python调度模型保持一致。
- 传播时延和交换处理时延字段会导出；当前实验配置中对应值为0。
- 第三章故障场景中降级的BE流数量：{summary["n_degraded_be"]}。
"""
    (out_dir / "README_omnet_replay.md").write_text(text, encoding="utf-8")


def export_omnet_inputs(initial_state: Path, workspace: Path) -> Path:
    """执行完整导出流程并返回 OMNeT++ input 目录。"""

    out_dir = workspace / "VehicleTSNReplay" / "input"
    out_dir.mkdir(parents=True, exist_ok=True)
    _export_topology(out_dir)
    summary = _export_initial_state(initial_state, out_dir)
    _write_readme(out_dir, summary)
    return out_dir


def main() -> None:
    """解析命令行参数并导出 OMNeT++ 回放输入。"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-state", type=Path, default=None)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    args = parser.parse_args()

    initial_state = args.initial_state or _latest_initial_state()
    out_dir = export_omnet_inputs(initial_state, args.workspace)
    print(f"已导出OMNeT++输入文件到: {out_dir}")


if __name__ == "__main__":
    main()
