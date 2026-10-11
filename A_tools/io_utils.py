"""manifest / 预测文件 / ONNX 元信息的读写工具（成员 A 本地分析用）。

设计约束：
    - 只读官方文件，不修改 core/ 与 run.py；
    - 通过 sys.path 注入 pingpang/ 后复用官方 core.dataset，避免自己重写 manifest 解析
      （保证与评测框架的解析口径完全一致）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
PINGPANG = REPO / "pingpang"


def _ensure_core_on_path() -> None:
    """把 pingpang/ 放到 sys.path 首位，使 `import core.xxx` 可用（与 run.py 同款做法）。"""
    if str(PINGPANG) not in sys.path:
        sys.path.insert(0, str(PINGPANG))


def load_videos(manifest: str | Path) -> list[Any]:
    """读比赛 schema 的 manifest，返回官方 VideoMeta 列表。"""
    _ensure_core_on_path()
    from core.dataset import load_manifest

    return load_manifest(manifest)


def resolve_manifest(input_dir: str | Path) -> Path:
    """按官方优先级找 manifest（显式路径 > input/manifest.json > public_data/manifest.json）。"""
    _ensure_core_on_path()
    from core.dataset import resolve_manifest as _rm

    return _rm(input_dir)


def read_predictions(pred_path: str | Path) -> dict[str, list[dict]]:
    """读 predictions.jsonl → {video_id: [ {frame_id,x,y}, ... ]}（保持文件顺序）。"""
    out: dict[str, list[dict]] = {}
    with open(pred_path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{pred_path}:{lineno} 非法 JSON: {e}") from e
            out.setdefault(d["video_id"], []).append(
                {"frame_id": int(d["frame_id"]), "x": float(d["x"]), "y": float(d["y"])}
            )
    return out


def write_predictions(pred_path: str | Path, rows: list[dict]) -> None:
    """写 predictions.jsonl（每行一个 JSON 对象，字段顺序 video_id/frame_id/x/y）。"""
    p = Path(pred_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(
                {"video_id": r["video_id"], "frame_id": int(r["frame_id"]),
                 "x": float(r["x"]), "y": float(r["y"])},
                ensure_ascii=False, separators=(",", ":")) + "\n")


def angle_histogram(videos: list[Any]) -> dict[str, int]:
    """统计每个视角的视频数量（用于挑"每视角各一条"的本地小样本集）。"""
    hist: dict[str, int] = {}
    for v in videos:
        hist[v.angle] = hist.get(v.angle, 0) + 1
    return hist


def describe_onnx(onnx_path: str | Path) -> dict:
    """读 ball.onnx 的真实 input/output name + shape + 每个输出的通道语义线索。

    需要 onnx 包；没有就抛 ImportError（调用方自行降级）。
    """
    import onnx

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    g = m.graph

    def _shape(vi) -> list:
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(d.dim_value)
            elif d.HasField("dim_param"):
                dims.append(d.dim_param)
            else:
                dims.append(None)
        return dims

    dt = {v: k for k, v in onnx.TensorProto.DataType.items()}
    info = {
        "ir_version": m.ir_version,
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
        "producer": f"{m.producer_name} {m.producer_version}".strip(),
        "file_size": Path(onnx_path).stat().st_size,
        "inputs": [
            {"name": i.name, "shape": _shape(i), "dtype": dt.get(i.type.tensor_type.elem_type)}
            for i in g.input
        ],
        "outputs": [
            {"name": o.name, "shape": _shape(o), "dtype": dt.get(o.type.tensor_type.elem_type)}
            for o in g.output
        ],
        "n_nodes": len(g.node),
        "op_types": {},
    }
    for n in g.node:
        info["op_types"][n.op_type] = info["op_types"].get(n.op_type, 0) + 1
    # 最后一个 Sigmoid 之后的节点名，用于判断"是否已含 sigmoid"
    tail = [n for n in g.node if n.op_type == "Sigmoid"]
    info["n_sigmoid"] = len(tail)
    info["last_nodes"] = [f"{n.op_type}({n.name or '-'})" for n in g.node[-6:]]
    return info
