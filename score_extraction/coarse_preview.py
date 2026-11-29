"""粗谱预览（体验层）：轻量帧级模型 → coarse.mid，供前端在精修期间先看先听。

独立子进程运行（pipeline_server 调用）：
- 模型为 ONNX CPU 推理，不占 GPU，不与精修管线抢 8G 显存预算；
- 任何失败退出码非 0，由调用方静默忽略——粗谱绝不阻断精修结果。

用法：python coarse_preview.py <audio> <out.mid>
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: coarse_preview.py <audio> <out.mid>", file=sys.stderr)
        return 2
    audio, out = sys.argv[1], sys.argv[2]
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        from basic_pitch.inference import predict
        from basic_pitch import ICASSP_2022_MODEL_PATH

        _, midi_data, _ = predict(audio, ICASSP_2022_MODEL_PATH)
        midi_data.write(out)
    except Exception as e:  # noqa: BLE001（粗谱失败只记录，不抛给管线）
        print(f"coarse preview failed: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())