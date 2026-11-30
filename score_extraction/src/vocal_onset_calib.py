"""人声前端 onset 校准（三引擎统一）。

问题：人声前面的 onset 头都落在「发声起点」（元音起始），而谱面/卡拉OK
口径的音符起点是字头（GTSinger 的 note_start 与韵核起点中位差 114ms）。
GTSinger 12 条（4 风格 × 3 段）实测三引擎 onset 相对 GT 中位偏晚：
some +82ms / m3 +42ms / vt +90ms，整体前移后 note-F1（±50ms）
some .083→.256、m3 .224→.296、vt .215→.277。

默认值：some −80 / m3 −40 = 中位偏差取整；vt 取 −60 而非中位 −90——3 条
标准子集上 −90 会回退（0.227→0.175）、−60 在 12 条与 3 条上都正向
（12 条 .215→.277、3 条 .227→.229）。MUSE_VOCAL_ONSET_SHIFT_MS 可覆盖
（0 = 关闭，负值 = 更早）。只平移 onset、不动 offset（offset 另有 +30ms 校准）。
逐曲扫描的最优点在 −40~−230ms 间跳动（12 条样本内侧方差大），故不取
扫描 argmax，只取中位偏差这个稳健量。
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_SHIFT_MS = {"some": -80.0, "m3": -40.0, "vt": -60.0}
_MIN_DUR = 0.010


def onset_shift_s(engine: str) -> float:
    """该引擎生效的 onset 平移（秒）；环境变量优先。"""
    override = os.environ.get("MUSE_VOCAL_ONSET_SHIFT_MS")
    if override not in (None, ""):
        try:
            return float(override) / 1000.0
        except ValueError:
            logger.warning("[vocal-calib] MUSE_VOCAL_ONSET_SHIFT_MS=%r 非法，"
                           "回退默认", override)
    return DEFAULT_SHIFT_MS.get(engine, 0.0) / 1000.0


def apply_onset_shift(notes: list[dict], engine: str) -> list[dict]:
    """整体平移 note onset（秒），保持 offset 不变；负值=提前。"""
    shift = onset_shift_s(engine)
    if not shift or not notes:
        return notes
    out = []
    for n in notes:
        onset = max(0.0, float(n["onset"]) + shift)
        offset = max(float(n["offset"]), onset + _MIN_DUR)
        out.append({**n, "onset": round(onset, 4), "offset": round(offset, 4)})
    logger.info("[%s] onset 校准 %.0fms（%d notes）", engine, shift * 1000,
                len(out))
    return out