"""VV-SVT 塔式人声前端：MUSE_VOCAL_ENGINE=vt 时替代 SOME 骨干。

论文部署配置（vt_demo_local.py 同配方，2026-09-14 接线）：
  音符塔 model/vt_demo/vt_e4ssl_ext.best.ckpt
  （ST500 test82 官方口径 COn .744 / COnP .699 / COnPOff .501，
   解码 0.6/0.7/act0.3/uv0.08 + offset shift +30ms）

与 some_frontend.transcribe_some 等位（同返回格式 {notes, note_count}，
note={onset, offset, pitch}），下游 LRC 增强层（trim_vocal_offsets /
filter_breath_notes / align_chars / split_melisma / fill）全部复用。
额外返回 `vowel_onsets`（元音音头秒数列表，论文同配方：局部峰 + 贪心
间隔抑制 + 三角亚帧插值）——其余引擎无此键。

推理：vocals stem → 16k（w2v2 前端输入，帧级标准化）→ VocalTowerSSL
三塔 onset/offset/pitch → decode_notes_tower → 音域门 40-84 → +30ms。
超 90s 长曲自动滑窗（90s 窗 + 2s 重叠均值；w2v2 显存 ~6.5G 档，空闲不足
自动落 CPU）。
MUSE_VT_CKPT 可换任意塔式 ckpt（结构从 ck["args"] 自描述恢复；
runtime/vt/ 是推理代码部署副本，训练侧在姊妹仓 VV-SVT）。
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent           # src/
_SE = _HERE.parent                                # score_extraction/
_RUNTIME = _SE / "runtime" / "vt"
_CKPT_DEFAULT = _SE / "model" / "vt_demo" / "vt_e4ssl_ext.best.ckpt"
# 元音头再校准 ckpt（headft2，塔无 RoPE）：与音符 ckpt 共享 encoder 层权与
# 三塔权重，只有 head_vowel 不同——所以只加载塔+头，复用同一份前端特征。
_CKPT_VOWEL = _SE / "model" / "vt_demo" / "vt_vheadft_m4.last.ckpt"

# 解码参数 = 论文部署配方（vt_demo_local.py，勿改：改了与主表数字脱钩）
_PO_TH, _OFF_TH, _UV, _ACT_TH = 0.6, 0.7, 0.08, 0.3
_SHIFT_S = 0.030          # 塔式 offset 系统性偏早 −19.6ms 的校准
_VOWEL_TH, _VOWEL_GAP_S = 0.5, 0.080   # 元音头峰阈值/最小间隔（论文部署配方）

# 滑窗推理（2026-09-14 Everlasting 段错误教训：w2v2 全曲前向在 ~5min+ 曲
# 上爆显存=原生段错误不抛异常；90s 窗 + 2s 重叠均值，与 m3 前端同款）
_WIN_S = 90.0             # 单窗上限（显存充足档）
_OVL_S = 2.0

_INS: dict = {}          # {"model", "device", "ds", "dec", "vmodel"?}


def _load_mod(fname: str):
    import importlib.util as ilu
    spec = ilu.spec_from_file_location(f"_vtfe_{fname}", _RUNTIME / f"{fname}.py")
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_model(ckpt_path: Path, dev: str, with_encoder: bool = True):
    """从 ck["args"] 自描述重建塔式模型（w2v2/mel 塔/CRNN 三型）。

    with_encoder=False：只建塔+头（元音头 ckpt 用——前端特征复用音符模型，
    省一份 315M 的 w2v2 权重与其前向）。
    """
    k = torch.load(ckpt_path, map_location=dev, weights_only=False)
    ta = k.get("args", {})
    ds = _INS["ds"]
    if ta.get("frontend") == "w2v2":
        mt = _load_mod("model_tower")
        wf = _load_mod("w2v2_frontend")
        if ta.get("ssl_head") == "lin":
            model = mt.VocalTowerLin(n_vowel_cls=ds.n_vowel_cls()).to(dev)
        else:
            model = mt.VocalTowerSSL(
                gru_hidden=int(ta.get("tower_gru", 256)),
                rope_layers=int(ta.get("rope_layers", 0)),
                n_vowel_cls=ds.n_vowel_cls()).to(dev)
        if with_encoder:
            model.set_encoder(wf.build_w2v2(
                str(_SE / ta.get("ssl_ckpt", "external/w2v2_large"))).to(dev))
    elif ta.get("arch") == "tower":
        mt = _load_mod("model_tower")
        model = mt.VocalTowerCRNN(
            channels=tuple(int(c) for c in
                           str(ta.get("tower_ch", "48,64,96,128")).split(",")),
            gru_hidden=int(ta.get("tower_gru", 256)),
            rope_layers=int(ta.get("rope_layers", 0)),
            n_vowel_cls=ds.n_vowel_cls()).to(dev)
    else:
        md = _load_mod("model")
        model = md.VocalCRNN(
            with_vowel=bool(ta.get("with_vowel", False)),
            conv_ch=tuple(int(c) for c in
                          str(ta.get("conv_ch", "48,96,192,384")).split(",")),
            gru_hidden=int(ta.get("gru_hidden", 256)),
            gru_layers=int(ta.get("gru_layers", 2))).to(dev)
    sd = k["model"]
    if not with_encoder:
        # ckpt 里存了整份 w2v2（315M）——只建塔时不需要，丢弃以免误判 unexpected
        sd = {kk: v for kk, v in sd.items() if not kk.startswith("encoder.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or [m for m in missing if m != "head_vib_lw"]:
        raise RuntimeError(
            f"[vt] ckpt mismatch {ckpt_path.name}: missing={list(missing)} "
            f"unexpected={list(unexpected)}")
    model.eval()
    return model


def _load():
    if _INS:
        return
    import os

    ckpt_path = Path(os.environ.get("MUSE_VT_CKPT", str(_CKPT_DEFAULT)))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"[vt] ckpt missing: {ckpt_path}")

    # 显存自适应窗口：w2v2 自注意力显存 O(T²)，8G 卡常被桌面程序占掉一半，
    # 只按 6.5G 硬门槛判会整段落 CPU（一首歌要等几分钟）。按剩余显存分档：
    # ≥6.5G→90s（论文同档）、≥5G→45s、≥2.8G→20s，否则 CPU（CPU 窗口无显存约束）
    device, win_s = "cpu", _WIN_S
    if torch.cuda.is_available():
        free_gb = torch.cuda.mem_get_info()[0] / 1e9
        for need, tier in ((6.5, 90.0), (5.0, 45.0), (2.8, 20.0)):
            if free_gb >= need:
                device, win_s = "cuda", tier
                break

    _INS["ds"] = _load_mod("dataset")
    model = _build_model(ckpt_path, device)
    _INS["dec"] = _load_mod("decode_tower")
    _INS.update(model=model, device=device, ckpt=str(ckpt_path),
                win_s=win_s)
    # 元音头：只建塔+头（权重与音符模型共享，前端特征也复用），~85MB
    vpath = Path(os.environ.get("MUSE_VT_VOWEL_CKPT", str(_CKPT_VOWEL)))
    if os.environ.get("MUSE_VT_VOWEL", "1") != "0" and vpath.exists():
        try:
            _INS["vmodel"] = _build_model(vpath, device, with_encoder=False)
            logger.info("[vt] vowel head %s (%.1fM params)",
                        vpath.name,
                        sum(p.numel() for p in
                            _INS["vmodel"].parameters()) / 1e6)
        except Exception:
            logger.warning("[vt] 元音头 ckpt 加载失败，跳过元音音头",
                           exc_info=True)
    logger.info("[vt] loaded %s (%.1fM params) on %s (win %.0fs)",
                ckpt_path.name,
                sum(p.numel() for p in model.parameters()) / 1e6,
                device, win_s)


@torch.no_grad()
def _forward(wav22: np.ndarray) -> dict:
    """wav22 = 22.05k mono float32 → 前向（超窗自动滑窗拼接），返回 numpy dict。"""
    from scipy.signal import resample_poly
    model, device = _INS["model"], _INS["device"]
    vmodel = _INS.get("vmodel")
    if vmodel is not None and not hasattr(model, "_frontend_feats"):
        vmodel = None                 # mel 前端无共享特征路径，跳过元音头
    hop = 220                      # ds.SR 22050 的帧 hop
    win = int(_INS.get("win_s", _WIN_S) * _INS["ds"].SR)
    ovl = int(_OVL_S * _INS["ds"].SR)

    def _one(seg22: np.ndarray) -> dict:
        w16 = resample_poly(seg22, 320, 441).astype(np.float32)   # → 16k
        w16 = (w16 - w16.mean()) / (w16.std() + 1e-7)
        t = torch.as_tensor(w16, device=device).unsqueeze(0)
        ln = torch.tensor([len(w16)], device=device)
        frames = [1 + len(seg22) // 220]
        if vmodel is None:
            o = model(t, ln, out_frames=frames)
        else:
            # 前端特征只算一次：音符塔照常走，元音头换用再校准 ckpt 的
            # frame 塔输出（两 ckpt 的前端层权/三塔权重逐位相同，塔仅差
            # RoPE，故共享同一份 x 是精确等价的）
            x, lengths = model._frontend_feats(t, ln, frames)
            o = {"onset": model.tower_onset(x, lengths),
                 "offset": model.tower_offset(x, lengths)}
            o["pitch"], _ = model.tower_frame.forward_feats(x, lengths)
            o["onset_r"], o["offset_r"] = model._refine(
                o["pitch"], o["onset"], o["offset"], x.shape[1])
            _, vf = vmodel.tower_frame.forward_feats(x, lengths)
            o["vowel"] = vmodel.head_vowel(vf).squeeze(-1)
        sig = lambda x: torch.sigmoid(x).float().cpu().numpy()
        return {k: (sig(v[0]) if k in ("onset", "offset", "onset_r", "offset_r",
                                       "pitch", "vowel")
                    else v[0].float().cpu().numpy())
                for k, v in o.items()}

    if len(wav22) <= win:
        return _one(wav22)

    # 滑窗：帧级累加取均值，重叠区掩盖 GRU 窗界上下文重置
    T = 1 + len(wav22) // hop
    acc: dict = {}
    cnt = np.zeros(T, dtype=np.float32)
    start = 0
    while start < len(wav22):
        end = min(start + win, len(wav22))
        out = _one(wav22[start:end])
        f0 = int(round(start / hop))
        n = min(len(out["onset"]), T - f0)
        for k, v in out.items():
            if len(v) > n:                 # 窗尾帧数对齐截断
                v = v[:n]
            if k not in acc:
                acc[k] = np.zeros((T,) + np.asarray(v).shape[1:],
                                  dtype=np.float64)
            acc[k][f0:f0 + n] += v
        cnt[f0:f0 + n] += 1.0
        start = end if end == len(wav22) else end - ovl

    w = np.maximum(cnt, 1.0)
    return {k: (v / w[:, None] if v.ndim > 1 else v / w).astype(np.float32)
            for k, v in acc.items()}


def _vowel_peaks(p: np.ndarray, th: float, gap_s: float,
                 hop_sec: float) -> list[float]:
    """元音头后验 → 音头时刻（秒）。VV-SVT infer.py 同款：局部峰 + 贪心
    间隔抑制（强者优先）+ 三角亚帧插值。"""
    cands = [i for i in range(1, len(p) - 1)
             if p[i] >= th and p[i] >= p[i - 1] and p[i] > p[i + 1]]
    gap = int(round(gap_s / hop_sec))
    kept: list[int] = []
    for i in sorted(cands, key=lambda i: -p[i]):
        if all(abs(i - j) >= gap for j in kept):
            kept.append(i)
    kept.sort()
    out: list[float] = []
    for i in kept:
        a, b, c = float(p[i - 1]), float(p[i]), float(p[i + 1])
        if c >= a:
            lo, v_lo, v_hi = i, b, c
        else:
            lo, v_lo, v_hi = i - 1, a, b
        s = v_lo + v_hi
        pos = lo + v_hi / s if s > 1e-6 else float(i)
        out.append(round(pos * hop_sec, 4))
    return out


def transcribe_vt(audio_path: str,
                  line_boundaries: list[float] | None = None) -> dict:
    """wav → {"notes": [...], "note_count": int, "vowel_onsets": [...]}。

    line_boundaries 当前未用（塔式 offset 头承担精确切分），签名与 SOME
    前端对齐。vowel_onsets = 元音（韵核）音头秒数，论文同配方解码。
    """
    import librosa

    _load()
    ds, dec = _INS["ds"], _INS["dec"]
    wav, _ = librosa.load(audio_path, sr=ds.SR, mono=True)
    o = _forward(wav)
    notes = dec.gate(dec.decode_notes_tower(
        o["onset_r"], o["offset_r"], o["pitch"],
        po_th=_PO_TH, off_th=_OFF_TH, act_th=_ACT_TH,
        unvoiced_run_sec=_UV))
    for n in notes:
        n["offset"] = n["offset"] + _SHIFT_S
    notes = [n for n in notes if n["offset"] > n["onset"]]
    notes = [{"onset": n["onset"], "offset": n["offset"],
              "pitch": int(n["pitch"]), "velocity": 100,
              "confidence": 0.9,      # 与 some_frontend 字段集对齐
              "instrument_class": "melody"} for n in notes]
    from src.vocal_onset_calib import apply_onset_shift
    notes = apply_onset_shift(notes, "vt")
    notes.sort(key=lambda n: (n["onset"], n["pitch"]))
    vowel_onsets: list[float] = []
    if "vowel" in o:                       # 头恒在 ckpt 里（VocalTowerSSL）
        vowel_onsets = _vowel_peaks(o["vowel"], _VOWEL_TH, _VOWEL_GAP_S,
                                    float(ds.HOP_SEC))
    logger.info("[vt] %d notes / %d vowel onsets from %s (tower decode "
                ".6/.7/uv.08 + shift %.0fms, gate [%d,%d])",
                len(notes), len(vowel_onsets), Path(audio_path).name,
                _SHIFT_S * 1000, 40, 84)
    return {"notes": notes, "note_count": len(notes),
            "vowel_onsets": vowel_onsets}


if __name__ == "__main__":
    import json
    import sys
    import time

    logging.basicConfig(level=logging.INFO)
    ap_path = sys.argv[1] if len(sys.argv) > 1 else str(
        _SE / "output" / "vocal_swallow_diag" / "2 夏日已所剩无几" / "vocals.wav")
    t0 = time.time()
    r = transcribe_vt(ap_path)
    print(f"{r['note_count']} notes in {time.time() - t0:.1f}s; "
          f"first 6: {json.dumps(r['notes'][:6], ensure_ascii=False)}")
