#!/usr/bin/env python
"""MUSE 后端性能基准（速度 + 准度），结果按后端版本号留档。

为什么存在：2026-11-29 做过一次实测却说不清「哪个版本的数据」——版本标签
之后，每次后端发版（改 score_extraction/VERSION）由 .githooks/post-commit
自动在后台跑一遍本脚本，结果落 benchmarks/results/，headline 写进
benchmarks/RESULTS.md，随时可按版本回溯对比。

口径：
  速度 = 冷启动全链（BPM → 三路分离 → 多乐器转写 + 人声 → 记谱 → demo 打包）
         逐阶段墙钟（s）；另测粗谱预览（basic-pitch CPU 子进程）单独耗时。
  准度 = BabySlakh Track00001 全混的 note-F1（mir_eval，GT=all_src.mid 剔鼓，
         onset ±50ms/音高 ±50cent 严格档 + ±100ms/100cent 宽松档，不含 offset），
         外加 MusicXML 校验失败文件数。

用法：
  .venv/python.exe tools/bench/bench.py                # 全跑
  .venv/python.exe tools/bench/bench.py --vocal        # 额外测人声引擎（GTSinger）
  .venv/python.exe tools/bench/bench.py --detach       # 后台自起（hook 用）
  .venv/python.exe tools/bench/bench.py --skip-accuracy
  .venv/python.exe tools/bench/bench.py --audio X.wav --gt X.mid
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SE = ROOT / "score_extraction"
BENCH_DIR = ROOT / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
LOCK = BENCH_DIR / ".bench.lock"
LOG = BENCH_DIR / "bench.log"

DEFAULT_AUDIO = ROOT / "data" / "babyslakh" / "babyslakh_16k" / "Track00001" / "mix.wav"
DEFAULT_GT = DEFAULT_AUDIO.with_name("all_src.mid")

# 人声引擎准度（可选，--vocal）：GTSinger 三条干净人声（逐音节真值）
GTSINGER_CASES = [
    ("breathy", "Chinese/ZH-Alto-1/Breathy/不再见/Breathy_Group/0000"),
    ("vibrato", "Chinese/ZH-Alto-1/Vibrato/不再见/Vibrato_Group/0000"),
    ("pharyngeal",
     "Chinese/ZH-Alto-1/Pharyngeal/不为谁而作的歌/Pharyngeal_Group/0000"),
]
GTSINGER_ROOT = ROOT / "data" / "GTSinger"

# 扩展集（--vocal-extended）：四种唱法 × 3 条 = 12 条，降方差用
GTSINGER_EXTENDED = [
    (f"{style}-{i:04d}", f"{rel}/{i:04d}")
    for style, rel in (
        ("control", "Chinese/ZH-Alto-1/Breathy/不再见/Control_Group"),
        ("breathy", "Chinese/ZH-Alto-1/Breathy/不再见/Breathy_Group"),
        ("vibrato", "Chinese/ZH-Alto-1/Vibrato/不再见/Vibrato_Group"),
        ("pharyngeal",
         "Chinese/ZH-Alto-1/Pharyngeal/不为谁而作的歌/Pharyngeal_Group"),
    )
    for i in range(3)
]


# ---------------------------------------------------------------- 元信息

def backend_version() -> str:
    try:
        return (SE / "VERSION").read_text(encoding="utf-8").strip() or "0.0.0"
    except OSError:
        return "0.0.0"


def frontend_version() -> str:
    try:
        pkg = json.loads((ROOT / "frontend" / "package.json")
                         .read_text(encoding="utf-8"))
        return str(pkg.get("version", "0.0.0"))
    except Exception:  # noqa: BLE001
        return "0.0.0"


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=15).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def git_info() -> dict:
    # -uno 且排除 benchmarks/：未跟踪临时文件与基准自身产物不算
    # 「被测代码与 tag 不符」
    return {
        "sha": _git("rev-parse", "HEAD")[:12],
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "-uno", "--", ".",
                           ":(exclude)benchmarks")),
    }


# ---------------------------------------------------------------- 锁 / 后台

def acquire_lock() -> bool:
    """同机只允许一份 bench。陈旧锁（>2h）自动接管。"""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        age = time.time() - LOCK.stat().st_mtime
        if age < 2 * 3600:
            print(f"[bench] 已有基准在跑（锁 {LOCK.name}，{age / 60:.0f} 分钟前）"
                  f"，跳过。", flush=True)
            return False
        LOCK.unlink(missing_ok=True)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    return True


def detach(argv: list[str]) -> int:
    """后台自起（post-commit hook 用）：日志进 benchmarks/bench.log。"""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    args = [a for a in argv if a != "--detach"]
    log = open(LOG, "ab")
    kw: dict = {"cwd": ROOT, "stdout": log, "stderr": subprocess.STDOUT,
                "close_fds": True}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED | NEW_GROUP
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen([sys.executable, str(Path(__file__)), *args], **kw)
    print(f"[bench] 已后台启动 pid={p.pid}，日志 {LOG}")
    return 0


# ---------------------------------------------------------------- 速度

def run_chain(audio: Path, out_dir: Path) -> tuple[dict, str]:
    """冷启动全链，返回逐阶段墙钟（秒）与失败原因。"""
    os.chdir(ROOT)  # 管线相对路径锚点 = 项目根
    os.environ["MUSE_MULTI_INSTRUMENT"] = "1"
    os.environ["MUSE_MULTI_SEPARATION"] = "versep_guitar"

    sys.path.insert(0, str(SE))
    from run_one import assemble_demo, detect_bpm  # noqa: PLC0415

    t0 = time.time()
    print("[bench] 1/3 BPM…", flush=True)
    bpm = detect_bpm(str(audio))
    t_bpm = time.time()

    marks: dict[str, float] = {}

    def cb(stage: str, label: str = "") -> None:
        marks.setdefault(stage, time.time())
        print(f"[bench]   stage={stage} {label}", flush=True)

    print("[bench] 2/3 多乐器管线…", flush=True)
    from src.multi_instrument import run_multi_instrument  # noqa: PLC0415
    ok = run_multi_instrument(str(audio), str(out_dir), bpm, on_stage=cb)
    t_multi = time.time()
    if not ok or not (out_dir / "notation" / "notation.json").exists():
        return {}, "管线未产出记谱结果"

    print("[bench] 3/3 demo 打包…", flush=True)
    nt = json.loads((out_dir / "notation" / "notation.json")
                    .read_text(encoding="utf-8"))
    assemble_demo(out_dir, str(audio), float(nt.get("bpm", bpm)))
    t_end = time.time()

    def span(a: str, b: str | float) -> float | None:
        if a not in marks:
            return None
        end = t_end if b == "end" else marks.get(b)  # type: ignore[arg-type]
        if end is None or end < marks[a]:
            return None
        return round(end - marks[a], 1)

    timings = {
        "bpm_sec": round(t_bpm - t0, 1),
        "separate_sec": span("separate", "transcribe"),
        "transcribe_sec": span("transcribe", "notation"),
        "notation_sec": span("notation", "end"),
        "total_sec": round(t_end - t0, 1),
    }
    return timings, ""


def coarse_sec(audio: Path, work: Path) -> float | None:
    """粗谱预览耗时（独立子进程，CPU；生产里与精修并行）。"""
    script = SE / "coarse_preview.py"
    if not script.exists():
        return None
    out = work / "coarse.mid"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, str(script), str(audio), str(out)],
                           cwd=ROOT, env=env, capture_output=True, timeout=600)
        if r.returncode != 0 or not out.exists():
            return None
    except Exception:  # noqa: BLE001
        return None
    return round(time.time() - t0, 1)


# ---------------------------------------------------------------- 准度

def _midi_notes(path: Path):
    import numpy as np  # noqa: PLC0415
    import pretty_midi  # noqa: PLC0415
    pm = pretty_midi.PrettyMIDI(str(path))
    ivs, ps = [], []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            ivs.append([float(n.start), float(n.end)])
            ps.append(float(n.pitch))
    return np.array(ivs), np.array(ps)


def _hz(pmidi):
    import numpy as np  # noqa: PLC0415
    return 440.0 * 2 ** ((np.asarray(pmidi, dtype=float) - 69.0) / 12.0)


def note_scores(ref_iv, ref_p, est_iv, est_p) -> dict:
    import mir_eval  # noqa: PLC0415
    out = {"ref_notes": int(len(ref_iv)), "est_notes": int(len(est_iv))}
    for tag, (ot, pt) in {"strict": (0.05, 50.0),
                          "loose": (0.10, 100.0)}.items():
        m = mir_eval.transcription.evaluate(
            ref_iv, _hz(ref_p), est_iv, _hz(est_p),
            onset_tolerance=ot, pitch_tolerance=pt, offset_ratio=None)
        out[tag] = {"P": round(float(m["Precision_no_offset"]), 3),
                    "R": round(float(m["Recall_no_offset"]), 3),
                    "F": round(float(m["F-measure_no_offset"]), 3)}
    return out


def chain_accuracy(out_dir: Path, gt: Path) -> dict:
    import numpy as np  # noqa: PLC0415
    ref_iv, ref_p = _midi_notes(gt)
    mids = sorted((out_dir / "notation" / "score_mid").glob("*.mid"))
    ivs, ps = [], []
    for f in mids:
        iv, p = _midi_notes(f)
        if len(iv):
            ivs.append(iv)
            ps.append(p)
    est_iv = np.concatenate(ivs) if ivs else np.zeros((0, 2))
    est_p = np.concatenate(ps) if ps else np.zeros(0)
    res = note_scores(ref_iv, ref_p, est_iv, est_p)
    res["tracks"] = [f.stem for f in mids]
    return res


def musicxml_checks(out_dir: Path) -> dict:
    validator = SE / "runtime" / "notation" / "validate_musicxml.py"
    files = sorted((out_dir / "notation" / "solo").glob("*.musicxml"))
    if not validator.exists() or not files:
        return {"files": len(files), "failed": None}
    failed, notes = 0, []
    for f in files:
        try:
            r = subprocess.run([sys.executable, str(validator), str(f)],
                               cwd=ROOT, capture_output=True, text=True,
                               timeout=120)
            if r.returncode != 0:
                failed += 1
                notes.append(f"{f.name}: rc={r.returncode}")
        except Exception:  # noqa: BLE001
            failed += 1
            notes.append(f"{f.name}: 校验器异常")
    return {"files": len(files), "failed": failed, "detail": notes[:5]}


def vocal_accuracy(engine: str, cases: list | None = None) -> dict:
    """人声引擎单独测（干净人声直入，不做分离）：GTSinger 加权 F1。"""
    cases = cases or GTSINGER_CASES
    sys.path.insert(0, str(SE))
    if engine == "vt":
        from src.vt_frontend import transcribe_vt as fn  # noqa: PLC0415
    elif engine == "m3":
        from src.vocal_crnn_frontend import transcribe_m3 as fn  # noqa: PLC0415
    else:
        from src.some_frontend import transcribe_some as fn  # noqa: PLC0415

    rows = []
    t_all = time.time()
    for name, rel in cases:
        base = GTSINGER_ROOT / rel
        gt_json, wav = base.with_suffix(".json"), base.with_suffix(".wav")
        if not gt_json.exists() or not wav.exists():
            continue
        data = json.loads(gt_json.read_text(encoding="utf-8"))
        ivs, ps = [], []
        for item in data:
            for p, s, e in zip(item.get("note") or [],
                               item.get("note_start") or [],
                               item.get("note_end") or []):
                if p is None or p <= 0 or s is None or e is None or e <= s:
                    continue
                ivs.append([float(s), float(e)])
                ps.append(float(p))
        import numpy as np  # noqa: PLC0415
        t0 = time.time()
        r = fn(str(wav))
        sec = round(time.time() - t0, 2)
        est = r.get("notes", [])
        e_iv = np.array([[n["onset"], n["offset"]] for n in est]) if est \
            else np.zeros((0, 2))
        e_p = np.array([float(n["pitch"]) for n in est]) if est else np.zeros(0)
        sc = note_scores(np.array(ivs), np.array(ps), e_iv, e_p)
        sc.update(case=name, sec=sec,
                  audio_sec=round(_duration(wav), 2))
        rows.append(sc)
        print(f"[bench]   vocal {name}: F strict={sc['strict']['F']} "
              f"loose={sc['loose']['F']} P={sc['strict']['P']} "
              f"R={sc['strict']['R']} notes={sc['est_notes']}/"
              f"{sc['ref_notes']} {sec}s", flush=True)

    def weighted(tag: str, key: str = "F") -> float | None:
        num = sum(r[tag][key] * r["ref_notes"] for r in rows)
        den = sum(r["ref_notes"] for r in rows)
        return round(num / den, 3) if den else None

    return {"engine": engine, "cases": rows,
            "weighted_F_strict": weighted("strict"),
            "weighted_F_loose": weighted("loose"),
            "weighted_P_strict": weighted("strict", "P"),
            "weighted_R_strict": weighted("strict", "R"),
            "total_sec": round(time.time() - t_all, 2),
            "audio_sec": round(sum(r["audio_sec"] for r in rows), 2)}


# ---------------------------------------------------------------- 留档

def result_path(version: str, sha: str) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return RESULTS_DIR / f"backend-v{version}_{stamp}_{sha[:7] or 'nogit'}.json"


def append_markdown(payload: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md = RESULTS_DIR.parent / "RESULTS.md"
    header = (
        "# 后端性能基准结果\n\n"
        "由 `tools/bench/bench.py` 自动追加（后端版本变更 = "
        "`score_extraction/VERSION` 改动即触发）。\n"
        "口径：冷启动全链（BPM→三路分离→转写→记谱→打包）墙钟；"
        "准度 = BabySlakh Track00001 全混 note-F1（mir_eval，不含 offset；"
        "严格 ±50ms/±50cent，宽松 ±100ms/±100cent）。\n\n"
        "| 时间 | 后端 | 前端 | git | 触发 | 曲长(s) | 总耗时 | BPM | 分离 | "
        "转写 | 记谱 | 粗谱 | F1严 | F1宽 | P | R | 音符/参考 | 校验失败 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    if not md.exists():
        md.write_text(header, encoding="utf-8")
    sp = payload.get("speed") or {}
    ac = payload.get("accuracy") or {}
    st = (ac.get("strict") or {})
    lo = (ac.get("loose") or {})
    vc = payload.get("validate") or {}

    def f(x, dash="—"):
        return dash if x is None else str(x)

    row = (f"| {payload['started_at'][:19]} | {payload['backend_version']} "
           f"| {payload['frontend_version']} | `{payload.get('git', {}).get('sha', '')}` "
           f"| {payload.get('trigger') or '手动'} | {f(payload.get('audio_sec'))} "
           f"| {f(sp.get('total_sec'))} | {f(sp.get('bpm_sec'))} "
           f"| {f(sp.get('separate_sec'))} | {f(sp.get('transcribe_sec'))} "
           f"| {f(sp.get('notation_sec'))} | {f(sp.get('coarse_sec'))} "
           f"| {f(st.get('F'))} | {f(lo.get('F'))} | {f(st.get('P'))} "
           f"| {f(st.get('R'))} | {f(ac.get('est_notes'))}/{f(ac.get('ref_notes'))} "
           f"| {f(vc.get('failed'))} |\n")
    # 插到主表最后一行之后：RESULTS.md 里还有别的小节与表格，直接 append
    # 会把行挂到文件末尾（文档尾随表格后面）而脱离主表
    lines = md.read_text(encoding="utf-8").splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.startswith("|---") and ln.count("|") >= 18), None)
    if start is None:
        raise RuntimeError(f"{md} 缺少主表表头，无法定位插入点")
    end = start + 1
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    lines.insert(end, row.rstrip("\n"))
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prune_runs(work_root: Path, keep: int = 3) -> None:
    runs = sorted([p for p in work_root.glob("*") if p.is_dir()],
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for p in runs[keep:]:
        shutil.rmtree(p, ignore_errors=True)


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser(description="MUSE 后端性能基准")
    ap.add_argument("--audio", default=str(DEFAULT_AUDIO))
    ap.add_argument("--gt", default=str(DEFAULT_GT))
    ap.add_argument("--trigger", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--vocal", action="store_true",
                    help="额外测人声引擎（GTSinger 三条，按当前 MUSE_VOCAL_ENGINE）")
    ap.add_argument("--vocal-only", action="store_true",
                    help="只测人声引擎（跳过全链/准度），结果单独留档")
    ap.add_argument("--vocal-extended", action="store_true",
                    help="人声测扩展集（4 唱法 × 3 条 = 12 条，降方差）")
    args = ap.parse_args()

    if args.detach:
        return detach(sys.argv[1:])
    if not acquire_lock():
        return 3

    audio = Path(args.audio)
    try:
        if not audio.exists():
            print(f"[bench] 输入不存在：{audio}", file=sys.stderr)
            return 2
        if not audio.is_absolute():
            audio = (ROOT / audio).resolve()

        version, ginfo = backend_version(), git_info()
        started = dt.datetime.now().isoformat(timespec="seconds")
        engine = os.environ.get("MUSE_VOCAL_ENGINE", "some")

        if args.vocal_only:
            print(f"[bench] vocal-only engine={engine} @ {ginfo['sha']}",
                  flush=True)
            vocal = vocal_accuracy(
                engine,
                GTSINGER_EXTENDED if args.vocal_extended else None)
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            tag = f"{engine}{'-ext' if args.vocal_extended else ''}"
            out = RESULTS_DIR / (f"vocal-{tag}_v{version}_{stamp}_"
                                 f"{ginfo.get('sha', '')[:7] or 'nogit'}.json")
            payload = {"schema": 1, "kind": "vocal",
                       "backend_version": version,
                       "frontend_version": frontend_version(),
                       "git": ginfo, "started_at": started,
                       "trigger": args.trigger, **vocal}
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2)
                           + "\n", encoding="utf-8")
            print(f"[bench] vocal {engine}: F 严 "
                  f"{vocal['weighted_F_strict']} / 宽 "
                  f"{vocal['weighted_F_loose']}，P "
                  f"{vocal['weighted_P_strict']} R "
                  f"{vocal['weighted_R_strict']}，"
                  f"{vocal['total_sec']}s/{vocal['audio_sec']}s 音频", flush=True)
            print(f"[bench] 完成 → {out}", flush=True)
            return 0

        work_root = SE / "output" / "bench"
        work = work_root / f"v{version}_{dt.datetime.now():%Y%m%d-%H%M%S}"
        work.mkdir(parents=True, exist_ok=True)
        print(f"[bench] backend v{version} @ {ginfo['sha']} → {work}",
              flush=True)

        speed, err = run_chain(audio, work)
        if err:
            print(f"[bench] 失败：{err}", file=sys.stderr)
            return 1
        speed["coarse_sec"] = coarse_sec(audio, work)

        accuracy = {}
        validate = {}
        if not args.skip_accuracy:
            gt = Path(args.gt) if Path(args.gt).is_absolute() \
                else (ROOT / args.gt)
            accuracy = chain_accuracy(work, gt)
            validate = musicxml_checks(work)
            print(f"[bench] accuracy: F(strict)={accuracy['strict']['F']} "
                  f"F(loose)={accuracy['loose']['F']} "
                  f"notes={accuracy['est_notes']}/{accuracy['ref_notes']}",
                  flush=True)

        payload = {
            "schema": 1,
            "backend_version": version,
            "frontend_version": frontend_version(),
            "git": ginfo,
            "trigger": args.trigger,
            "note": args.note,
            "started_at": started,
            "audio": str(audio),
            "audio_sec": round(_duration(audio), 2) if _duration(audio) else None,
            "speed": speed,
            "accuracy": accuracy,
            "validate": validate,
            "vocal": vocal_accuracy(
                engine, GTSINGER_EXTENDED if args.vocal_extended else None)
                     if args.vocal else None,
            "work_dir": str(work),
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = result_path(version, ginfo.get("sha", ""))
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        append_markdown(payload)
        prune_runs(work_root, keep=3)
        print(f"[bench] 完成 → {out}", flush=True)
        print(f"[bench] 总耗时 {speed['total_sec']}s "
              f"（分离 {speed['separate_sec']} / 转写 {speed['transcribe_sec']} "
              f"/ 记谱 {speed['notation_sec']}），粗谱 {speed['coarse_sec']}s",
              flush=True)
        if accuracy:
            print(f"[bench] F1 严格 {accuracy['strict']['F']} / "
                  f"宽松 {accuracy['loose']['F']}，P {accuracy['strict']['P']} "
                  f"R {accuracy['strict']['R']}", flush=True)
        return 0
    finally:
        LOCK.unlink(missing_ok=True)


def _duration(path: Path) -> float:
    try:
        import soundfile as sf  # noqa: PLC0415
        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001
        return 0.0


if __name__ == "__main__":
    sys.exit(main())