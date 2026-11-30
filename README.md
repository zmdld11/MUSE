# 聆谱 MUSE

> 从一首歌到一份能播放、能跟读的乐谱 —— 多乐器扒带 · 自动记谱 · 交互播放全流程系统。

给定一段歌曲音频（mp3 / flac / wav），MUSE 自动完成乐器分离、多乐器转写、人声旋律提取，再把转写结果量化记谱为五线谱（MusicXML），并在网页播放器里提供「卷帘 + 谱面 + 原曲」三视图对照播放：谱面逐音光标跟播、原始音频与 MIDI 合成音可任意叠加试听。

当前状态：**v0.2.0（预览版）**——单人 demo 闭环已通，模型与记谱规则仍在迭代。

## 功能亮点

- **多乐器分离**：自研 VER-SEP 3.0b 吉他分离模型（GuitarSet F2' 0.74）负责吉他轨，Demucs / MelBand-RoFormer 负责其余乐器与人声。
- **多乐器转写**：ByteDance instrument-agnostic AMT（ia-amt）转写乐器声部；人声旋律由 VV-SVT 塔式模型（wav2vec2-large 前端）从人声 stem 中提取音符与元音（韵核）音头（可切 SOME / 自研 m3），器乐曲自动回退混音直推。
- **自动记谱**：节拍/拍速检测 → onset 量化到乐谱格点 → 时值重构（音符/休止/连音）→ 声部分配 → 和弦识别；支持 rubato 曲目的音频提拍吸附。
- **和声分析**：内置卡农进行 / 王道进行等常见和声模板匹配（含变奏与音型折叠），并基于 CoCoPops-Billboard bigram 语料给出和弦常见度 / 原创度指标。
- **交互播放器**：卷帘（piano roll）逐音高亮 + OSMD 五线谱光标跟播，MIDI 音源 / 原曲 / 二者叠加三种音源随时切换，各乐器轨道独立静音独奏。
- **一键管线**：本地桥服务（`pipeline_server.py`）让网页端「选择文件」直接触发全流程转写，进度条分阶段实时反馈。
- **粗谱预览**：转写启动后约 10 秒先出粗谱（轻量帧级模型，独立 CPU 子进程，不占 GPU），精修完成后自动替换——长曲不必干等。
- **前端音符过滤**：强度 / 最短时长即时过滤，卷帘与 MIDI 播放同步生效，不重跑模型。
- **手动 BPM**：一键管线产物可直接改 BPM，只重跑记谱段（约 1 分钟），不改分离与转写结果。

## 管线架构

```
                    音频 (mp3/flac/wav)
                          │
              ┌───────────┴───────────┐
              │      BPM / 节拍检测    │
              └───────────┬───────────┘
                          │
        ┌─────────────────┼──────────────────┐
        ▼                 ▼                  ▼
  VER-SEP 吉他轨     Demucs 乐器轨      MelBand 人声轨
        │                 │                  │
        ▼                 ▼                  ▼
     ia-amt            ia-amt          VV-SVT
        │                 │        （音符+元音音头）
        └─────────────────┼──────────────────┘
                          ▼
                 音符层 (notes.json / *.mid)
                          ▼
              记谱层（量化 · 时值 · 声部 · 和弦）
                          ▼
            MusicXML + 谱面 MIDI (score_mid)
                          ▼
           前端播放器（卷帘 / 五线谱 / 音源叠加）
```

## 快速开始

### 环境

- Windows + Python 虚拟环境（仓库根 `.venv/`，含全部后端依赖：torch / demucs / librosa / pretty_midi 等）
- 前端：Node 18+ 与 pnpm
- `score_extraction/external/` 下的第三方仓库与预训练权重（ia-amt、SOME、MSST、MelBand-RoFormer 权重等）不入库，需自备后放置到该目录

### 后端：一键转写

命令都在**项目根**执行（管线内部相对路径以根为锚点）。

```bash
# 单曲：音频 → 分离 → 转写 → 记谱 → 前端 demo 包
.venv/python.exe score_extraction/run_one.py <audio> --demo

# 把多个管线输出目录同步为前端曲库（frontend/public/demo）
.venv/python.exe score_extraction/run_one.py --demo-sync <管线输出目录1> <目录2> …

# 分离模式开关（off / versep_guitar 默认 / versep_demucs）
.venv/python.exe score_extraction/run_one.py <audio> --sep versep_guitar
```

### 前端：播放器

```bash
cd frontend
pnpm install
pnpm dev        # http://localhost:5173
```

### 网页端一键转写（本地桥）

```bash
.venv/python.exe score_extraction/pipeline_server.py   # 127.0.0.1:8420
```

桥启动后，播放器页「选择文件」选任意音频即自动走完整管线（进度浮层分阶段显示），完成后直接装载卷帘与谱面。转写启动约 10 秒后先出粗谱预览，可先看先听；左栏可调音符过滤与手动 BPM。

## 开发验证

改动发布前按 [`VALIDATION.md`](VALIDATION.md) 的模板记录：构建与测试、真实曲 case、交互勾验、已知风险。

## 版本与性能基准

- 版本号唯一来源：后端 `score_extraction/VERSION`，前端 `frontend/package.json`（播放器顶栏显示 `v…`）；前端版本同时同步到 `src-tauri/tauri.conf.json`。
- 用户可读的版本说明见 [`CHANGELOG.md`](CHANGELOG.md)；发版 = 改版本号 + 更新 CHANGELOG → 建 annotated tag（`backend-v0.2.0` / `frontend-v0.2.0`）。
- **后端版本变更会自动跑性能基准**：`.githooks/post-commit` 检测到 `score_extraction/VERSION` 改动后，在后台执行 `tools/bench/bench.py`（`MUSE_NO_BENCH_HOOK=1` 可关；日志 `benchmarks/bench.log`）。首次克隆需执行一次 `git config core.hooksPath .githooks` 启用。
- 基准口径：冷启动全链（BPM → 三路分离 → 转写 → 记谱 → 打包）逐阶段墙钟 + 粗谱预览耗时；准度 = BabySlakh Track00001 全混 note-F1（mir_eval，严格 ±50ms/±50cent 与宽松 ±100ms/±100cent，不含 offset）+ MusicXML 校验失败数。
- 结果按后端版本留档：`benchmarks/results/backend-v<版本>_<时间>_<sha>.json`，headline 追加到 [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)，可随时按版本回溯对比。
- 手动跑：`.venv/python.exe tools/bench/bench.py`（`--vocal` 加测人声引擎，`--skip-accuracy` 只测速度）。

## 仓库结构

```
score_extraction/        后端管线（运行时必需）
  run_one.py             一键流 CLI（音频 → 记谱 → demo 包）
  pipeline_server.py     网页端一键转写本地桥（HTTP；/health 带版本号）
  VERSION                后端版本号（改它 = 发版，自动触发性能基准）
  src/                   分离 / 转写 / 记谱 / 和弦 / 导出各层实现
  model/ external/       运行期权重（自训部署件 + 第三方，不入库）
  runtime/               推理代码部署副本（git 隔离，改模型须手动同步）
  test/                  后端单测
frontend/                网页播放器（React + Vite + Tailwind + OSMD）
  src-tauri/             Tauri 桌面壳
source_separation/       分离模型运行权重 versep/（训练件已迁 train/legacy/）
tools/bench/             性能基准脚本（速度 + 准度）
benchmarks/              基准结果（RESULTS.md + results/*.json，按后端版本留档）
docs/                    项目文档（README 索引；archive/ 为历史稿）
notebook/                Obsidian 研究笔记（架构/文献/实验结论）
checkpoints/             ia-amt 运行权重（best_model*.pth，不入库）
data/ .venv/ output/ music/ train/   本地数据集/解释器/产物/训练区（git 忽略）
```

## 致谢与引用

本系统站在以下开源工作的肩膀上：

- [Demucs](https://github.com/adefossez/demucs)（htdemucs_6s）— 乐器分离
- [MelBand-RoFormer](https://github.com/sucvr/ConvertModel_RoFormer_CaPtions)（KimberleyJSN 权重）与 [MSST](https://github.com/ZFTurbo/Music-Source-Separation-Training) — 人声分离
- [ia-amt](https://github.com/anime-song/instrument-agnostic-amt)（instrument-agnostic AMT）— 多乐器转写
- [SOME](https://github.com/openvpi/SOME)（ISMIR 2022）— 人声音符级转写
- [basic-pitch](https://github.com/spotify/basic-pitch)（Spotify）— 评测基线
- [OpenSheetMusicDisplay](https://github.com/opensheetmusicdisplay/opensheetmusicdisplay) — 五线谱渲染
- [smplr](https://github.com/danigb/smplr) / Tone.js 生态 — 浏览器 MIDI 合成
- 和弦语料：[CoCoPops](https://github.com/CoCoPops-CSM) Billboard 和弦标注数据集

## 路线图

- [x] 一键管线闭环（音频 → 乐谱 → 播放器）
- [x] 人声旋律轨（MelBand + VV-SVT 塔式，预览版；SOME / m3 可切）
- [x] 元音（韵核）音头输出（vt 引擎，供逐字对齐/切分锚点）
- [ ] 颤音 / 滑音的后处理修正（人声音符过碎问题）
- [ ] choir / 和声轨的区分
- [ ] 谱面编排美感（声部排布 · 间距 · 和弦对齐）
- [ ] 桌面端（Tauri）内置管线

## 许可证

本项目代码采用 [MIT License](LICENSE)。

注意：本项目调用或参考的第三方模型与代码（Demucs、MelBand-RoFormer、ia-amt、SOME、basic-pitch、OSMD 等）遵循其各自原始许可，不在本项目的 MIT 授权范围内。
