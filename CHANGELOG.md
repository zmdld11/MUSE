# CHANGELOG

本项目版本号：后端 `score_extraction/VERSION`，前端 `frontend/package.json`。
格式参考 Keep a Changelog，版本号遵循 SemVer。

## [0.3.0] — 2026-11-30

### 新增

- **元音（韵核）音头输出**：VV-SVT 人声前端新增 `vowel_onsets`（论文部署配方：
  局部峰 + 贪心间隔抑制 + 三角亚帧插值，阈值 0.5 / 最小间隔 80ms）。元音头用
  再校准 ckpt（`vt_vheadft_m4.last.ckpt`，与音符 ckpt 共享前端层权与三塔权重、
  仅 `head_vowel` 不同），只建塔+头（11.4M）并复用同一份前端特征，不额外跑
  w2v2。结果随 `notes.json` 顶层 `vowel_onsets` 落盘，并计入
  `source.vocal_lyric_audit.vowel_onsets`。

### 变更

- **默认人声引擎 some → vt（VV-SVT 塔式）**：`MUSE_VOCAL_ENGINE` 未设置时走 vt，
  some / m3 仍可切换。GTSinger 校准后 note-F1 严格档 vt 0.281 > some 0.256
  （12 条扩展集）、0.246 > 0.175（3 条标准集）。
- **vt 显存自适应窗口**：w2v2 自注意力显存随窗长平方增长，8G 卡被桌面程序占掉
  一半时旧逻辑会整段回退 CPU（一首歌几分钟）。改为按剩余显存分档 90 / 45 / 20s，
  只有 <2.8G 才落 CPU；日志打印 `loaded … on cuda (win 45s)`。

## [0.2.1] — 2026-11-30

### 修复

- **人声 onset 系统性偏晚**：三个引擎的 onset 都落在发声（元音）起点，而谱面
  口径的音符起点是字头，GTSinger 12 条实测中位偏晚 40–90ms。整体前移
  （some −80ms / m3 −40ms / vt −60ms；只动 onset、不动 offset），
  note-F1 严格档 some 0.083→0.256、m3 0.224→0.297、vt 0.215→0.281。
  `MUSE_VOCAL_ONSET_SHIFT_MS` 可覆盖（毫秒，负=更早，0=关闭）。

## [0.2.0] — 2026-11-30

### 新增

- **粗谱预览**：长曲转写启动后先出粗谱（basic-pitch，CPU 子进程），精修完成自动替换；
  273.5s 曲实测 9.4s 出粗谱。
- **前端音符过滤**：强度 / 最短时长即时过滤，卷帘与 MIDI 播放同步生效，不重跑模型。
- **手动 BPM**：一键管线产物可改 BPM，只重跑记谱段（约 1 分钟）。
- **版本与性能基准**：前后端版本号 + tag；后端 `VERSION` 变更自动跑
  `tools/bench/bench.py`（全链逐阶段耗时 + BabySlakh note-F1 + MusicXML 校验），
  结果按版本留档在 `benchmarks/`。
- `VALIDATION.md` 发版验证记录；`docs/` 文档索引与归档。

### 修复

- **谱面跟谱光标偶发跳回小节开头**：丢弃 OSMD 中由 `<forward>` 生成的无音符占位锚点；
  休止符与吉他 TAB 谱表的锚点 x 统一对齐主谱表真实音符的 (QL→x) 插值基准。
  95 组「曲目×轨道」静态体检查零违规，3 曲真播放采样零回跳。

### 变更

- 工作区整理：`env/` → `.venv/`；`instrument_recognition/` 移出仓库；
  `source_separation/` 只保留 `versep/` 运行权重；文档收拢到 `docs/`。

## [0.1.0-pre] — 2026-08-28

首个预览版：音频 → 分离 → 多乐器转写 → 人声旋律 → 量化记谱（MusicXML）→
网页播放器（卷帘 / 五线谱 / 原曲叠加）全流程闭环，附 11 首演示曲库。