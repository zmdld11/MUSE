# 验证记录（VALIDATION）

面向用户视角的发版验证记录：每次改动实际跑了什么、真实曲表现如何、哪些交互勾验过、
还有哪些已知风险。**这里只放系统验证**，不放研究数字与内部评测细节。

## 记录模板

```markdown
## YYYY-MM-DD — 主题（issue #N）

### 环境
- Windows / Node / pnpm / Python（env/）版本；GPU 型号

### 构建与测试
- 命令、耗时、结果（通过/失败）；失败项与原因

### 真实曲 case
- 文件（时长/大小）、输入、耗时、产物规模
- 粗谱/精修各阶段实际时间

### 交互勾验
- [ ] 逐项列出实际点过的流程（含失败/回退路径）

### 已知风险与未覆盖
- 明确列出没测的、可能出问题的、留待后续的
```

---

## 2026-11-29 — 长曲先粗后精 + 过滤免重跑 + 手动 BPM（issue #6 / #7 / #8）

### 环境

- Windows 10.0.26300 x64；Node v24.13.1；pnpm；Python 用仓库根 `env/python.exe`
- 单 GPU（8G 级）；浏览器验证用 Chrome 无头模式

### 构建与测试

- `python -m py_compile score_extraction/pipeline_server.py score_extraction/coarse_preview.py`：通过
- `pnpm --dir frontend build`（`tsc --noEmit && vite build`）：通过，约 8s；
  主 chunk 1630 kB（gzip 449 kB），构建产物正常
- 仓库内前端暂无自动化交互测试（未覆盖项，见下）

### 真实曲 case

**粗谱预览（单跑）**

- 输入：`地球最後の告白を - 鹿乃.flac`（273.5s / 29.2 MB）
- 命令：`env/python.exe -I score_extraction/coarse_preview.py <audio> <out.mid>`
- 结果：**9.4s** 产出 17 KB `coarse.mid`（ONNX CPU，独立子进程）

**全链集成（含 coarse 标志）**

- 输入：同一歌曲前 25s 截片（WAV，PCM_16）
- 结果：**第 5 秒** `/progress` 即返回 `coarse: true` 且 `coarse.mid` 落盘；
  全链 **103.1s** 完成（与浏览器性能测试并行负载下；正常空载应更快）
- 阶段观察：`bpm → 吉他分离 → 钢琴分离 → 多乐器转写 1/3、2/3 → 人声分离 → 人声转写 → done`

**手动 BPM 重记谱**

- 输入：历史缓存任务（`output/web_jobs/a369d406aaad`，花海，264.6s，原 BPM 74.9）
- 请求：`POST /rebpm/a369d406aaad {"bpm": 100}`
- 结果：**63.3s** 完成；`notes.json` / `notation/notation.json` / `info.json` 三处 BPM 均为 100；
  `notes.orig.json` 已自动留底；分离/转写产物未变
- 备注：该任务为本地缓存测试产物，非正式曲库输出

### 交互勾验

- [x] 前端生产构建通过（类型检查 + 打包）
- [x] 粗谱预览：`/progress` 的 `coarse` 字段与 `coarse.mid` 端到端接通
- [x] 手动 BPM：接口端到端（改值 → 重记谱 → 三处产物一致）
- [ ] 浏览器内实际拖动过滤滑块 / 点击编辑 BPM：未做自动化勾验，待手动验收

### 已知风险与未覆盖

- 过滤滑块与 BPM 编辑的 UI 交互未做浏览器端 e2e，仅有构建与接口验证
- 手动 BPM 会清除 `beat_times/pulse_sec`（以用户网格为准），原自动拍跟踪结果
  保留在 `notes.orig.json`，暂无一键恢复入口
- 粗谱预览为单模型混音直推，不做分轨，仅用于「先看先听」，不代表精修质量
- 粗谱子进程失败/超时（240s）时静默跳过，精修不受影响；该回退路径未做故障注入测试
- 手动 BPM 重记谱在 264.6s 曲上 63.3s，略高于 issue #7「≤60s」的原定目标

---

## 2026-11-30 — 谱面光标漂移修复 + 版本标签与自动性能基准（v0.2.0）

### 环境

- Windows 10.0.26300 x64；Chrome 无头（puppeteer-core）做谱面几何与播放采样
- Python 用仓库根 `env/python.exe`；单 GPU（4060 Laptop 8G）
- 基准输入 `data/babyslakh/babyslakh_16k/Track00001`（241.6s 全混，GT=all_src.mid）

### 根因（光标跳回小节开头）

- OSMD 把 MusicXML 的 `<forward>`（music21 放和弦符号用的空走）建成「无音符
  staffEntry」：时间戳在小节中间，刻版 x 却贴在小节左缘 → 光标在那一时刻
  跳回小节开头、下一音符再跳回来
- 休止符字形按「时值中点」排版（长休止被排到小节偏右），字形 x 不能当时间锚
- 吉他轨第二份 TAB 谱表用三连音改写，时间网格与主谱表差 ~1/12 拍；两表混用
  会在同一时刻左右打摆 8–10px
- 修法：丢弃无音符条目；所有锚点 x 统一对齐「主谱表真实音符」的 (QL→x)
  线性插值基准（`frontend/src/widgets/score-view/ScoreView.tsx`）

### 构建与测试

- `pnpm build`（`tsc --noEmit && vite build`）：通过
- **谱面锚点体检**：18 首演示曲 × 全部谱面轨道 = **95 组**，检查「锚点越出
  所属小节 / 行内 x 倒走 / 小节顺序回退」：修复前 7 组共 74 处，修复后 **0**
- **真播放采样**：`seiza/distorted_guitar` 38.1s、`canon/piano` 30.0s、
  `xiaochou/acoustic_guitar` 21.4s，共 1385 帧，回跳 **0** 次

### 真实曲 case（v0.2.0 基线条）

- BabySlakh Track00001 全混（241.6s），冷启动全链 **275.2s**：
  BPM 10.2 / 分离 147.4 / 转写 101.9 / 记谱 15.4；粗谱预览 **7.8s**
- 准度：note-F1 严格 **0.419** / 宽松 **0.423**（P 0.564 / R 0.333，
  1217 音 vs 参考 2059）；6 轨 MusicXML 校验 **0 失败**
- 结果文件：`benchmarks/results/backend-v0.2.0_*.json`；headline 见
  `benchmarks/RESULTS.md`

### 交互勾验

- [x] 版本号：后端 `/health` 返回 `version`，前端顶栏显示 `v0.2.0`
- [x] 自动基准：`.githooks/post-commit` 在 `score_extraction/VERSION` 变更时
  后台触发（本次基线为手动触发）
- [ ] 用户手看/手听光标（自动化采样无回跳，仍需人眼验收观感）

### 已知风险与未覆盖

- 休止期间光标按插值移动（不再跳回），长休止处单步位移较大但方向单调
- 双谱表轨（吉他 TAB）锚点以主谱表几何为准，TAB 行内的细微间距差被抹平
- 自动基准占 GPU 约 5 分钟（后台运行，日志 `benchmarks/bench.log`）；
  与用户正在跑的一键转写同时进行会有显存竞争风险
- 基准目前只覆盖一首 BabySlakh 曲目；曲目/曲风扩展待后续（多曲取中位数）

---

## 2026-11-30 — 工作区整理（随 v0.2.0）

### 变更

- `env/` → `.venv/`：同一套 conda 布局环境改目录名（不是 venv 迁移）；代码 4 处引用同步
  （`frontend/vite.config.ts`、`score_extraction/src/versep_sep.py`、`piano_stem_sep.py`）
- `instrument_recognition/` 整体移出仓库 → `D:\program_project\instrument-recognition-legacy`；
  其 6.8G 自带 env 经确认删除（归档目录剩 40M：ckpt / 实验输出 / data 脚本）。
  依据：`src/` 与 `test/` 均为空、主代码零引用，已完全脱离管线
- `source_separation/` 只留 `versep/` 运行权重（`versep_sep.py` 唯一依赖）；
  `data` 9.4G + `output` 222M + `model` 108M + `pretrained` 160M + `demucs-main` + 训练脚本
  迁 `train/legacy/source_separation/`（git 隔离）
- 文档收拢 `docs/`：新增 `docs/README.md` 索引，`docs/archive/` 收 2026-07 方案、
  `score_extraction/markdown/` 全部设计稿、项目重启计划书；`mirlab_tmp.html` 移出仓库（未删）
- `MUSE.code-workspace` 去掉「乐器识别工作区」（本地文件，不入库）

### 验证

- `.venv/python.exe -I -c "import sys, torch, librosa, pretty_midi, mir_eval"`：通过；
  `sys.prefix` 指向新目录，`torch 2.5.1`、`cuda True`；`.venv/bin/cudart64_110.dll` 在位
  （MSST 子进程 PATH 依赖）
- `pipeline_server` 启动：`/health` → `{"ok": true, "version": "0.2.0"}`
- `pnpm build`：通过（6.7s）
- 全链快速冒烟（GTSinger 单句 wav，改目录名后重跑）：BPM → 三路分离（VER-SEP /
  bs-roformer 钢琴 / MelBand 人声）→ ia-amt + SOME 全部正常加载与推理；
  10s 单句片段被记谱准入层判为「无准入轨道」（预期行为，未走到 MusicXML 导出）