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