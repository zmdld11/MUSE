# AGENTS.md — MUSE 识谱系统工作规则（每次会话自动加载）

## 定位

本仓库 = **聆谱 MUSE 识谱系统**（开源、公开）。姊妹仓（2026-09-14 重组定稿）：

- `D:\program_project\VV-SVT` — **论文模型仓**（私有）：VT 塔式人声转写线（音符+韵母+颤音头）
  的训练/推理/评测代码（平铺开源训练仓格式）+ 实验台账（issue 板）+ 实验记录；
  开工先读那边 HANDOFF.md
- `D:\program_project\VV-SVT-Paper` — 论文写作与投稿、调研与选题、文献库（纯文本）
- dyylab 服务器 `~/zmdld11/score_extraction` — **仍是 09-14 前旧布局**，迁服待办见 VV-SVT issue 板

## 仓库布局（2026-11-30 工作区整理后）

- **两大工作区只留运行必需**：`score_extraction/`（管线 `src/` + 运行 ckpt `model/`
  + 第三方权重 `external/` + 先验 `data/` + 产物 `output/`）、`frontend/`
  （React 播放器 + `src-tauri/` 桌面壳）
- **`source_separation/`** 只留分离模型运行权重 `versep/`（`versep_sep.py` 硬编码）；
  训练/评测遗留件（data/model/output/pretrained/demucs-main/src）已迁
  `train/legacy/source_separation/`（git 隔离）
- **`MUSE\train\`（git 隔离）** = 本仓自训模型训练区：`vocal_crnn/`（m 系生产线）、
  `guitar_crnn/`、`sep_tasep/`、`piano_legacy/`、`nam/`、`build/`（数据构建）、
  `eval/`（MUSE 线评测）、`data/ model/ output/ legacy/`（训练数据/研究 ckpt/实验产物归档）
- **`score_extraction/runtime/`（git 隔离）** = 推理代码部署副本：`vocal_crnn/`（m3 引擎三件）、
  `vt/`（塔式引擎件）、`piano/`（model/model_v4）、`notation/`（validate_musicxml）。
  **改模型代码后须手动同步副本**（塔线源头在 VV-SVT 仓，其余在 `MUSE\train\`）
- 人声引擎开关 `MUSE_VOCAL_ENGINE = vt|some|m3`（**默认 vt** = VV-SVT 塔式部署配置，额外
  产出元音音头；some = 旧默认；m3 = 自研 VocalCRNN）
- 人声 onset 校准 `MUSE_VOCAL_ONSET_SHIFT_MS`（毫秒，负=更早，0=关闭；默认按引擎
  some −80 / m3 −40 / vt −60，见 `src/vocal_onset_calib.py` 与 `benchmarks/RESULTS.md`）
- **文档 / 基准 / 脚本**：`docs/`（唯一文档入口，`archive/` 放历史稿）、
  `benchmarks/`（按后端版本留档的性能结果）、`tools/bench/`（基准脚本）
- **`instrument_recognition/` 已移出本仓**（2026-11-30）：`src/` 本就为空、主代码零引用，
  归档在 `D:\program_project\instrument-recognition-legacy`（其 6.8G 自带 env 已删）

## 开发规范（对齐《软件开发全流程规范》v2.3，2026-11-30 并入）

> 完整手册：`D:\program_project\dev-workflow\开发规范-zmdld11.md`
> （源仓库 https://github.com/zmdld11/dev-workflow ，改动以该仓库为准）。
> 下面是本项目实际执行的裁剪版：个人项目，不引入 PR 评审 / 分支保护 / 双周迭代。

### 流程

1. **调研先行**：新功能先看开源方案、论文、同类项目，结论落到 issue 或 docs，不留在对话里。
2. **issue 驱动**：一个功能 / 一个 bug / 一次重构 = 一个 issue；开工前写清
   背景与目标、实现规划（方案要点 / 涉及文件）、验收标准。粒度 = 方案级
   （一个方案从提出到结算写在一个 issue，衍生方案另开）。
3. **非平凡任务先出规格**：先给实现计划（改哪些文件、分几步、怎么验证），
   经用户确认再写码。
4. 开发 → 验证 → 当天 commit → push（本项目 2026-09-08 起授权直接 push main）。

### 验证门（本项目的 CI 替代品；仓库未配 GitHub Actions）

- 前端：`pnpm --dir frontend build`（`tsc --noEmit && vite build`）必须绿。
- 后端：`python -m py_compile` 改动文件；跑 `score_extraction/test/` 相关单测。
- 性能 / 准度：后端管线改动必须能过 `tools/bench/bench.py`；发版基线见
  `benchmarks/RESULTS.md`（准度确定性、速度有 ±10% 抖动，跨版本优先看 F1）。
- 真实曲手测与交互勾验写进 `VALIDATION.md`；没测的项必须写明，不许报"应该没问题"。

### commit 与版本

- Conventional Commits（`feat/fix/docs/refactor/test/chore`）+ issue 号；
  一个 commit 只做一件事；推送前检查改动与新增文件不含密钥/账号。
- SemVer；后端版本唯一来源 `score_extraction/VERSION`，前端 `frontend/package.json`
  （并同步 `src-tauri/tauri.conf.json`）。
- 发版：改版本号 → 更新 `CHANGELOG.md` → 建 annotated tag
  `backend-vX.Y.Z` / `frontend-vX.Y.Z` → push。**发版动作按用户指令执行**
  （tag/Release 默认等指令，不自行发）。
- 后端版本变更会自动跑性能基准（`.githooks/post-commit`，见 README）。

### agent 协作

- **危险操作二次审核**：删除、批量变更、改写 git 历史、仓库外系统级操作，
  执行前展示完整命令与影响，经用户确认再动；本地 `add`/`commit` 自主，
  `push` 按项目授权。
- subagent 可并行与长时间监测，但**禁止 subagent 再派生 subagent**。
- 每次推送后检查新 issue / PR；有新内容先出后续规划待批，不擅自开工。
- 本文件只写 agent 推断不出来的约定（命令、路径、硬约束），保持短小可执行。

## 研究线与服务器

- 研究类请求（模型训练/评测/论文写作）→ 按 VV-SVT/AGENTS.md 执行；
  塔线代码直接改 VV-SVT 仓（live 树），m 系/吉他/分离训练线改 `MUSE\train\`

## 铁律（违反=事故）

1. git：**当天改动当天 commit，commit 后直接 push origin**（push 授权 2026-09-08；
   跨天未提交修改曾整块丢失）；tag/Release 仍等用户指令
2. 本机 python = 项目根 `.venv/python.exe`（2026-11-30 由 `env/` 改名），
   且 cwd 必须在项目根（相对路径锚点）
3. 服务器只动 `~/zmdld11`；大上传前 `df -h` 现查；删任何东西先报清单等用户点头
4. 公开仓库只放识谱系统：论文研究产物（训练脚本/权重/实验记录）一律不 `git add`，
   `.gitignore` 已隔离 `/train/`、`score_extraction/runtime/`、权重与产物目录；
   **论文研究数字绝不进本仓（commit、issue 一律不进）**。
   例外：系统性能基准（`benchmarks/` 的耗时/note-F1/校验结果）属工程回归指标，
   按用户要求入库并在 issue 中引用。
