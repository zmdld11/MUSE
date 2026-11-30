# source_separation/

**本目录只放分离模型的运行权重**：`versep/`（VER-SEP 3.0b，mel-band-roformer 吉他分离）。
`score_extraction/src/versep_sep.py` 直接读取此处的
`VERSEP3.0b_roformer_guitar_ep10_sdr12.3279.ckpt` 与 `config_guitar_finetune_v1.yaml`，
换机器时把权重放回 `versep/` 即可（权重不入库，>100MB）。

- 训练/评测代码、数据、历史输出已于 2026-11-30 迁到 `../train/legacy/source_separation/`
  （git 隔离，不入库）；新版训练线在 `../train/sep_tasep/`。
- 人声/钢琴 stem 的权重不在本目录：分别由 `score_extraction/external/` 下的
  MelBand-RoFormer 与 bs_roformer 提供。