# CIFAR-10 research notes

Documentation review: 2026-10-27. The table preserves migrated run evidence;
the dated comparison below preserves a separate seed-level summary. Their peak
and selected-checkpoint metrics retain their original meanings. This review ran
no training, evaluation or tracker refresh and establishes no current winner.

## Migrated experiment results

| ID | Experiment | Best Val Acc | Best Val Loss | Test Acc | Decision | Report |
|---|---|---:|---:|---:|---|---|
| 001 | ResNet-18 gradient-clipping baseline | 0.6880 | 1.8596 | - | Baseline only | experiments/001_resnet18_gradclip_baseline/report.md |
| 002 | ResNet-18 CIFAR stem | 0.6948 | 0.8702 | - | Keep as evidence that the CIFAR stem helps early validation behavior | experiments/002_resnet18_cifar_stem/report.md |
| 003 | WRN-28-10 CutMix vs erasing candidate | 0.9640 | 0.4197 | - | Strongest candidate in the migrated record; test set not used for selection | experiments/003_wrn28_10_cutmix_vs_erasing/report.md |

Notes:

- Metrics above were migrated from existing local CSVs/reports/artifact downloads.
- The WRN row reports the best observed validation accuracy from the downloaded metrics CSV; its selected checkpoint summary in the generated report records `evaluation/selected/val/acc = 0.9624`.
- The migrated records did not include a final selected-candidate test result.

## 2026-05-30: recorded CIFAR-10 validation comparison

Preserved from the former experiment-status section in `AGENTS.md` during the
2026-10-27 documentation review. This records the comparison reported then;
W&B rankings and artifact availability were not refreshed for this review.

The recorded validation setup was:

- Model: Wide ResNet WRN-28-10.
- Recipe: AdamW, `lr=0.0003`, `batch_size=128`, cosine schedule, label
  smoothing `0.05`, mixup `0.2`, medium color jitter, RandAugment `N=1/M=7`,
  CutMix `alpha=1.0` on `p=0.5` of batches with MixUp fallback on the rest,
  early stopping/checkpoint selection by best validation loss.
- Config basis:
  `configs/experiment/local/cifar10_wrn28_10_aug_cosine75_ls005_jitter_medium_randaug_n1_m7_earlystop_mixup02_cutmix05_errors.yaml`
  with `configs/model/wide_resnet.yaml`.
- W&B sweep comparison: https://wandb.ai/tsilva/dlab/sweeps/oqqnf2am
- Confirmed seeds:
  - Seed `1337`, run `i74h6ia5`: selected val acc `0.9580`, selected val
    loss `0.4114`, validation errors `210`.
  - Seed `2024`, run `gbjs85ip`: selected val acc `0.9486`, selected val
    loss `0.4372`, validation errors `257`.
  - Seed `9001`, run `shhjijpo`: selected val acc `0.9624`, selected val
    loss `0.4080`, validation errors `188`.
- Three-seed mean selected validation accuracy is about `0.9563`, mean selected
  validation loss is about `0.4189`, and mean validation errors are about
  `218.3`.
- This beat the prior WRN-28-10 MixUp-only incumbent at about `0.9485` mean
  selected validation accuracy, `0.4283` mean selected validation loss, and
  `257.7` mean validation errors. The same sweep's light RandomErasing arm
  reached about `0.9513` mean selected validation accuracy, `0.4223` mean
  selected validation loss, and `243.0` mean validation errors, so CutMix is the
  stronger recipe in that comparison.
