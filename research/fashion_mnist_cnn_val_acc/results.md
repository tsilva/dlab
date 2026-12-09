# Fashion-MNIST research notes

Source-document snapshot: 2026-08-14, commit
`e91a8782c07fe18d1388f2b093f571810502cf23`. Original measurement dates were not
recorded in this file. Documentation review: 2026-10-27; no W&B refresh,
training or evaluation was performed. These notes preserve the pre-sweep evidence
and proposals rather than a live experiment status.

## Incumbent Before Val-Acc Selection Sweep

The recorded W&B evidence from the Fashion-MNIST CNN studies identified the
incumbent family as the shallow/wide CNN with `[64, 128, 256]` channels,
cosine schedule, EMA, label smoothing `0.02`, and random affine augmentation.

| Variant | Seeds | Mean Val Acc | Std | Best Val Acc | Mean Val Loss |
|---|---:|---:|---:|---:|---:|
| dropout `0.1`, wd `0.00003` | 3 | 0.951500 | 0.001500 | 0.953000 | 0.266265 |
| dropout `0.2`, wd `0.00003` | 3 | 0.951389 | 0.001858 | 0.953500 | 0.265328 |
| dropout `0.2`, wd `0.00010` | 3 | 0.950111 | 0.002750 | 0.952833 | 0.266821 |

Best observed single run:

- W&B run `qwfq2ihy`
- seed `3`
- dropout `0.2`
- weight decay `0.00003`
- validation accuracy `0.953500`
- validation loss `0.258240`

## Diagnostic Insight

The main failure mode is not lack of raw depth. Plain deeper CNNs and residual
deep variants did not beat the shallow/wide family; the worst no-BN deep runs
collapsed to chance-level accuracy with loss near `log(10)`, which indicates an
optimization or gradient-flow failure rather than ordinary overfitting.

The diagnosis proposed selection and regularization around the observed
shallow/wide family as the next search neighborhood, rather than more depth.

## Proposed follow-up at the time

The proposal was to run `001_wide_cnn_val_acc_selection`, rank by mean validation
accuracy across seeds, use validation loss only as a tie-breaker, and defer test
evaluation until a validation winner was selected. This record contains no
results for that proposed sweep and does not establish whether later work ran it.
