# Fashion-MNIST checkpoint research notes

Source-document snapshot: 2026-08-14, commit
`e91a8782c07fe18d1388f2b093f571810502cf23`. Original measurement dates were not
recorded in this file. Documentation review: 2026-10-27; no W&B refresh,
training or evaluation was performed. These notes preserve the pre-sweep evidence
and proposals rather than a live experiment status.

No final Fashion-MNIST val_acc-selected checkpoint was identified in that
record. This is an evidence gap in the snapshot, not a claim about later work.

## Selection and storage policy recorded at the time

- Selection metric: validation accuracy.
- Tie-breaker: validation loss.
- Test data: not used for selection.
- Durable storage: W&B run-output artifacts, using R2 reference storage when
  `CHECKPOINT_BUCKET_URI` is present.

The proposed follow-up was to record the selected run artifact and representative
checkpoint after the confirmation sweep. Neither is identified in this snapshot.

The record named `scripts/wandb_fashion_mnist_cnn_test_eval.py` for materializing
evaluation commands from W&B run-output artifacts, with three finished
confirmation seeds required before selecting a config for a test audit. The
script and artifact contracts were not reverified in this documentation review.
