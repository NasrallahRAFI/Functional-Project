# V5.1 donor-selection index amendment

Date: 2026-11-29  
Scope: training-path performance only; split-008 and all scientific settings remain fixed.

## Authorization and implementation

The owner authorized replacing the per-sample donor scan in `V51TrainingData`
with an index built once from the finalized `train_rows`. The shared
`phase_p5.py` implementation of `choose_mix_donor` remains unchanged and is
the reference implementation for parity tests.

The index stores the same eligible train-negative rows in sorted group order
and sorted clip order, with separate pools for positive-base strata and other
bases. It uses the existing `_aug_key` and `integer` objects. It maps a keyed
uniform group draw around the base row's own group and returns a copy of the
selected row. Donor eligibility, order, random keys, draws, tensors, arithmetic,
and augmentation behavior must remain bit-identical.

## Fixed boundaries

No change is authorized to `phase_p5.py`, `randomness.py`, `augment_power`, the
sampler, split-008, model, float32 precision, batch size, draws, optimizer,
scheduler, stopping or selection rules. No augmented-tensor cache, retry/sleep
change, or frontend optimization is included. GPU T3/T4 must be repeated with a
new package identity before any training continuation. C0 and FULL remain
unstarted under this amendment.

## Required verification

The old selector remains the parity oracle. Required checks cover synthetic
eligibility and base-group edge cases, every real train base clip, 5,000 seeded
real triples, tensor equality for 2,000 draws in each of epochs 0 and 1, the
first three real batches of each epoch, and preservation of `train_rows` length
and row-object identities. Any mismatch stops the work.

The package manifest retains membership SHA-256
`81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa`. Before
re-running T3/T4, prior GPU records are copied under
`reports/superseded_<old-manifest-prefix>/`. The new T4 A0 checkpoint hash must
also match the earlier GPU smoke hash. Work stops after T3/T4 and the before/
after measurements; no C0 or FULL run is authorized by this amendment.

Every later run, including tagged smoke runs, must resolve and assert the T3
GPU identity. The runner searches ancestor roots so nested smoke directories
still use the cohort record in the GPU root's `reports/` directory.
