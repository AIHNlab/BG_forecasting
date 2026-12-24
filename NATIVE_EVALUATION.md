# Native evaluation

## Synthetic CPU check

Use a fresh CPython 3.10 environment. Follow
[requirements-native.txt](requirements-native.txt), installing the matching CPU builds of
PyTorch and torchvision first. Run this CPU check in a POSIX shell from the repository root.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=tests python -B -m unittest \
  test_native_sources test_native_pack test_reconstruction test_frozen_calibration \
  test_frozen_outer_neural test_verified_forecasts test_chronos_receipt
```

These tests use synthetic inputs and a stand-in for Chronos. They need no study files or
pretrained weights.

## Model and inputs

[Native preparation](pipeline/native_data.py) uses `read_native` and
[Series and Windows](data/windows.py). [train_development.py](train_development.py) uses
[native.build and fit](trainers/native.py) with
[iTransformerMasked.Model](architectures/iTransformerMasked.py). Each history has 2,280
five-minute slots for glucose, bolus and carbohydrate. The forecast head returns 24 point
estimates without a variance estimate. Reconstruction and low/high alarm logits are separate
outputs.

Training randomly masks two-hour channel patches (`-6`, with `-9` for missing inputs). Both
primary modes retain all three channels and train alarms. `full` reconstructs masked glucose
and event neighborhoods. `cgm` omits event loss terms with the same denominator. `none`
disables reconstruction. The separate `no_recorded_events` control removes event inputs
during training and inference with alarms and reconstruction off. The `no_events` stress view
removes them at inference only. See [native forecasting](NATIVE_FORECASTING.md).

## Frozen evaluation in order

These Python functions require a caller to supply recordings and metadata, verify the source
and runtime, and coordinate the steps below. Pinning means keeping the expected identities,
counts and hashes independently of the artifacts under verification. Keep all run artifacts
outside the checkout.

1. **Development.** Use `blocks, split = prepare(root, Settings(), evaluation=False)`. Shared
   source tables may include other roles. Write only training and validation blocks with
   [write_pack](pipeline/native_pack.py), then use `datasets(read_pack(path, split))` to
   build the windows. Record the archive SHA-256, split, window counts, training scaler
   digest and `trainers.native_run.input_digest(train, validation)` on that reloaded view.
   Pass these and each exact plan to
   [read_verified_validation](trainers/verified_validation.py). Keep `validation_digest` and
   the plan-specific `checkpoint_inputs` separately.
2. **Freeze before outer evaluation.** Select on validation alone. Pin the package manifest
   hash, completed segment endpoint, validation-selected update and separate hashes of
   immutable `latest.pt` and `best.pt`. For the selected alarm model use
   [calibrate_snapshot](trainers/frozen_calibration.py) with `purpose="validation_frozen"`.
   Pin each policy file and binding to package, best checkpoint, update, validation inputs,
   split, direction and false-alert budget. Preserve disabled policies. For the linear
   references fit [Linear](trainers/native_linear.py) on training windows and save the
   coefficients with [freeze_linear](trainers/frozen_linear.py).
3. **Fix support.** Obtain both evaluation partitions with
   `prepare(root, Settings(), evaluation=True)`. Record this split digest and the content
   hash from [outer_manifest](pipeline/outer_manifest.py) with the required boundary checks.
   Use `verify_outer` separately for test and holdout with frozen training statistics.
   Construct [_OuterRows](trainers/outer_forecasts.py) with approved cohorts and visits. Pin
   ordered inputs, row counts, [outer_support_pin](trainers/outer_family.py) and the
   `FamilyDesign` digest before prediction.
4. **Predict once** with `purpose="outer_frozen"`. Preserve original order and every final
   partial batch, including singletons. Use batches of 32 for
   [predict_frozen_outer](trainers/frozen_outer_neural.py) with a policy anchor and
   [predict_frozen_points](trainers/frozen_outer_points.py) for matched iTransformer and LSTM
   (use `lstm_windows` for LSTM inference). Use
   [predict_frozen_outer_linear](trainers/frozen_outer_linear.py) with frozen coefficient and
   artifact pins in batches of 4,096 for global regression, persistence and test-only local
   regression. Keep each point digest separate from the joint forecast and alarm digest. Use
   [point_store](trainers/point_store.py) and [alarm_store](trainers/alarm_store.py) for
   separate processes and retain the file hashes independently.
5. **Report.** Use original window settings for both reporting populations, including when
   comparing LSTM outputs. Supply the design, both populations and the prediction pins to
   [verified_forecasts](trainers/verified_forecasts.py). Compare on common measured targets
   at 30, 60 and 120 minutes (within 120 seconds), pooling visits per participant. Missing
   endpoints affect only their own support. Reuse the same arrays with
   [score_outer_alarms](trainers/outer_alarms.py), frozen policies, joint digest and
   predefined groups and cadence.

## Separate analyses

[outer_sample](trainers/outer_chronos.py) selects up to 128 origins per participant within
cohort with all three targets. Pin the sample binding and protocol. Supply a verified offline
Chronos pipeline, revision, weights, source and runtime pins to
[freeze_chronos](trainers/chronos_receipt.py). Run histories of 512 and 6 five-minute slots
separately in the fixed sample order. Retain the final partial batch when using batches of
16. [chronos_comparison](trainers/chronos_comparison.py) uses the same indices from frozen
references.

Keep [trained ablations](trainers/ablation_report.py),
[stress tests](trainers/stress_reporting.py), [recent coverage](trainers/recent_reporting.py)
and [all-nine sensitivity](pipeline/dubosson_sensitivity.py) separate from primary selection
and testing.
