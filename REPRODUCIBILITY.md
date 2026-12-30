# Reproducibility guide

This directory contains the scripts for the physics-constrained, reference-conditioned test-time calibration experiments. The reported study evaluates frozen-candidate horizontal-box refinement. Complete ship detector training and evaluation follow a separate protocol.

## Environment

- Windows or Linux with Python 3.10+.
- PyTorch 2.5.1 with CUDA 12.1 was used for the recorded training runs.
- The scripts also run on CPU for scoring and inspection, with substantially lower throughput.
- Keep one output directory per configuration. Do not run two processes that write the same output directory.

## Data layout

Set `SAR_DATA_ROOT` to the parent directory that contains the local OSSDD and DSSDD folders. The default local data root used during development was `D:\SAR datasetS`.

The input preparation script is `build_refs.py`. It creates the disjoint reference-block cache used by the calibration scripts. Existing verified caches can be reused when their input hash and configuration match the run.

For complete-detector reruns, use the split files distributed with each dataset. For the frozen-candidate experiments, the proposal conditions and partition names are retained in the generated CSV files. Do not merge rows from different partitions or count the two polarization channels as additional images.

## Re-run the verified tables

From this directory, run:

```powershell
python -B score19.py --require-all --workers 2
python -B diagnose.py
python -B statistics19.py
python -B effects.py
python -B figure.py
```

`score19.py` validates the input, scripts and prediction cache before scoring. Use `--force` only when the cache is intentionally being regenerated.

## Re-train from existing inputs

The following sequence is the recorded order for a clean output directory. `monitor.py` only reports device status.

```powershell
python -B -u monitor.py augment
python -B -u observe.py reference scene low blend
python -B -u monitor.py train
python -B -u monitor.py counterfactual
python -B -u monitor.py probe
python -B -u monitor.py extract
python -B -u monitor.py sensor
python -B -u monitor.py repeat
python -B -u monitor.py lattice
```

Training checkpoints are written below `runs`. For a CPU-only rerun, use the scoring scripts after a checkpoint has been produced. `compact.py` can reduce peak memory when generating the first seed's predictions.

## Generate predictions and analyses

```powershell
python -B -u evaluate.py
python -B -u precision.py
python -B -u precision_cross.py
python -B -u cross_device.py
python -B -u swap.py
```

The primary summary files are `all_scores.csv`, `averages.csv`, `comparisons.csv`, `tta/ablate.csv`, `phys/residual_scores.csv`, `edge/scores.csv` and `latest_review.csv`. The figure generator is under `make_paper_figures.py` in the same phase directory.

## Reproducibility checks

Each result row should retain the training seed, proposal condition, polarization setting, intervention name and output path. Verify that the candidate order and confidence are unchanged between the baseline and calibrated predictions. Verify that the scene reference is disjoint from the candidate support. Record whether a run used continuous or quantized gain, because these are separate interventions.

Before publishing a table, check that:

1. all expected seeds and partitions are present;
2. no fallback reference path was used unless explicitly reported;
3. the metric script and IoU thresholds match the manuscript;
4. generated figures read their values from CSV summaries rather than hand-entered numbers;
5. checkpoints and large prediction caches are excluded from the source-only GitHub release.

The archived result files are evidence for the frozen-candidate study. Detector-level comparisons on HRSID, SSDD, SARDet-100K or RSAR require their own official data protocol and should be reported in a separate table.

## Detector-level reference archive

The YOLO11s SSDD reference used 1,160 training images, 232 validation images and 46 held-out test images with 172 test instances. It was trained for 50 epochs at 640 pixels with batch size 16 on one RTX 3080 Ti. The held-out test metrics were precision 0.8557298302, recall 0.7931665524, AP50 0.8765758859 and AP50:95 0.4770183823. The local archive keeps the training curves, test curves, confusion matrix and prediction mosaics under `server_sota`.
