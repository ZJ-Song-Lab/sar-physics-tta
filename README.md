# Physics-Constrained Reference-Conditioned Calibration for SAR Ship Box Refinement

The current [CAS double-column manuscript and abstract](papers/elsevier_isprs/main.pdf) and [LaTeX source](papers/elsevier_isprs/main.tex) accompany this implementation of reference-conditioned SAR ship box refinement.

## Abstract

Synthetic aperture radar ship localization is sensitive to the joint changes of chip amplitude and background denominator introduced by sensor and preprocessing pipelines. We present a physics-constrained reference-conditioned test-time calibration module for horizontal ship-box refinement. A disjoint scene reference supplies a denominator for a common gain applied to both the proposal chip and its local ring background. A frozen eight-channel refiner evaluates controlled counterfactual views and averages the resulting boxes without target labels or gradient updates at deployment. Across five seeds and two proposal streams, the 25-view calibration changes AP50:95 from 22.528 to 23.636 on the DSSDD external condition and from 23.767 to 25.041 on the rescaled condition. The two DSSDD conditions share the same 380 images. On the two OSSDD development partitions the changes are −1.225 and −0.825 points. The overlapping SSDD detector subset is used only for a workflow diagnostic.

## Repository layout

- `src/pilot/phase19` contains the calibration, ablation and evaluation scripts.
- `src/pilot/phase15` and `src/pilot/phase13` contain the minimal frozen-refiner dependencies.
- `src/detector_baseline/train_yolo_ssdd.py` contains the detector-level reference training and test command.
- The [current manuscript](papers/elsevier_isprs/main.pdf) contains three method figures, sixteen experimental figures and three appendix diagnostics. See the [Chinese figure atlas](papers/figures_journal/SAR_figure_atlas_ZH.pdf) or [figure sources](papers/figures_journal/README.md).
- `results` contains the small CSV summaries used by the tables and plots.
- `REPRODUCIBILITY.md` contains the reproducibility checks moved out of the manuscript.

## Quick start

Create an environment with `requirements.txt`, place the exported project data under a project root, set `SAR_PROJECT_ROOT`, then run from `src/pilot/phase19`.

```powershell
$env:SAR_PROJECT_ROOT = 'D:\SAR-project-root'
python tta_ablate.py
```

For the detector reference, install Ultralytics and run:

```powershell
python src/detector_baseline/train_yolo_ssdd.py --data path/to/ssdd.yaml
```

Raw datasets, checkpoints and large tensor caches are deliberately excluded. Frozen-candidate results and detector-level results use separate protocols. The detector reference is recorded in `results/detector_ssdd_protocol.md`.

## Journal positioning

The manuscript is formatted for the Elsevier CAS double-column template and targeted to [ISPRS Journal of Photogrammetry and Remote Sensing](https://www.sciencedirect.com/journal/isprs-journal-of-photogrammetry-and-remote-sensing). Its scope includes SAR geometric and semantic information extraction and machine/deep learning for Earth observation. [Pattern Recognition](https://www.sciencedirect.com/journal/pattern-recognition) is a backup venue.

