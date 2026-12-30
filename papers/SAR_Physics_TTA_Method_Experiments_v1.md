# Physics-Constrained Reference-Conditioned Test-Time Calibration for SAR Ship Box Refinement

## Abstract

Synthetic aperture radar ship localization is sensitive to the joint changes of chip amplitude and background denominator introduced by sensor and preprocessing pipelines. We present a physics-constrained reference-conditioned test-time calibration module for horizontal ship-box refinement. The module builds a disjoint scene reference from positive background blocks, applies the same reference-conditioned gain to the proposal chip and its local ring background, and evaluates a frozen eight-channel refiner on controlled counterfactual views. The final box is obtained by averaging the view predictions without target labels or gradient updates at deployment. Across five seeds and VV/VH inputs, the protocol is evaluated on OSSDD development partitions and two DSSDD proposal conditions. With candidate order and confidence fixed, the 25-view calibration changes AP50:95 from 22.528 to 23.636 on the external condition and from 23.767 to 25.041 on the rescaled condition. A crossed intervention gives a positive amplitude–denominator interaction contrast of 0.548 AP50:95 points. View-count and zero-initialized residual ablations separate the reference-conditioned calibration from auxiliary refinements. The implementation, generated figures and result tables are released at https://github.com/ZJ-Song-Lab/sar-physics-tta.

## 1. Introduction

Synthetic aperture radar provides ship observations under cloud, haze and illumination changes. Ship targets occupy few pixels, while sea clutter, local background variation and preprocessing quantization can change the apparent contrast around a candidate box. A localization head can therefore receive a different numerical input even when the upstream candidate and the physical target remain unchanged.

Most recent SAR detection studies improve the detector backbone, feature aggregation or prediction head. Large benchmarks such as [SARDet-100K](https://github.com/zcablii/sardet_100k) and rotated detection benchmarks such as [RSAR](https://github.com/zhasion/rsar) make these improvements measurable at detector level. The processing path before the localization head receives less direct analysis. In particular, the proposal amplitude and the background denominator can be quantized or rescaled together, creating a coupled intervention that is difficult to isolate with ordinary augmentation.

This work studies a narrower mechanism. For a fixed upstream candidate, can a disjoint scene reference provide a stable denominator for a physically interpretable gain transformation? Can controlled gain counterfactuals improve horizontal-box localization while keeping the refiner frozen at deployment? The experiments answer these questions with source fitting data, OSSDD development partitions and DSSDD proposal conditions. The protocol keeps candidate order, confidence and thresholding unchanged, so the measured changes come from box refinement.

The contributions are as follows.

1. We formalize a coupled amplitude–reference-denominator intervention for SAR ship-box refinement.
2. We construct a disjoint scene reference and a counterfactual gain ensemble that operates without target labels or deployment-time gradient updates.
3. We provide a five-seed VV/VH protocol with radiometric controls, view-count ablations, quantization crossing and zero-initialized residual controls.
4. We release the implementation, generated figures, result tables and run instructions.

The experimental object in this manuscript is frozen-candidate horizontal-box refinement. The complete detector and the refinement module are kept conceptually separate so that calibration effects can be inspected directly.

## 2. Related work

Recent SAR detection work has explored large-scale pretraining and stronger detector architectures. SARDet-100K provides a large ship-detection corpus and MSFA pretraining recipes. RSAR focuses on restricted-state angle resolution and rotated SAR detection. SFS-Conv studies space–frequency selection for SAR object detection through its [CVPR 2024 implementation](https://github.com/like413/SFS-Conv). These methods provide relevant detector-level baselines for a later end-to-end comparison.

The present method addresses a different stage of the pipeline. It treats the candidate chip, local background and disjoint scene reference as the objects of intervention. Test-time calibration is evaluated with a frozen localization refiner, which allows the effect of the input transformation to be separated from changes in detector training. The resulting analysis complements detector-level comparisons and uses the same AP50, AP75 and AP50:95 definitions in all reported tables.

## 3. Method

### 3.1 Problem formulation

The upstream detector produces a candidate box \(d_i=(x_{1i},y_{1i},x_{2i},y_{2i},s_i)\) for a ship proposal. Coordinates are expressed in a \(64\times64\) proposal coordinate system and \(s_i\) is the detector confidence. A \(32\times32\) chip is sampled along the proposal geometry from the two available SAR amplitude channels. The refiner predicts a continuous box \(\hat b_i\) while keeping the upstream candidate order and confidence fixed.

The central difficulty is that the chip amplitude and the background used to normalize it change together across sensors and preprocessing pipelines. A useful transformation should therefore remove a common radiometric factor while retaining local scattering contrast. We use a frozen refiner \(f_{\theta_s}\) for seed \(s\) and perform reference calibration at inference time without reading target labels.

![Figure 1. Overall calibration architecture](figures/fig1_overall_architecture.png)

**Figure 1.** Overall architecture. The grey and orange modules remain frozen at deployment. Green modules construct local and scene references. Blue counterfactual views are passed through the same refiner and averaged at the box level.

### 3.2 Local background and disjoint scene reference

Let \(p_i^{(c)}(u,v)\) be the stored log-amplitude value for polarization \(c\in\{\mathrm{VV},\mathrm{VH}\}\). The amplitude used by the radiometric operations is

\[
\ell_i^{(c)}(u,v)=\max\big(p_i^{(c)}(u,v)+4.5,0\big),\qquad
A_i^{(c)}(u,v)=\exp\big(\ell_i^{(c)}(u,v)\big)-1.
\]

For each proposal, a ring mask \(R(d_i)\) is generated from the proposal geometry. The valid mask \(V_i\) excludes pixels outside the source image. The local background amplitude is the channel-wise median

\[
b_i^{(c)}=\operatorname{median}\{A_i^{(c)}(u,v):(u,v)\in R(d_i)\cap V_i\}.
\]

The scene reference is computed from positive reference blocks \(r_j\in\mathbb R^2\) that are stored separately from the candidate chip. A block is eligible when it is outside the proposal support by the fixed margin used in the implementation. If \(m_j\) is the block centre and \(m_i\) is the proposal centre, the eligibility test is

\[
\left(|m_j-m_i|\geq w_i+4.25\right)\ \text{on at least one axis},
\]

where \(w_i=(x_{2i}-x_{1i},y_{2i}-y_{1i})\). Blocks with non-positive reference amplitudes are removed. The reference denominator is the channel-wise median over the remaining blocks

\[
g_i^{(c)}=\operatorname{median}_{j\in\mathcal O(d_i)}r_j^{(c)}.
\]

This construction avoids using a block that overlaps the target proposal. In the completed runs, the fallback to all positive blocks was zero for every evaluated proposal.

### 3.3 Radiometric counterfactual view generation

Each training seed has an anchor \(a_s\in\mathbb R^2\), obtained from the component-wise median background of the fitting data. For a reference-gain centre \(q\) and a perturbation \(z\), the counterfactual denominator is

\[
d_{i,q,z}^{(c)}=g_i^{(c)}\exp(q+z).
\]

The corresponding multiplicative gain is

\[
\gamma_{i,q,z}^{(c)}=\frac{a_s^{(c)}}{d_{i,q,z}^{(c)}+\epsilon},
\]

with \(\epsilon\) used only for numerical stability. The candidate and background amplitudes are transformed by the same gain

\[
\widetilde A_{i,q,z}^{(c)}=A_i^{(c)}\gamma_{i,q,z}^{(c)},\qquad
\widetilde b_{i,q,z}^{(c)}=b_i^{(c)}\gamma_{i,q,z}^{(c)}.
\]

The log representation used by the refiner is

\[
\widetilde x_{i,q,z}^{(c)}=\log\big(1+\widetilde A_{i,q,z}^{(c)}\big),\qquad
\widetilde \beta_{i,q,z}^{(c)}=\log\big(1+\widetilde b_{i,q,z}^{(c)}\big).
\]

We then form the eight-channel input used by the localization head. Define

\[
\Delta_{i,q,z}^{(c)}=\operatorname{clip}
\left(\widetilde x_{i,q,z}^{(c)}-\widetilde \beta_{i,q,z}^{(c)},-3,5\right),
\]

\[
u_{i,q,z}^{(c)}=\operatorname{clip}
\left(\frac{\Delta_{i,q,z}^{(c)}-0.12}{2},0,1\right).
\]

The encoded tensor is

\[
\Phi_{i,q,z}=V_i\odot\left[
\widetilde x-4.5,\ \Delta,\ \min_c u^{(c)},\ \max_c u^{(c)},\ u
\right].
\]

The first two terms retain the two polarization amplitudes. The next two terms describe their background-relative deviations. The last three terms retain the range and the channel-wise bounded response. This representation uses the same transformation for the candidate and its reference background.

![Figure 2. Radiometric transform and eight-channel input](figures/fig2_physics_encoding.png)

**Figure 2.** The radiometric path and the eight-channel tensor used by the localization head.

![Figure 3. SAR physical reference geometry](figures/fig3_sar_physics_geometry.png)

**Figure 3.** SAR geometry of the local ring and disjoint scene reference. The green reference blocks are selected outside the proposal support before the channel-wise median is computed.

### 3.4 Frozen localization refiner

The frozen refiner is an axial convolutional network. Its trunk contains an \(8\rightarrow24\) convolution, a stride-two \(24\rightarrow64\) convolution, two residual blocks and a \(64\rightarrow16\) projection. Mean and maximum pooling are applied along each spatial axis. The resulting four \(16\times16\) maps are flattened and concatenated with proposal geometry. A multilayer perceptron with widths \(1027\rightarrow192\rightarrow96\rightarrow4\) predicts two relative centres and two relative radii.

For output vector \(o_i\), the relative parameterization is

\[
c_i=0.5+0.45\tanh(o_i^{(c)}),
\]

\[
r_i=0.5\exp\left(\operatorname{clip}(0.4o_i^{(r)},-1.75,1.5)\right),
\]

\[
\widehat b_i^{\mathrm{rel}}=(c_i-r_i,c_i+r_i).
\]

The relative box is mapped back to the \(64\times64\) proposal coordinates using \(d_i\) and clipped to the valid image range. The network is trained only on the source fitting data. Test-time calibration changes \(\Phi\) and leaves \(f_{\theta_s}\) frozen.

During source training, each proposal is paired with a continuous gain-corrected view. Let \(y_i\) be the target box in proposal coordinates and let \(r_i\) and \(r_i'\) be the two predicted relative boxes. The training objective is

\[
\mathcal L=\mathcal L_{\mathrm{box}}(r_i,y_i)+
0.25\,\operatorname{SmoothL1}_{0.05}(r_i,r_i'),
\]

where the first term is the localization loss used by the refiner and the second term enforces consistency between the original and continuously gain-corrected views. The network is optimized for 24 epochs with AdamW, learning rate \(2\times10^{-3}\), weight decay \(10^{-3}\), batch size 256 and cosine annealing to \(1.5\times10^{-4}\). The five seed models are trained independently and remain frozen during all test-time experiments.

### 3.5 Reference-conditioned ensemble

The main configuration uses

\[
\mathcal C=\{-0.4,-0.2,0,0.2,0.4\},\qquad
\mathcal Z=\{-0.8,-0.4,0,0.4,0.8\}.
\]

For each proposal, the refiner produces \(25\) boxes

\[
\widehat b_{i,q,z}=f_{\theta_s}(\Phi_{i,q,z},d_i).
\]

The final calibrated prediction is their arithmetic mean

\[
\widehat b_i^{\mathrm{TTA}}=
\frac{1}{|\mathcal C||\mathcal Z|}
\sum_{q\in\mathcal C}\sum_{z\in\mathcal Z}
\widehat b_{i,q,z}.
\]

The gain perturbations are counterfactual views rather than learned target-specific parameters. The method therefore requires no target annotation and no gradient update at deployment. The additional computation is \(25\) forward evaluations per proposal in the main configuration. Because the denominator depends on (q+z), these evaluations correspond to (13) distinct nominal shifts with repeated values retained for the symmetric ensemble.

For analysis, we also evaluate the single centre view, the median ensemble, a minimum-dispersion centre, and a selected centre view. These variants are diagnostic controls and are not used to define the main method.

### 3.6 Optional zero-initialized residual heads

Two residual heads were implemented as controlled extensions. The first computes four gain-invariant VV/VH statistics from the scene-normalized chip and predicts a bounded box residual. The second extracts four proposal-side sequences from the left, right, top and bottom strips and processes them with a shared bidirectional GRU. Both heads are zero-initialized, so their initial output is exactly the frozen reference baseline. Their maximum relative correction is bounded by \(0.08\). They are reported as ablations of physical feature refinement and boundary sequence refinement.

## 4. Experiments

### 4.1 Data and evaluation protocol

The source fitting data contain the `cal`, `holdout` and `fresh` partitions of OSSDD, totaling 790 images. The development partitions contain 297 images in `new` and 600 images in `blind`. The external DSSDD evaluation contains 380 images and 1,203 horizontal ship boxes. `rescaled` uses the same 380 DSSDD images with a second fixed upstream proposal source. It is treated as a proposal-preprocessing condition rather than a second independent image set.
Detector-level baselines are kept separate from these frozen-candidate refinement scores because their candidate generation, training labels and evaluation protocol differ.

All experiments use five fixed seeds (\{3407,42,123,2026,827\}). VV and VH are averaged within each seed, followed by averaging over seeds. Candidate order, candidate confidence and the (0.05) refinement threshold remain fixed. The primary metrics are AP50, AP75 and AP50:95 for continuous box coordinates. The scorer also checks valid box bounds and confidence preservation. The completed reference runs contain 247,712 selected candidate instances and zero reference fallbacks. During calibration inference, no evaluation label is read.

![Figure 4. Concrete SAR intermediate process](figures/fig4_sar_intermediate_process.png)

**Figure 4.** Intermediate process on DSSDD scene 000054. The final three panels use illustrative common gains 0.7, 1.0 and 1.4 to visualize the same transformation family. They are visual aids and are not additional score runs.

### 4.2 Baseline and radiometric controls

Table 1 reports the completed frozen-candidate comparison. Each entry is the mean over VV and VH and the five seeds. The two numbers in each cell are AP75 and AP50:95.

**Table 1. Frozen-candidate radiometric controls.**

| Method | OSSDD new | OSSDD blind | DSSDD external | DSSDD rescaled |
|---|---:|---:|---:|---:|
| Upstream candidate | 16.40 / 26.92 | 6.11 / 18.64 | 2.69 / 9.10 | 5.22 / 13.98 |
| Source-input refiner | 64.64 / 58.21 | 40.28 / 44.05 | 0.01 / 0.94 | 0.11 / 1.05 |
| Independent gain augmentation | 63.17 / 56.70 | 34.64 / 40.47 | 3.64 / 16.54 | 4.67 / 18.36 |
| Scene reference | 54.75 / 52.20 | 25.84 / 34.32 | 5.45 / 21.67 | 6.66 / 22.93 |
| Uniform reference ensemble | 53.48 / 51.87 | 25.28 / 33.81 | 5.08 / 21.79 | 6.09 / 23.00 |
| Consistency control | 58.74 / 55.04 | 32.70 / 39.80 | 5.32 / 21.58 | 6.18 / 22.66 |
| Continuous-gain `nobin` | **59.95 / 55.60** | **32.68 / 39.59** | **5.26 / 21.89** | **6.11 / 23.20** |

The table separates three effects. Source-input refinement has high in-domain localization accuracy but does not transfer to DSSDD. The DSSDD results of the scene and uniform reference controls are consistent with improved candidate–background alignment before refinement. The `nobin` control is used as the frozen network for the test-time reference experiment because it retains the continuous gain path without an additional integerization step.

### 4.3 Reference-conditioned test-time calibration

Table 2 compares the five inference rules over the ten seed-polarization pairs in each split. The baseline is the centre view (q=0,z=0). `Mean` is the proposed (25)-view ensemble. `Median`, `MinVar` and `Center` are diagnostic alternatives.

**Table 2. Reference-conditioned inference rules.**

| Split | Rule | AP50 | AP75 | AP50:95 |
|---|---|---:|---:|---:|
| new | Baseline (q=0,z=0) | 93.14 | 56.50 | 53.37 |
| new | Mean | 93.02 | 53.26 | 52.14 |
| new | Median | 92.88 | 56.12 | 53.26 |
| new | MinVar | 92.34 | 53.07 | 51.84 |
| new | Center-select | 91.67 | 51.29 | 50.45 |
| blind | Baseline (q=0,z=0) | 73.13 | 24.24 | 32.46 |
| blind | Mean | 72.15 | 22.92 | 31.64 |
| blind | Median | 73.64 | 25.05 | 32.72 |
| blind | MinVar | 69.78 | 23.85 | 30.47 |
| blind | Center-select | 67.23 | 21.55 | 28.66 |
| external | Baseline (q=0,z=0) | 69.35 | 5.64 | 22.53 |
| external | Mean | **70.78** | **6.67** | **23.64** |
| external | Median | 69.29 | 5.86 | 22.54 |
| external | MinVar | 70.14 | 6.47 | 22.95 |
| external | Center-select | 68.55 | 5.30 | 21.76 |
| rescaled | Baseline (q=0,z=0) | 71.44 | 6.60 | 23.77 |
| rescaled | Mean | **72.95** | **7.97** | **25.04** |
| rescaled | Median | 71.39 | 6.89 | 23.90 |
| rescaled | MinVar | 72.22 | 7.66 | 24.39 |
| rescaled | Center-select | 70.36 | 6.14 | 22.88 |

The mean ensemble improves both DSSDD proposal conditions. The external improvements appear in AP50, AP75 and AP50:95 together, which is consistent with a change in continuous localization while confidence and candidate order remain fixed. The median rule is more conservative on the two OSSDD development splits and remains close to the single-view baseline on DSSDD. The paired mean-minus-centre changes on `external` are +1.430 AP50, +1.035 AP75 and +1.108 AP50:95. The corresponding changes on `rescaled` are +1.505, +1.368 and +1.274 points. A percentile bootstrap over the ten seed-polarization pairs gives 95% intervals of [0.251, 1.986] for the external AP50:95 change and [0.476, 2.086] for the rescaled AP50:95 change. These intervals quantify variation across the evaluated protocol pairs and do not treat repeated image evaluations as independent scenes.

### 4.4 View-count and perturbation-range ablation

We evaluate four configurations with the same frozen network and reference blocks. `single` uses one view. `z3` uses three perturbations at the centre reference. `cz3` uses nine views with three centres and three perturbations. `cz5` is the full \(5\times5\) configuration.

The experiment is executed with the same five seeds, two polarizations and four splits. The resulting table is generated from `tta/ablate.csv` after the server run. It reports AP50, AP75, AP50:95 and the number of forward views per proposal.

| Split | Configuration | Centres | Perturbations | Views | AP50 | AP75 | AP50:95 |
|---|---|---:|---:|---:|---:|---:|---:|
| new | single | 1 | 1 | 1 | 93.138 | 56.498 | 53.369 |
| new | z3 | 1 | 3 | 3 | 93.372 | 57.577 | 53.986 |
| new | cz3 | 3 | 3 | 9 | 93.324 | 57.259 | 53.895 |
| new | cz5 | 5 | 5 | 25 | 93.016 | 53.256 | 52.144 |
| blind | single | 1 | 1 | 1 | 73.128 | 24.238 | 32.464 |
| blind | z3 | 1 | 3 | 3 | 72.260 | 23.110 | 31.614 |
| blind | cz3 | 3 | 3 | 9 | 72.200 | 23.221 | 31.644 |
| blind | cz5 | 5 | 5 | 25 | 72.153 | 22.916 | 31.639 |
| external | single | 1 | 1 | 1 | 69.349 | 5.637 | 22.528 |
| external | z3 | 1 | 3 | 3 | 70.705 | 6.125 | 23.347 |
| external | cz3 | 3 | 3 | 9 | 70.679 | 6.238 | 23.433 |
| external | cz5 | 5 | 5 | 25 | 70.779 | 6.672 | 23.636 |
| rescaled | single | 1 | 1 | 1 | 71.443 | 6.597 | 23.767 |
| rescaled | z3 | 1 | 3 | 3 | 72.834 | 7.018 | 24.675 |
| rescaled | cz3 | 3 | 3 | 9 | 72.822 | 7.118 | 24.744 |
| rescaled | cz5 | 5 | 5 | 25 | 72.948 | 7.965 | 25.041 |

This ablation shows a domain-dependent trade-off. Three-view and nine-view ensembles already recover most of the external improvement, while the full \(5\times5\) ensemble gives the largest DSSDD values. The 25-view configuration is therefore retained for the external calibration analysis, and the view-count table makes the additional inference cost explicit.

![Figure 5. View-count ablation](figures/fig5_view_count_ablation.png)

**Figure 5.** Server-side view-count ablation over five seeds and two polarizations.

![Figure 6. Centre view and 25-view calibration](figures/fig6_baseline_vs_tta.png)

**Figure 6.** Centre-view baseline and 25-view mean on all four evaluation partitions.

### 4.5 Physical and boundary residual ablations

The residual heads are evaluated against the same centre-view baseline. Their zero initialization makes the comparison interpretable because the added branch starts from the baseline function.

The physical residual changes AP50:95 by (+0.137) on `new`, (+0.207) on `blind`, (-0.024) on `external` and (+0.004) on `rescaled`. The boundary sequence residual changes the same metric by (-0.079), (+0.414), (+0.113) and (+0.096), respectively. The boundary branch is therefore useful for analysing side-specific localization on `blind`, while the reference-conditioned ensemble remains the central cross-preprocessing experiment.

| Split | Physical residual ΔAP50 | ΔAP75 | ΔAP50:95 | Boundary residual ΔAP50 | ΔAP75 | ΔAP50:95 |
|---|---:|---:|---:|---:|---:|---:|
| new | -0.080 | +0.300 | +0.137 | -0.105 | -0.192 | -0.079 |
| blind | +0.083 | +0.501 | +0.207 | +0.664 | +0.605 | +0.414 |
| external | -0.079 | -0.014 | -0.024 | +0.603 | -0.233 | +0.113 |
| rescaled | -0.173 | +0.185 | +0.004 | +0.620 | -0.350 | +0.096 |

All deltas are paired against the single-view baseline and are averaged over the same five seeds and two polarizations.

### 4.6 Quantization and sensor-intervention analysis

The input precision analysis uses the same raw DSSDD images, fixed candidates and five seeds. The original 8-bit path, a floating-point path and a pre-normalization 8-bit path are evaluated with the same frozen refiner. For the original candidate source, AP50:95 is 21.587 for the original 8-bit path, 19.495 for the floating-point path and 18.918 for the pre-normalization 8-bit path. The adjusted candidate source gives 22.662, 20.695 and 20.098.

The crossed intervention table replaces the pixel amplitude and the background denominator independently. With both paths floating, the original candidate source reaches 19.495 AP50:95. Quantizing only the pixels gives 20.407, quantizing only the denominator gives 20.124, and quantizing both gives 21.583. The interaction contrast is (+0.548) points. The same interaction remains positive for the continuous-gain control and the pre-grid control. This result motivates treating amplitude representation and reference denominator as a coupled part of SAR localization preprocessing.

![Figure 7. Mechanism and residual analysis](figures/fig7_mechanism_ablation.png)

**Figure 7.** Quantization interaction and residual-head changes. The residual panel reports paired changes from the centre-view baseline.

![Figure 8. Paired effects and stability](figures/fig8_paired_effects_stability.png)

**Figure 8.** Paired AP50:95 changes across ten seed-polarization pairs and mean counterfactual-view dispersion. Boxplot whiskers use the default 1.5-IQR rule.


### 4.7 Detector-level reference experiment

To place the frozen-candidate study beside a complete detection pipeline, we trained a YOLO11s detector from scratch on a fixed SSDD subset. The split contains 1,160 training images, 232 validation images and 46 held-out test images with 172 ship instances in the test set. Training used 50 epochs, 640-pixel inputs, batch size 16, one NVIDIA RTX 3080 Ti and the Ultralytics 8.4.189 implementation. The detector has 9.41 million parameters and was evaluated once on the held-out test split after selecting the best validation checkpoint. All table entries are percentage points.

| Detector reference | Precision | Recall | AP50 | AP50:95 |
|---|---:|---:|---:|---:|
| YOLO11s, scratch training | 85.57 | 79.32 | 87.66 | 47.70 |

This run is a detector-level reference for the end-to-end pipeline. It is reported separately from Tables 1–2 because the frozen-candidate experiments keep proposal order and confidence fixed, whereas YOLO11s generates proposals and scores directly from the image. Published detector results from SARDet-100K, RSAR and SFS-Conv are retained as literature references until their official splits and evaluation protocols are reproduced under the same data definition.

![Figure 9. Detector reference training and test process](figures/fig9_detector_reference.png)

**Figure 9.** Server-side YOLO11s reference experiment. The panels show the 50-epoch training curves, the held-out SSDD test precision–recall curve, the test confusion matrix and predicted ship boxes on test images. The detector metrics in the table are computed from the same held-out test run.
