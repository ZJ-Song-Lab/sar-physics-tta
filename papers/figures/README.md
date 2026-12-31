# Elsevier figure manifest

The `figures_v2` set contains 14 white-background, 400-dpi figures. The three method figures use real DSSDD SAR scenes for the proposal and reference overlays. The experiment figures use the recorded CSV summaries and server-side YOLO11s outputs.

| File | Role |
|---|---|
| method_architecture_v2.png | Five-stage method overview with scene, reference bank, gain lattice, frozen refiner and output aggregation |
| method_physics_encoding_v2.png | VV/VH amplitude, radiometric decode, gain and eight-channel tensor |
| method_geometry_v2.png | Proposal support, local ring, disjoint block eligibility and coordinate geometry |
| exp_dataset_protocol_v2.png | Dataset partitions and fixed evaluation controls |
| exp_intermediate_pipeline_v2.png | Real DSSDD scene, proposal chip, references, polarizations and gain views |
| exp_radiometric_controls_v2.png | Frozen-candidate external/rescaled controls |
| exp_tta_scores_v2.png | Baseline versus reference-conditioned scores |
| exp_view_count_v2.png | View-count response across partitions |
| exp_quantization_v2.png | Crossed amplitude-denominator quantization intervention |
| exp_residual_v2.png | Physical and boundary residual ablations |
| exp_detector_training_v2.png | Server YOLO11s training curves |
| exp_detector_test_v2.png | Held-out test PR curve, confusion matrix and predictions |
| exp_integrity_audit_v2.png | Invalid/fallback checks and paired split effects |
| exp_inference_cost_v2.png | Relative inference cost by view count |
