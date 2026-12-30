# Reproducibility record

The manuscript keeps the reproducibility checks in this file so the main methods and experiments section remains focused.

- Five seeds were used: 3407, 42, 123, 2026 and 827.
- VV and VH were averaged within each seed, then the five seeds were averaged.
- Candidate order, candidate confidence and the 0.05 refinement threshold were fixed.
- The main reference runs contain 247,712 selected candidate instances.
- Reference fallback counts were zero in the completed runs.
- Baseline replay had zero coordinate deviation from the cached result.
- Swap replay differed by at most 0.02147 AP50:95 points.
- The server CSV outputs and model metadata were copied to the local project before aggregation.

The repository excludes raw data and model checkpoints. Set `SAR_PROJECT_ROOT` to a directory containing the local `native9`, `profiles8` and `external_cache` exports before running the phase19 scripts.
