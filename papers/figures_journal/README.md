# Figure sources and checks

The [English manuscript](../elsevier_isprs/main.pdf) and [Chinese atlas](SAR_figure_atlas_ZH.pdf) follow the same order. The entries in [figure_index.json](figure_index.json) map the 22 panels to source records and notes. Final figures use measured data, stored imagery and vector graphics. Generated layout studies supply no measurements or synthetic examples.

Run the following commands from the repository root with the listed Python requirements and Times New Roman installed. Chinese labels require SimSun and SimHei.

    python -B src/pilot/phase19/journal_stats.py
    python -B src/pilot/phase19/journal_zh.py stats

These two commands use the included score CSV files to render figures 9–19 without network access or model weights. The method and case figures also require the DSSDD TIFFs under SAR_DATA_ROOT, cached phase15 proposals and statistics, phase19 reference blocks and the trained nobin checkpoint for seed 3407.

    python -B src/pilot/phase19/journal_case.py
    python -B src/pilot/phase19/journal_method.py

For figures 20–22 the original server_sota archive and ssdd_detector_subset.zip are required at the repository root. Replay uses Ultralytics 8.4.189 on CPU. The input files, checkpoints and tensor caches are excluded from this repository.

    python -B src/pilot/phase19/journal_detector.py --replay
    python -B src/pilot/phase19/journal_zh.py detector
    python -B src/pilot/phase19/journal_atlas.py
    python -B src/pilot/phase19/journal_verify.py

The atlas uses Windows system fonts. The verifier checks PDF and PNG dimensions, label fonts, directions, caption order and the compiled document. The original CSV exports in results/ are retained for earlier analyses.
