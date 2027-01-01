# SSDD detector workflow diagnostic

The server transfer archive contains all 232 validation images and all 46 diagnostic images in the training directory. Every diagnostic image also occurs in validation. Four diagnostic images have byte-identical labelled copies under other training IDs. These scores document execution only. See the [file overlap audit](../papers/figures_journal/data/detector_split_overlap.json).

The server-side YOLO11s reference was trained from scratch on the fixed SSDD subset used for the detector comparison. The split contains 1,160 training images, 232 validation images and 46 diagnostic images with 172 test instances. Training used 50 epochs, 640-pixel inputs, batch size 16, one RTX 3080 Ti, PyTorch 2.5.1+cu121 and Ultralytics 8.4.189. The best validation checkpoint was evaluated once on the test split.

| Precision | Recall | AP50 | AP50:95 |
|---:|---:|---:|---:|
| 0.8557298302 | 0.7931665524 | 0.8765758859 | 0.4770183823 |

The reference is kept separate from frozen-candidate refinement because it generates proposals and confidences directly. Run it with `python src/detector_baseline/train_yolo_ssdd.py --data path/to/ssdd.yaml` in an Ultralytics environment.
