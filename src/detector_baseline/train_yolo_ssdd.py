from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description='Train and evaluate a YOLO11s detector on an SSDD-style YAML split.')
    parser.add_argument('--data', required=True, help='Ultralytics dataset YAML')
    parser.add_argument('--project', default='runs/sota_ssdd')
    parser.add_argument('--name', default='yolo11s_ssdd')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--test-name', default='yolo11s_ssdd_test')
    args = parser.parse_args()

    model = YOLO('yolo11s.yaml')
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        seed=args.seed,
        patience=15,
        cache=False,
        plots=True,
        amp=False,
        verbose=True,
    )
    best = Path(args.project) / args.name / 'weights' / 'best.pt'
    if not best.exists():
        raise FileNotFoundError(f'best checkpoint not found: {best}')
    metrics = YOLO(str(best)).val(
        data=args.data,
        split='test',
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.test_name,
        plots=True,
        verbose=True,
    )
    print(metrics.results_dict)


if __name__ == '__main__':
    main()
