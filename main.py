from __future__ import annotations

import argparse
from pathlib import Path

DATA_PATH = Path("data/raw/sign_mnist_train.csv")
MODEL_PATH = Path("artifacts/svc_model.pkl")
DEBUG_DIR = Path("artifacts/debug")
BENCH_CSV = Path("artifacts/bench.csv")
SEGMENT_METHODS = ["none", "ycrcb", "hsv", "otsu", "hull", "hull+ycrcb"]


def _resolve_steps(model: Path, preprocess: str | None) -> list[str]:
    from src.vision.preprocess import load_steps, parse_steps

    # An explicit flag wins; otherwise replay what the model was trained with.
    return parse_steps(preprocess) if preprocess is not None else load_steps(model)


def _load_split(dataset: Path, part: str, steps: list[str]):
    from src.data.extract import build_feature_matrix
    from src.data.ingest import CsvDataset
    from src.data.split import stratified_split
    from src.vision.preprocess import apply_to_vectors, build_pipeline

    X, y = build_feature_matrix(CsvDataset(dataset))
    X_train, _, X_test, y_train, _, y_test = stratified_split(X, y)
    X_part, y_part = (X_train, y_train) if part == "train" else (X_test, y_test)
    if steps:
        X_part = apply_to_vectors(X_part, build_pipeline(steps))
    return X_part, y_part


def _train(
    dataset: Path, output: Path, classifier: str, preprocess: str | None
) -> None:
    from src.model.train import train_and_save
    from src.vision.preprocess import parse_steps, save_steps

    steps = parse_steps(preprocess)
    print(f"Loading dataset: {dataset}  (preprocess: {steps or 'none'})")
    X_train, y_train = _load_split(dataset, "train", steps)
    print(f"Training on {len(X_train)} samples…")
    train_and_save(X_train, y_train, output, classifier)
    save_steps(output, steps)


def _eval(dataset: Path, model: Path, preprocess: str | None) -> None:
    from src.inference.predict import load_model
    from src.model.evaluate import evaluate

    X_test, y_test = _load_split(dataset, "test", _resolve_steps(model, preprocess))
    evaluate(load_model(model), X_test, y_test)


def _bench(dataset: Path, model: Path, preprocess: str | None) -> None:
    from src.inference.predict import load_model
    from src.vision.bench import format_table, run_benchmark, write_csv
    from src.vision.preprocess import build_pipeline

    steps = _resolve_steps(model, preprocess)
    # Perturb clean images first, then preprocess — as a degraded live frame would.
    X_test, y_test = _load_split(dataset, "test", [])
    pipeline = build_pipeline(steps) if steps else None
    print(f"Benchmark: {model}  (preprocess: {steps or 'none'})")
    rows = run_benchmark(load_model(model), X_test, y_test, pipeline)
    print(format_table(rows))
    out = BENCH_CSV.with_name(f"bench_{model.stem}.csv")
    write_csv(rows, out)
    print(f"Saved {out}")


def _infer_csv(
    dataset: Path, model: Path, row: int, preprocess: str | None, debug: bool
) -> None:
    from src.inference.csv_source import CsvRowSource
    from src.inference.predict import load_model
    from src.vision.preprocess import apply_to_vectors, build_pipeline

    source = CsvRowSource(dataset, row_index=row)
    clf = load_model(model)
    vector = source.read_features()
    steps = _resolve_steps(model, preprocess)
    if steps:
        vector = apply_to_vectors(vector[None], build_pipeline(steps))[0]
    label = str(clf.predict(vector[None])[0])
    source.release()
    print(f"Row {row} — true: {source.label!r}  predicted: {label!r}")

    if debug:
        _debug_csv(clf, vector, row)


def _debug_csv(clf, vector, row: int) -> None:
    import cv2
    import numpy as np

    from src.vision.gradcam import explain, overlay_heatmap, supports_gradcam

    if not supports_gradcam(clf):
        print("Grad-CAM only for CNN (.keras) models — skipped.")
        return
    heatmap, top = explain(clf, vector)
    print("Top-3: " + ", ".join(f"{lbl} {p:.2%}" for lbl, p in top))
    gray = (vector.reshape(28, 28) * 255).astype(np.uint8)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    out = DEBUG_DIR / f"row_{row}_gradcam.png"
    cv2.imwrite(str(out), overlay_heatmap(gray, heatmap, size=280))
    print(f"Grad-CAM saved to {out}")


def _infer_camera(
    model: Path,
    camera_index: int,
    preprocess: str | None,
    segmentation: str,
    debug: bool,
) -> None:
    import cv2

    from src.inference.camera import CameraSource
    from src.inference.debug import format_top, save_snapshot
    from src.inference.overlay import draw_hand_overlay, draw_panels
    from src.inference.predict import load_model, predict_sign
    from src.vision.gradcam import explain, overlay_heatmap, supports_gradcam

    clf = load_model(model)
    steps = _resolve_steps(model, preprocess)
    source = CameraSource(
        camera_index=camera_index, preprocess=steps, segmentation=segmentation
    )
    show_cam = debug and supports_gradcam(clf)
    if debug and not show_cam:
        print("Grad-CAM only for CNN (.keras) models — panel disabled.")
    print(
        f"Live camera inference (preprocess: {steps or 'none'}, "
        f"segment: {segmentation}) — press Q to quit, S to save a snapshot."
    )

    try:
        while True:
            label = predict_sign(clf, source)
            frame = source.last_frame
            if frame is None:
                break
            raw_frame = frame.copy()

            crop = source.last_crop
            panels = [("model input", crop)]
            if debug:
                panels.append(("mask", source.last_mask))
            cam, top = None, []
            if show_cam:
                if crop is not None:
                    heatmap, top = explain(clf, crop.ravel() / 255.0)
                    cam = overlay_heatmap(crop, heatmap)
                panels.append(("grad-cam", cam))

            draw_hand_overlay(frame, source.last_bbox)
            draw_panels(frame, panels, footer=f"-> {label}")
            cv2.putText(
                frame, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3
            )
            if top:
                cv2.putText(
                    frame,
                    format_top(top),
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            cv2.imshow("PJM Translator — Q to quit", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                written = save_snapshot(
                    DEBUG_DIR,
                    {
                        "frame": raw_frame,
                        "window": frame,
                        "model_input": crop,
                        "mask": source.last_mask,
                        "gradcam": cam,
                    },
                )
                info = f" — {format_top(top)}" if top else ""
                print(f"Saved {len(written)} files to {DEBUG_DIR}{info}")
    finally:
        source.release()
        cv2.destroyAllWindows()


def main() -> None:
    """CLI entrypoint for pjm-translator."""
    parser = argparse.ArgumentParser(
        description="PJM sign-language classifier — train, evaluate, benchmark "
        "or infer."
    )
    parser.add_argument(
        "mode",
        choices=["train", "eval", "bench", "infer"],
        help="Operation mode. 'bench' measures accuracy under synthetic "
        "brightness/contrast/noise/blur degradations.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_PATH,
        help=f"Path to the CSV dataset (default: {DATA_PATH}).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Path to the model artifact (default: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--source",
        choices=["csv", "camera"],
        default="csv",
        help="Inference source: 'csv' for a single row, 'camera' for live "
        "webcam (default: csv).",
    )
    parser.add_argument(
        "--row",
        type=int,
        default=0,
        help="Row index for 'infer --source csv' (default: 0).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index for 'infer --source camera' (default: 0).",
    )
    parser.add_argument(
        "--classifier",
        choices=["svc", "rf", "cnn"],
        default="svc",
        help=(
            "Classifier to train: 'svc' (default), 'rf' (RandomForest), "
            "or 'cnn' (requires a .keras --model path)."
        ),
    )
    parser.add_argument(
        "--preprocess",
        default=None,
        metavar="STEPS",
        help="Comma-separated preprocessing steps: clahe, equalize, gamma, "
        "gaussian, median (e.g. 'clahe,median'). When training, the steps are "
        "stored next to the model and reused automatically by eval/bench/infer; "
        "pass '' to force none.",
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENT_METHODS,
        default="none",
        help="Hand/background segmentation for 'infer --source camera' "
        "(default: none).",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Show debug views: segmentation mask and Grad-CAM heatmap (CNN "
        "only) in the camera window; for CSV rows, save a Grad-CAM PNG to "
        f"{DEBUG_DIR} and print top-3 classes. In the camera window, S saves "
        "a snapshot of every view at any time.",
    )
    args = parser.parse_args()

    if args.mode == "train":
        _train(args.dataset, args.model, args.classifier, args.preprocess)
    elif args.mode == "eval":
        _eval(args.dataset, args.model, args.preprocess)
    elif args.mode == "bench":
        _bench(args.dataset, args.model, args.preprocess)
    elif args.mode == "infer":
        if args.source == "camera":
            _infer_camera(
                args.model, args.camera, args.preprocess, args.segment, args.debug
            )
        else:
            _infer_csv(args.dataset, args.model, args.row, args.preprocess, args.debug)


if __name__ == "__main__":
    main()
