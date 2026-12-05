from __future__ import annotations

import argparse
from pathlib import Path

DATA_PATH = Path("data/raw/sign_mnist_train.csv")
MODEL_PATH = Path("artifacts/svc_model.pkl")


def _train(dataset: Path, output: Path, classifier: str) -> None:
    from src.data.extract import build_feature_matrix
    from src.data.ingest import CsvDataset
    from src.data.split import stratified_split
    from src.model.train import train_and_save

    print(f"Loading dataset: {dataset}")
    X, y = build_feature_matrix(CsvDataset(dataset))
    X_train, _, _, y_train, _, _ = stratified_split(X, y)
    print(f"Training on {len(X_train)} samples…")
    train_and_save(X_train, y_train, output, classifier)


def _eval(dataset: Path, model: Path) -> None:
    from src.data.extract import build_feature_matrix
    from src.data.ingest import CsvDataset
    from src.data.split import stratified_split
    from src.inference.predict import load_model
    from src.model.evaluate import evaluate

    X, y = build_feature_matrix(CsvDataset(dataset))
    _, _, X_test, _, _, y_test = stratified_split(X, y)
    evaluate(load_model(model), X_test, y_test)


def _infer_csv(dataset: Path, model: Path, row: int) -> None:
    from src.inference.csv_source import CsvRowSource
    from src.inference.predict import load_model, predict_sign

    source = CsvRowSource(dataset, row_index=row)
    clf = load_model(model)
    label = predict_sign(clf, source)
    source.release()
    print(f"Row {row} — true: {source.label!r}  predicted: {label!r}")


def _infer_camera(model: Path, camera_index: int) -> None:
    import cv2

    from src.inference.camera import CameraSource
    from src.inference.overlay import draw_hand_overlay, draw_panels
    from src.inference.predict import load_model, predict_sign

    clf = load_model(model)
    source = CameraSource(camera_index=camera_index)
    print("Live camera inference — press Q to quit.")

    try:
        while True:
            label = predict_sign(clf, source)
            frame = source.last_frame
            if frame is None:
                break

            draw_hand_overlay(frame, source.last_bbox)
            draw_panels(frame, [("model input", source.last_crop)], f"-> {label}")

            cv2.putText(
                frame,
                label,
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                3,
            )
            cv2.imshow("PJM Translator — Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        source.release()
        cv2.destroyAllWindows()


def main() -> None:
    """CLI entrypoint for pjm-translator."""
    parser = argparse.ArgumentParser(
        description="PJM sign-language classifier — train, evaluate, or infer."
    )
    parser.add_argument(
        "mode",
        choices=["train", "eval", "infer"],
        help="Operation mode.",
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
        help="Inference source: 'csv' for a single row, 'camera' for live webcam (default: csv).",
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
    args = parser.parse_args()

    if args.mode == "train":
        _train(args.dataset, args.model, args.classifier)
    elif args.mode == "eval":
        _eval(args.dataset, args.model)
    elif args.mode == "infer":
        if args.source == "camera":
            _infer_camera(args.model, args.camera)
        else:
            _infer_csv(args.dataset, args.model, args.row)


if __name__ == "__main__":
    main()
