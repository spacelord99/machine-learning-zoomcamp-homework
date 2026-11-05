"""Reproduce training of the selected FORCE lithology model."""

import argparse
import json
import platform
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "bolgebrygg/Force-2020-Machine-Learning-competition/"
    "master/lithology_competition/data/train.zip"
)

FEATURES = ["GR", "RDEP", "RMED", "DTC", "CALI", "RHOB", "NPHI"]
TARGET = "FORCE_2020_LITHOFACIES_LITHOLOGY"
SEED = 42


def load_data():
    data_dir = PROJECT_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    archive_path = data_dir / "train.zip"

    if not archive_path.exists():
        print("Downloading FORCE training data...", flush=True)
        temporary_path = data_dir / "train.zip.part"
        urlretrieve(DATA_URL, temporary_path)
        temporary_path.replace(archive_path)
    else:
        print("Using existing data download.", flush=True)

    with ZipFile(archive_path) as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
            and not name.startswith("__MACOSX/")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in archive; found {csv_files}"
            )

        with archive.open(csv_files[0]) as source:
            data = pd.read_csv(source, sep=";")

    required = {"WELL", TARGET, *FEATURES}
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing data columns: {sorted(missing)}")

    if data["WELL"].isna().any() or data[TARGET].isna().any():
        raise ValueError("Well identifiers and targets must not be missing.")

    return data


def load_split(data):
    split_path = PROJECT_DIR / "well_split.csv"

    if not split_path.exists():
        raise FileNotFoundError(
            "well_split.csv is required. Use the allocation saved "
            "by the notebook to reproduce the original experiment."
        )

    split = pd.read_csv(split_path, dtype={"WELL": str})

    if not {"WELL", "partition"}.issubset(split.columns):
        raise ValueError("Split file needs WELL and partition columns.")

    if split[["WELL", "partition"]].isna().any().any():
        raise ValueError("Split file contains missing values.")

    if split["WELL"].duplicated().any():
        raise ValueError("Each well must appear exactly once in the split.")

    expected_partitions = {"training", "validation", "test"}
    if set(split["partition"]) != expected_partitions:
        raise ValueError(
            "Split must contain training, validation and test partitions."
        )

    if set(split["WELL"]) != set(data["WELL"]):
        raise ValueError("Split wells do not match the downloaded dataset.")

    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="artifacts/reproduced",
        help="Output folder, relative to the project unless absolute."
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data()
    split = load_split(data)

    training_wells = split.loc[
        split["partition"] == "training", "WELL"
    ]
    validation_wells = split.loc[
        split["partition"] == "validation", "WELL"
    ]

    training_data = data.loc[
        data["WELL"].isin(training_wells)
    ]

    # Keep the same validation label metadata as the notebook.
    validation_labels = sorted(
        int(code)
        for code in data.loc[
            data["WELL"].isin(validation_wells), TARGET
        ].unique()
    )

    print(
        f"Training on {len(training_wells)} wells and "
        f"{len(training_data):,} samples.",
        flush=True
    )

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median", add_indicator=True)
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=20,
                min_samples_leaf=20,
                max_features="sqrt",
                random_state=SEED,
                n_jobs=2
            )
        )
    ])

    model.fit(training_data[FEATURES], training_data[TARGET])

    bundle = {
        "pipeline": model,
        "features": FEATURES,
        "target": TARGET,
        "seed": SEED,
        "model_name": "RandomForestClassifier",
        "validation_labels": validation_labels,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version()
    }

    model_path = output_dir / "final_model.joblib"
    joblib.dump(bundle, model_path)

    metadata = {
        "training_wells": len(training_wells),
        "training_samples": len(training_data),
        "features": FEATURES,
        "target": TARGET,
        "seed": SEED,
        "parameters": model.named_steps["classifier"].get_params(),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "data_source": DATA_URL
    }

    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("Training complete.", flush=True)
    print(f"Saved model: {model_path}", flush=True)


if __name__ == "__main__":
    main()
