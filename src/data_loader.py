from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen
import shutil
import zipfile

import pandas as pd


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DATA_DIR / "student.zip"
EXTRACT_DIR = RAW_DATA_DIR / "student_data"


def download_dataset(url: str = DATA_URL, destination: Path = ZIP_PATH) -> Path:
    """Download the dataset archive if it is not already available locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination

    with urlopen(url) as response, destination.open("wb") as output_file:
        shutil.copyfileobj(response, output_file)

    return destination


def extract_dataset(zip_path: Path = ZIP_PATH, extract_dir: Path = EXTRACT_DIR) -> Path:
    """Extract the dataset archive to the raw data directory."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    csv_path = extract_dir / "student-mat.csv"
    if csv_path.exists():
        return extract_dir

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_dir)

    return extract_dir


def ensure_student_dataset() -> Path:
    """Guarantee that the raw dataset is available locally."""
    zip_path = download_dataset()
    return extract_dataset(zip_path=zip_path)


def load_student_data(subject: str = "mat") -> pd.DataFrame:
    """Load one of the Student Performance CSV files.

    Parameters
    ----------
    subject:
        Either "mat" for mathematics or "por" for Portuguese.
    """
    if subject not in {"mat", "por"}:
        raise ValueError("subject must be either 'mat' or 'por'.")

    extract_dir = ensure_student_dataset()
    file_path = extract_dir / f"student-{subject}.csv"
    return pd.read_csv(file_path, sep=";")

