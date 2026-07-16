import os
import zipfile
from pathlib import Path


def check_credentials() -> bool:
    home = Path.home()
    token_file = home / ".kaggle" / "access_token"
    kaggle_json = home / ".kaggle" / "kaggle.json"
    return token_file.exists() or kaggle_json.exists() or bool(os.environ.get("KAGGLE_API_TOKEN"))


def ensure_credentials() -> None:
    if not check_credentials():
        raise SystemExit(
            "Kaggle credentials not found. Set up one of:\n"
            "  ~/.kaggle/access_token (recommended)\n"
            "  ~/.kaggle/kaggle.json\n"
            "  KAGGLE_API_TOKEN environment variable\n"
            "Get a token at https://www.kaggle.com/settings -> API"
        )


def _unzip_all(directory: Path) -> None:
    for zip_path in directory.glob("*.zip"):
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(directory)
        zip_path.unlink()


def download_all(data_dir: str = "data") -> None:
    ensure_credentials()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)

    spaceship_dir = base / "spaceship-titanic"
    spaceship_dir.mkdir(exist_ok=True)
    api.competition_download_files("spaceship-titanic", path=str(spaceship_dir), quiet=False)
    _unzip_all(spaceship_dir)

    talkingdata_dir = base / "talkingdata"
    talkingdata_dir.mkdir(exist_ok=True)
    api.competition_download_file(
        "talkingdata-adtracking-fraud-detection", "train_sample.csv", path=str(talkingdata_dir), quiet=False
    )
    _unzip_all(talkingdata_dir)

    wine_dir = base / "winequality"
    wine_dir.mkdir(exist_ok=True)
    api.dataset_download_files(
        "uciml/red-wine-quality-cortez-et-al-2009", path=str(wine_dir), unzip=True, quiet=False
    )


if __name__ == "__main__":
    download_all()
