import os

import pytest

from download import check_credentials, ensure_credentials


def test_check_credentials_false_when_nothing_present(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    assert check_credentials() is False


def test_check_credentials_true_with_access_token_file(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "access_token").write_text("fake-token")
    assert check_credentials() is True


def test_check_credentials_true_with_kaggle_json(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    kaggle_dir = tmp_path / ".kaggle"
    kaggle_dir.mkdir()
    (kaggle_dir / "kaggle.json").write_text("{}")
    assert check_credentials() is True


def test_check_credentials_true_with_env_var(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-token")
    assert check_credentials() is True


def test_ensure_credentials_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        ensure_credentials()
