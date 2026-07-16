from pathlib import Path

from datasets import load_spaceship, load_talkingdata, load_winequality

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_spaceship_shapes_and_types():
    ds = load_spaceship(str(FIXTURES / "spaceship_sample.csv"))
    assert ds.task_type == "classification"
    assert ds.name == "spaceship_titanic"
    assert len(ds.X) == len(ds.y) == 10
    assert set(ds.y.unique()) <= {0, 1}
    assert "PassengerId" not in ds.X.columns
    assert "Name" not in ds.X.columns
    assert "Cabin" not in ds.X.columns
    assert "Transported" not in ds.X.columns
    assert not ds.X.isna().any().any()
    assert ds.feature_names == list(ds.X.columns)


def test_load_talkingdata_shapes_and_types():
    ds = load_talkingdata(str(FIXTURES / "talkingdata_sample.csv"))
    assert ds.task_type == "classification"
    assert ds.name == "talkingdata"
    assert len(ds.X) == len(ds.y) == 10
    assert list(ds.X.columns) == ["ip", "app", "device", "os", "channel"]
    assert set(ds.y.unique()) <= {0, 1}
    assert not ds.X.isna().any().any()


def test_load_winequality_shapes_and_types():
    ds = load_winequality(str(FIXTURES / "winequality_sample.csv"))
    assert ds.task_type == "regression"
    assert ds.name == "winequality_red"
    assert len(ds.X) == len(ds.y) == 10
    assert "quality" not in ds.X.columns
    assert ds.y.dtype.kind == "f"
    assert not ds.X.isna().any().any()
