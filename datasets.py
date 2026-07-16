from dataclasses import dataclass

import pandas as pd


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    task_type: str
    feature_names: list[str]
    name: str


def load_spaceship(path: str = "data/spaceship-titanic/train.csv") -> Dataset:
    df = pd.read_csv(path)
    y = df["Transported"].astype(int)
    df = df.drop(columns=["PassengerId", "Name", "Cabin", "Transported"])

    cat_cols = ["HomePlanet", "CryoSleep", "Destination", "VIP"]
    num_cols = ["Age", "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode().iloc[0])

    X = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return Dataset(X=X, y=y, task_type="classification", feature_names=list(X.columns), name="spaceship_titanic")


def load_talkingdata(path: str = "data/talkingdata/train_sample.csv") -> Dataset:
    df = pd.read_csv(path)
    y = df["is_attributed"].astype(int)
    X = df[["ip", "app", "device", "os", "channel"]].copy()
    return Dataset(X=X, y=y, task_type="classification", feature_names=list(X.columns), name="talkingdata")


def load_winequality(path: str = "data/winequality/winequality-red.csv") -> Dataset:
    df = pd.read_csv(path, sep=";")
    y = df["quality"].astype(float)
    X = df.drop(columns=["quality"])
    return Dataset(X=X, y=y, task_type="regression", feature_names=list(X.columns), name="winequality_red")
