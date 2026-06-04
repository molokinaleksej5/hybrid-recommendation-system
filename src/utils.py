import os
import pickle
import pandas as pd


def ensure_directory(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_pickle(obj, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def print_table(df: pd.DataFrame, title: str = "") -> None:
    if title:
        print("\n" + title)
        print("-" * len(title))
    if df.empty:
        print("Нет данных.")
    else:
        print(df.to_string(index=False))