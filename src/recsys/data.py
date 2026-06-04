from dataclasses import dataclass
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import Config


@dataclass
class Dataset:
    interactions: pd.DataFrame
    users: pd.DataFrame
    items: pd.DataFrame


def load_dataset(cfg: Config) -> Dataset:
    interactions = pd.read_csv(cfg.interactions_path)
    users = pd.read_csv(cfg.users_path)
    items = pd.read_csv(cfg.items_path)
    required_interactions = {"user_id", "item_id", "event_type", "rating", "timestamp"}
    required_items = {"item_id", "title", "category", "tags", "description"}
    required_users = {"user_id", "age_group", "declared_interests"}
    if not required_interactions.issubset(interactions.columns):
        raise ValueError(f"interactions.csv должен содержать {required_interactions}")
    if not required_items.issubset(items.columns):
        raise ValueError(f"items.csv должен содержать {required_items}")
    if not required_users.issubset(users.columns):
        raise ValueError(f"users.csv должен содержать {required_users}")
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"])
    interactions["rating"] = interactions["rating"].fillna(0).astype(float)
    return Dataset(interactions=interactions, users=users, items=items)


def split_leave_one_out(dataset: Dataset, min_user_events: int = 4):
    rows_test = []
    rows_train = []
    for _, group in dataset.interactions.sort_values("timestamp").groupby("user_id"):
        if len(group) >= min_user_events:
            rows_test.append(group.tail(1))
            rows_train.append(group.iloc[:-1])
        else:
            rows_train.append(group)
    train = pd.concat(rows_train, ignore_index=True)
    test = pd.concat(rows_test, ignore_index=True) if rows_test else dataset.interactions.iloc[0:0]
    return Dataset(train, dataset.users.copy(), dataset.items.copy()), test


def event_weight(event_type: str, rating: float) -> float:
    weights = {"view": 1.0, "like": 3.0, "bookmark": 4.0, "share": 4.5, "purchase": 6.0}
    return weights.get(str(event_type), 1.0) + max(float(rating), 0.0) / 5.0
