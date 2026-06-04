import pandas as pd


class DataLoader:
    def __init__(self, ratings_path: str, items_path: str):
        self.ratings_path = ratings_path
        self.items_path = items_path

    def load_data(self):
        ratings = pd.read_csv(self.ratings_path)
        items = pd.read_csv(self.items_path)

        required_ratings_cols = {"user_id", "item_id", "rating"}
        required_items_cols = {"item_id", "title"}

        if not required_ratings_cols.issubset(ratings.columns):
            raise ValueError(
                f"Файл ratings.csv должен содержать столбцы: {required_ratings_cols}"
            )

        if not required_items_cols.issubset(items.columns):
            raise ValueError(
                f"Файл items.csv должен содержать столбцы: {required_items_cols}"
            )

        if "genres" not in items.columns:
            items["genres"] = ""

        if "description" not in items.columns:
            items["description"] = ""

        items["genres"] = items["genres"].fillna("")
        items["description"] = items["description"].fillna("")

        ratings["user_id"] = ratings["user_id"].astype(int)
        ratings["item_id"] = ratings["item_id"].astype(int)
        ratings["rating"] = ratings["rating"].astype(float)

        items["item_id"] = items["item_id"].astype(int)
        items["title"] = items["title"].astype(str)

        return ratings, items