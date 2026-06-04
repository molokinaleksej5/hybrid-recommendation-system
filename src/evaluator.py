import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.hybrid_recommender import HybridRecommender


class RecommenderEvaluator:
    def __init__(self, recommender: HybridRecommender):
        self.recommender = recommender

    def evaluate_rmse(
        self,
        ratings: pd.DataFrame,
        items: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> float:
        train_df, test_df = train_test_split(
            ratings,
            test_size=test_size,
            random_state=random_state
        )

        model = HybridRecommender(
            n_components=self.recommender.n_components,
            collaborative_weight=self.recommender.collaborative_weight,
            content_weight=self.recommender.content_weight,
            random_state=self.recommender.random_state
        )
        model.fit(train_df, items)

        y_true = []
        y_pred = []

        for _, row in test_df.iterrows():
            user_id = int(row["user_id"])
            item_id = int(row["item_id"])
            true_rating = float(row["rating"])

            pred = model.predict(user_id, item_id)

            y_true.append(true_rating)
            y_pred.append(pred)

        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    def evaluate_precision_at_k(
        self,
        ratings: pd.DataFrame,
        items: pd.DataFrame,
        k: int = 5,
        threshold: float = 4.0,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> float:
        train_df, test_df = train_test_split(
            ratings,
            test_size=test_size,
            random_state=random_state
        )

        model = HybridRecommender(
            n_components=self.recommender.n_components,
            collaborative_weight=self.recommender.collaborative_weight,
            content_weight=self.recommender.content_weight,
            random_state=self.recommender.random_state
        )
        model.fit(train_df, items)

        users = sorted(test_df["user_id"].unique())
        precisions = []

        for user_id in users:
            user_test = test_df[test_df["user_id"] == user_id]
            relevant_items = set(
                user_test.loc[user_test["rating"] >= threshold, "item_id"].tolist()
            )

            if not relevant_items:
                continue

            recs = model.recommend_for_user(user_id, top_k=k)
            recommended_items = set(recs["item_id"].tolist())

            if len(recommended_items) == 0:
                continue

            hits = len(recommended_items.intersection(relevant_items))
            precision = hits / k
            precisions.append(precision)

        if not precisions:
            return 0.0

        return float(np.mean(precisions))