import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class HybridRecommender:
    def __init__(
        self,
        n_components: int = 8,
        collaborative_weight: float = 0.6,
        content_weight: float = 0.4,
        random_state: int = 42
    ):
        if collaborative_weight + content_weight == 0:
            raise ValueError("Сумма весов не должна быть равна нулю")

        total = collaborative_weight + content_weight
        self.collaborative_weight = collaborative_weight / total
        self.content_weight = content_weight / total
        self.n_components = n_components
        self.random_state = random_state

        self.ratings = None
        self.items = None

        self.user_to_idx = {}
        self.idx_to_user = {}
        self.item_to_idx = {}
        self.idx_to_item = {}

        self.user_item_matrix = None
        self.user_factors = None
        self.item_factors = None
        self.svd_model = None

        self.tfidf_model = None
        self.item_content_matrix = None
        self.item_similarity_matrix = None

        self.global_mean = None
        self.user_means = None
        self.item_means = None

    def fit(self, ratings: pd.DataFrame, items: pd.DataFrame) -> None:
        self.ratings = ratings.copy()
        self.items = items.copy()

        self._prepare_items()
        self._create_mappings()
        self._build_user_item_matrix()
        self._fit_collaborative_model()
        self._fit_content_model()
        self._calculate_baselines()

    def _prepare_items(self) -> None:
        self.items["content_text"] = (
            self.items["title"].astype(str) + " " +
            self.items["genres"].astype(str) + " " +
            self.items["description"].astype(str)
        )

    def _create_mappings(self) -> None:
        user_ids = sorted(self.ratings["user_id"].unique())
        item_ids = sorted(self.items["item_id"].unique())

        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
        self.idx_to_user = {idx: user_id for user_id, idx in self.user_to_idx.items()}

        self.item_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
        self.idx_to_item = {idx: item_id for item_id, idx in self.item_to_idx.items()}

    def _build_user_item_matrix(self) -> None:
        valid_ratings = self.ratings[self.ratings["item_id"].isin(self.item_to_idx)].copy()

        rows = valid_ratings["user_id"].map(self.user_to_idx).values
        cols = valid_ratings["item_id"].map(self.item_to_idx).values
        values = valid_ratings["rating"].values.astype(float)

        n_users = len(self.user_to_idx)
        n_items = len(self.item_to_idx)

        self.user_item_matrix = csr_matrix(
            (values, (rows, cols)),
            shape=(n_users, n_items)
        )

    def _fit_collaborative_model(self) -> None:
        n_users, n_items = self.user_item_matrix.shape
        max_components = max(1, min(n_users - 1, n_items - 1))
        real_components = min(self.n_components, max_components)

        self.svd_model = TruncatedSVD(
            n_components=real_components,
            random_state=self.random_state
        )

        self.user_factors = self.svd_model.fit_transform(self.user_item_matrix)
        self.item_factors = self.svd_model.components_.T

    def _fit_content_model(self) -> None:
        self.tfidf_model = TfidfVectorizer(stop_words="english")
        self.item_content_matrix = self.tfidf_model.fit_transform(self.items["content_text"])
        self.item_similarity_matrix = cosine_similarity(self.item_content_matrix)

    def _calculate_baselines(self) -> None:
        self.global_mean = float(self.ratings["rating"].mean())
        self.user_means = self.ratings.groupby("user_id")["rating"].mean().to_dict()
        self.item_means = self.ratings.groupby("item_id")["rating"].mean().to_dict()

    def predict_collaborative(self, user_id: int, item_id: int) -> float:
        if user_id not in self.user_to_idx or item_id not in self.item_to_idx:
            return self.global_mean

        u_idx = self.user_to_idx[user_id]
        i_idx = self.item_to_idx[item_id]

        latent_score = float(np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
        user_mean = self.user_means.get(user_id, self.global_mean)
        item_mean = self.item_means.get(item_id, self.global_mean)

        score = 0.5 * latent_score + 0.25 * user_mean + 0.25 * item_mean
        return float(np.clip(score, 1.0, 5.0))

    def predict_content(self, user_id: int, item_id: int) -> float:
        if item_id not in self.item_to_idx:
            return self.global_mean

        user_history = self.ratings[self.ratings["user_id"] == user_id]
        if user_history.empty:
            return self.item_means.get(item_id, self.global_mean)

        target_idx = self.item_to_idx[item_id]
        history_pairs = []

        for _, row in user_history.iterrows():
            watched_item_id = int(row["item_id"])
            rating = float(row["rating"])

            if watched_item_id not in self.item_to_idx:
                continue

            watched_idx = self.item_to_idx[watched_item_id]
            similarity = float(self.item_similarity_matrix[target_idx, watched_idx])

            if watched_item_id != item_id:
                history_pairs.append((similarity, rating))

        if not history_pairs:
            return self.item_means.get(item_id, self.global_mean)

        similarities = np.array([pair[0] for pair in history_pairs], dtype=float)
        ratings = np.array([pair[1] for pair in history_pairs], dtype=float)

        if similarities.sum() <= 1e-12:
            return self.item_means.get(item_id, self.global_mean)

        weighted_score = float((similarities * ratings).sum() / similarities.sum())
        return float(np.clip(weighted_score, 1.0, 5.0))

    def predict(self, user_id: int, item_id: int) -> float:
        collaborative_score = self.predict_collaborative(user_id, item_id)
        content_score = self.predict_content(user_id, item_id)

        score = (
            self.collaborative_weight * collaborative_score +
            self.content_weight * content_score
        )
        return float(np.clip(score, 1.0, 5.0))

    def recommend_for_user(self, user_id: int, top_k: int = 5) -> pd.DataFrame:
        if user_id not in set(self.ratings["user_id"].unique()):
            popular = (
                self.ratings.groupby("item_id")["rating"]
                .mean()
                .sort_values(ascending=False)
                .head(top_k)
                .reset_index()
                .rename(columns={"rating": "predicted_rating"})
            )
            result = popular.merge(self.items, on="item_id", how="left")
            return result[["item_id", "title", "predicted_rating", "genres", "description"]]

        watched_items = set(
            self.ratings.loc[self.ratings["user_id"] == user_id, "item_id"].tolist()
        )

        candidates = [item_id for item_id in self.items["item_id"].tolist() if item_id not in watched_items]

        predictions = []
        for item_id in candidates:
            predictions.append({
                "item_id": item_id,
                "predicted_rating": self.predict(user_id, item_id)
            })

        result = pd.DataFrame(predictions)
        result = result.sort_values("predicted_rating", ascending=False).head(top_k)
        result = result.merge(self.items, on="item_id", how="left")

        return result[["item_id", "title", "predicted_rating", "genres", "description"]]

    def similar_items(self, item_id: int, top_k: int = 5) -> pd.DataFrame:
        if item_id not in self.item_to_idx:
            raise ValueError("Указанный item_id отсутствует в наборе данных")

        target_idx = self.item_to_idx[item_id]
        sims = self.item_similarity_matrix[target_idx]

        rows = []
        for idx, sim_value in enumerate(sims):
            current_item_id = self.idx_to_item[idx]
            if current_item_id == item_id:
                continue
            rows.append({
                "item_id": current_item_id,
                "similarity": float(sim_value)
            })

        result = pd.DataFrame(rows)
        result = result.sort_values("similarity", ascending=False).head(top_k)
        result = result.merge(self.items, on="item_id", how="left")

        return result[["item_id", "title", "similarity", "genres", "description"]]

    def get_known_users(self):
        return sorted(self.ratings["user_id"].unique().tolist())

    def get_known_items(self):
        return sorted(self.items["item_id"].unique().tolist())