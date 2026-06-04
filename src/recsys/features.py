import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def build_item_text(items: pd.DataFrame) -> pd.Series:
    return (
        items["title"].astype(str) + " " +
        items["category"].astype(str) + " " +
        items["tags"].astype(str).str.replace("|", " ", regex=False) + " " +
        items["description"].astype(str)
    )


class ContentEncoder:
    def __init__(self, max_features: int = 3000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1)
        self.item_ids = []
        self.matrix = None

    def fit_transform(self, items: pd.DataFrame):
        self.item_ids = items["item_id"].tolist()
        self.matrix = self.vectorizer.fit_transform(build_item_text(items))
        return self.matrix

    def top_terms_for_vector(self, vector, top_n: int = 6):
        names = np.array(self.vectorizer.get_feature_names_out())
        arr = vector.toarray().ravel() if hasattr(vector, "toarray") else np.asarray(vector).ravel()
        idx = arr.argsort()[::-1][:top_n]
        return [names[i] for i in idx if arr[i] > 0]


def build_user_interest_matrix(interactions, item_matrix, item_to_idx, user_to_idx, weights):
    user_profiles = np.zeros((len(user_to_idx), item_matrix.shape[1]), dtype=float)
    for _, row in interactions.iterrows():
        u = user_to_idx[row.user_id]
        i = item_to_idx[row.item_id]
        user_profiles[u] += weights(row.event_type, row.rating) * item_matrix[i].toarray().ravel()
    return normalize(user_profiles, norm="l2")
