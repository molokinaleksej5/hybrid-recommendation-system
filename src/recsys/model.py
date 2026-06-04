import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from .config import Config
from .data import Dataset, event_weight
from .features import ContentEncoder, build_user_interest_matrix
from .graph_ranker import UserItemGraphRanker


class InterestAwareHybridRecommender:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.content = ContentEncoder()
        self.svd = TruncatedSVD(n_components=cfg.n_components, random_state=cfg.random_state)
        self.graph = UserItemGraphRanker(cfg.graph_alpha, cfg.graph_iterations)
        self.user_to_idx = {}
        self.item_to_idx = {}
        self.idx_to_item = {}
        self.items = None
        self.users = None
        self.interactions = None
        self.item_content = None
        self.user_interest = None
        self.user_factors = None
        self.item_factors = None
        self.popularity = {}

    def fit(self, dataset: Dataset):
        self.items = dataset.items.copy().reset_index(drop=True)
        self.users = dataset.users.copy().reset_index(drop=True)
        self.interactions = dataset.interactions.copy()
        self.user_to_idx = {u: i for i, u in enumerate(sorted(self.interactions.user_id.unique()))}
        self.item_to_idx = {it: i for i, it in enumerate(self.items.item_id.tolist())}
        self.idx_to_item = {v: k for k, v in self.item_to_idx.items()}
        self.item_content = self.content.fit_transform(self.items)
        self._fit_collaborative()
        self.user_interest = build_user_interest_matrix(self.interactions, self.item_content, self.item_to_idx, self.user_to_idx, event_weight)
        self.graph.fit(self.interactions, self.users, self.items, event_weight)
        weighted = self.interactions.copy()
        weighted["_weight"] = weighted.apply(lambda r: event_weight(r.event_type, r.rating), axis=1)
        self.popularity = weighted.groupby("item_id")["_weight"].sum().astype(float).to_dict()
        return self

    def _fit_collaborative(self):
        rows, cols, vals = [], [], []
        for _, r in self.interactions.iterrows():
            if r.user_id in self.user_to_idx and r.item_id in self.item_to_idx:
                rows.append(self.user_to_idx[r.user_id])
                cols.append(self.item_to_idx[r.item_id])
                vals.append(event_weight(r.event_type, r.rating))
        matrix = csr_matrix((vals, (rows, cols)), shape=(len(self.user_to_idx), len(self.item_to_idx)))
        n_comp = min(self.cfg.n_components, max(2, min(matrix.shape) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.cfg.random_state)
        self.user_factors = self.svd.fit_transform(matrix)
        self.item_factors = self.svd.components_.T

    def _seen_items(self, user_id: int):
        return set(self.interactions.loc[self.interactions.user_id == user_id, "item_id"].tolist())

    @staticmethod
    def _normalize(values):
        arr = np.asarray(values, dtype=float).reshape(-1, 1)
        if len(arr) == 0 or np.allclose(arr.max(), arr.min()):
            return np.zeros(len(arr))
        return MinMaxScaler().fit_transform(arr).ravel()

    def score_candidates(self, user_id: int, candidate_ids):
        candidate_ids = list(candidate_ids)
        item_indices = [self.item_to_idx[i] for i in candidate_ids]
        if user_id in self.user_to_idx:
            u = self.user_to_idx[user_id]
            cf_raw = self.user_factors[u] @ self.item_factors[item_indices].T
            interest_raw = cosine_similarity(self.user_interest[u].reshape(1, -1), self.item_content[item_indices]).ravel()
        else:
            cf_raw = np.array([self.popularity.get(i, 0.0) for i in candidate_ids])
            interest_raw = np.zeros(len(candidate_ids))
        user_hist = self.interactions[self.interactions.user_id == user_id]
        if user_hist.empty:
            content_raw = np.array([self.popularity.get(i, 0.0) for i in candidate_ids])
        else:
            liked = user_hist.sort_values("rating", ascending=False).head(10).item_id.tolist()
            liked_idx = [self.item_to_idx[i] for i in liked if i in self.item_to_idx]
            proto = self.item_content[liked_idx].mean(axis=0)
            content_raw = cosine_similarity(np.asarray(proto), self.item_content[item_indices]).ravel()
        graph_scores = self.graph.scores_for_user(user_id, candidate_ids)
        graph_raw = np.array([graph_scores[i] for i in candidate_ids])
        cf = self._normalize(cf_raw)
        content = self._normalize(content_raw)
        interest = self._normalize(interest_raw)
        graph = self._normalize(graph_raw)
        final = self.cfg.w_cf * cf + self.cfg.w_content * content + self.cfg.w_interest * interest + self.cfg.w_graph * graph
        return final, {"cf": cf, "content": content, "interest": interest, "graph": graph}

    def recommend(self, user_id: int, top_k: int = 10, explain: bool = True):
        seen = self._seen_items(user_id)
        candidates = [i for i in self.items.item_id.tolist() if i not in seen]
        scores, parts = self.score_candidates(user_id, candidates)
        order = np.argsort(scores)[::-1][:top_k]
        rows = []
        for rank, pos in enumerate(order, 1):
            item_id = candidates[pos]
            item = self.items[self.items.item_id == item_id].iloc[0]
            reason = ""
            if explain and user_id in self.user_to_idx:
                terms = self.content.top_terms_for_vector(self.item_content[self.item_to_idx[item_id]], self.cfg.top_terms)
                reason = "совпадение с интересами: " + ", ".join(terms[:self.cfg.top_terms])
            rows.append({
                "rank": rank,
                "user_id": user_id,
                "item_id": item_id,
                "title": item.title,
                "category": item.category,
                "score": round(float(scores[pos]), 5),
                "cf_score": round(float(parts["cf"][pos]), 5),
                "content_score": round(float(parts["content"][pos]), 5),
                "interest_score": round(float(parts["interest"][pos]), 5),
                "graph_score": round(float(parts["graph"][pos]), 5),
                "explanation": reason,
            })
        return pd.DataFrame(rows)
