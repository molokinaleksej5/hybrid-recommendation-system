import numpy as np
import networkx as nx
from networkx.exception import PowerIterationFailedConvergence


class UserItemGraphRanker:
    def __init__(self, alpha: float = 0.85, max_iter: int = 100, tol: float = 1e-06):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.graph = nx.Graph()
        self.item_nodes = {}
        self._global_item_scores = {}

    def fit(self, interactions, users, items, event_weight_fn):
        self.graph.clear()
        self.item_nodes = {}
        self._global_item_scores = {}

        for item_id in items.item_id:
            node = f"i:{int(item_id)}"
            self.item_nodes[int(item_id)] = node
            self.graph.add_node(node, kind="item")

        for _, user in users.iterrows():
            u_node = f"u:{int(user.user_id)}"
            self.graph.add_node(u_node, kind="user")
            for interest in str(user.declared_interests).split("|"):
                interest = interest.strip().lower()
                if interest:
                    t_node = f"t:{interest}"
                    self.graph.add_edge(u_node, t_node, weight=1.2)

        for _, item in items.iterrows():
            i_node = self.item_nodes[int(item.item_id)]
            for tag in str(item.tags).split("|"):
                tag = tag.strip().lower()
                if tag:
                    t_node = f"t:{tag}"
                    self.graph.add_edge(i_node, t_node, weight=1.0)

        for _, row in interactions.iterrows():
            self.graph.add_edge(
                f"u:{int(row.user_id)}",
                f"i:{int(row.item_id)}",
                weight=event_weight_fn(row.event_type, row.rating),
            )

        self._global_item_scores = self._calculate_global_item_scores(interactions)
        return self

    def _calculate_global_item_scores(self, interactions):
        """Fallback-популярность объектов, если Personalized PageRank не сошелся."""
        scores = {}
        for _, row in interactions.iterrows():
            item_id = int(row.item_id)
            rating = float(row.rating) if not np.isnan(float(row.rating)) else 0.0
            scores[item_id] = scores.get(item_id, 0.0) + max(rating, 1.0)
        max_score = max(scores.values()) if scores else 0.0
        if max_score <= 0:
            return {}
        return {item_id: score / max_score for item_id, score in scores.items()}

    def scores_for_user(self, user_id: int, candidate_item_ids):
        candidate_item_ids = [int(item_id) for item_id in candidate_item_ids]
        if not candidate_item_ids:
            return {}

        user_node = f"u:{int(user_id)}"
        if user_node not in self.graph:
            return {item_id: self._global_item_scores.get(item_id, 0.0) for item_id in candidate_item_ids}

        personalization = {node: 0.0 for node in self.graph.nodes}
        personalization[user_node] = 1.0

        try:
            pr = nx.pagerank(
                self.graph,
                alpha=self.alpha,
                personalization=personalization,
                max_iter=self.max_iter,
                tol=self.tol,
                weight="weight",
            )
            vals = {
                item_id: pr.get(self.item_nodes.get(item_id, ""), 0.0)
                for item_id in candidate_item_ids
            }
        except PowerIterationFailedConvergence:
            vals = {
                item_id: self._global_item_scores.get(item_id, 0.0)
                for item_id in candidate_item_ids
            }

        max_v = max(vals.values()) if vals else 0.0
        return {item_id: (score / max_v if max_v > 0 else 0.0) for item_id, score in vals.items()}
