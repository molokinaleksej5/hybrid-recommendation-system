from dataclasses import dataclass


@dataclass
class Config:
    interactions_path: str = "data/raw/interactions.csv"
    users_path: str = "data/raw/users.csv"
    items_path: str = "data/raw/items.csv"
    model_path: str = "models/interest_hybrid_model.joblib"
    reports_dir: str = "reports"
    metrics_path: str = "reports/metrics.csv"
    random_state: int = 42
    n_components: int = 32
    top_terms: int = 6
    graph_alpha: float = 0.85
    graph_iterations: int = 100
    min_score: float = 1e-9
    w_cf: float = 0.38
    w_content: float = 0.27
    w_interest: float = 0.23
    w_graph: float = 0.12
