from src.recsys.config import Config
from src.recsys.data import load_dataset
from src.recsys.model import InterestAwareHybridRecommender


def test_model_fit_and_recommend():
    cfg = Config()
    ds = load_dataset(cfg)
    model = InterestAwareHybridRecommender(cfg).fit(ds)
    recs = model.recommend(1, top_k=5)
    assert len(recs) == 5
    assert "score" in recs.columns
