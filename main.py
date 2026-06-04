import argparse
from pathlib import Path
import pandas as pd

from src.recsys.config import Config
from src.recsys.data import load_dataset, split_leave_one_out
from src.recsys.model import InterestAwareHybridRecommender
from src.recsys.evaluation import evaluate_ranking
from src.recsys.persistence import save_model, load_model


def train() -> None:
    cfg = Config()
    dataset = load_dataset(cfg)
    model = InterestAwareHybridRecommender(cfg)
    model.fit(dataset)
    save_model(model, cfg.model_path)
    print(f"Модель обучена и сохранена: {cfg.model_path}")
    print(f"Пользователей: {dataset.interactions.user_id.nunique()}")
    print(f"Объектов: {dataset.items.item_id.nunique()}")


def evaluate() -> None:
    cfg = Config()
    dataset = load_dataset(cfg)
    train_ds, test_df = split_leave_one_out(dataset, min_user_events=4)
    model = InterestAwareHybridRecommender(cfg)
    model.fit(train_ds)
    metrics = evaluate_ranking(model, train_ds, test_df, k_values=(5, 10, 20))
    Path(cfg.reports_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(cfg.metrics_path, index=False)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"Метрики сохранены: {cfg.metrics_path}")


def recommend(user_id: int, top_k: int) -> None:
    cfg = Config()
    model = load_model(cfg.model_path)
    dataset = load_dataset(cfg)
    recs = model.recommend(user_id=user_id, top_k=top_k, explain=True)
    Path(cfg.reports_dir).mkdir(parents=True, exist_ok=True)
    out = Path(cfg.reports_dir) / f"recommendations_user_{user_id}.csv"
    recs.to_csv(out, index=False)
    print(recs.to_string(index=False))
    print(f"\nРекомендации сохранены: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interest-aware recommender prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    sub.add_parser("evaluate")
    p_rec = sub.add_parser("recommend")
    p_rec.add_argument("--user-id", type=int, required=True)
    p_rec.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    if args.command == "train":
        train()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "recommend":
        recommend(args.user_id, args.top_k)


if __name__ == "__main__":
    main()
