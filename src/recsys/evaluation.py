import numpy as np


def _dcg(hit_position: int) -> float:
    return 1.0 / np.log2(hit_position + 2)


def evaluate_ranking(model, dataset, test_df, k_values=(5, 10, 20)):
    metrics = {}
    users = sorted(test_df.user_id.unique())
    for k in k_values:
        hits, ndcgs, recalls = [], [], []
        for user_id in users:
            true_items = set(test_df.loc[test_df.user_id == user_id, "item_id"].tolist())
            if not true_items:
                continue
            recs = model.recommend(int(user_id), top_k=k, explain=False)
            pred = recs.item_id.tolist()
            hit_positions = [idx for idx, item in enumerate(pred) if item in true_items]
            hits.append(1.0 if hit_positions else 0.0)
            recalls.append(len(set(pred) & true_items) / len(true_items))
            ndcgs.append(_dcg(hit_positions[0]) if hit_positions else 0.0)
        metrics[f"HitRate@{k}"] = float(np.mean(hits)) if hits else 0.0
        metrics[f"Recall@{k}"] = float(np.mean(recalls)) if recalls else 0.0
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs)) if ndcgs else 0.0
    return metrics
