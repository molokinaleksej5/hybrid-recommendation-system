from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
Path("data/raw").mkdir(parents=True, exist_ok=True)

categories = {
    "programming": ["python", "algorithms", "backend", "data", "api"],
    "machine_learning": ["ml", "neural", "classification", "recommender", "nlp"],
    "design": ["ux", "ui", "prototype", "figma", "interface"],
    "business": ["startup", "analytics", "product", "market", "sales"],
    "science": ["research", "modeling", "statistics", "experiment", "hypothesis"],
    "media": ["video", "music", "cinema", "streaming", "content"],
}
items = []
for item_id in range(1, 181):
    cat = rng.choice(list(categories))
    tags = rng.choice(categories[cat], size=3, replace=False).tolist()
    items.append({
        "item_id": item_id,
        "title": f"Материал {item_id}: {cat.replace('_', ' ')}",
        "category": cat,
        "tags": "|".join(tags),
        "description": " ".join(tags + [cat, "personalized", "interest", "learning", "recommendation"]),
    })
items = pd.DataFrame(items)
users = []
for user_id in range(1, 76):
    interests = rng.choice(list(categories), size=2, replace=False).tolist()
    users.append({"user_id": user_id, "age_group": rng.choice(["18-24", "25-34", "35-44"]), "declared_interests": "|".join(interests)})
users = pd.DataFrame(users)
rows = []
base_date = pd.Timestamp("2025-01-01")
events = ["view", "like", "bookmark", "share", "purchase"]
for _, user in users.iterrows():
    preferred = set(user.declared_interests.split("|"))
    candidate_items = items[items.category.isin(preferred)].item_id.tolist()
    noise_items = items[~items.category.isin(preferred)].item_id.tolist()
    chosen = list(rng.choice(candidate_items, size=22, replace=False)) + list(rng.choice(noise_items, size=8, replace=False))
    rng.shuffle(chosen)
    for n, item_id in enumerate(chosen):
        item_cat = items.loc[items.item_id == item_id, "category"].iloc[0]
        event = rng.choice(events, p=[0.45, 0.24, 0.16, 0.08, 0.07])
        base_rating = rng.normal(4.2 if item_cat in preferred else 2.9, 0.7)
        rows.append({
            "user_id": int(user.user_id),
            "item_id": int(item_id),
            "event_type": event,
            "rating": float(np.clip(base_rating, 1, 5)),
            "timestamp": base_date + pd.Timedelta(days=int(n + rng.integers(0, 120))),
        })
interactions = pd.DataFrame(rows)
items.to_csv("data/raw/items.csv", index=False)
users.to_csv("data/raw/users.csv", index=False)
interactions.to_csv("data/raw/interactions.csv", index=False)
print("Демонстрационные данные созданы в data/raw")
