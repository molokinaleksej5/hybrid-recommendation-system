from __future__ import annotations

from pathlib import Path
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recsys.config import Config
from src.recsys.data import load_dataset
from src.recsys.persistence import load_model


st.set_page_config(
    page_title="Рекомендательная система",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main {background: linear-gradient(180deg, #f7f9fc 0%, #ffffff 45%);} 
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    .hero {
        padding: 28px 32px;
        border-radius: 28px;
        background: linear-gradient(135deg, #101828 0%, #1d4ed8 55%, #06b6d4 100%);
        color: white;
        box-shadow: 0 18px 45px rgba(16, 24, 40, .18);
        margin-bottom: 22px;
    }
    .hero h1 {font-size: 2.25rem; line-height: 1.15; margin: 0 0 10px 0;}
    .hero p {font-size: 1.02rem; opacity: .92; max-width: 980px; margin: 0;}
    .soft-card {
        padding: 18px 20px;
        border-radius: 22px;
        background: white;
        border: 1px solid rgba(15, 23, 42, .08);
        box-shadow: 0 8px 30px rgba(15, 23, 42, .06);
        height: 100%;
    }
    .rec-card {
        padding: 18px 20px;
        border-radius: 22px;
        background: white;
        border: 1px solid rgba(15, 23, 42, .08);
        box-shadow: 0 10px 26px rgba(15, 23, 42, .06);
        margin-bottom: 14px;
    }
    .rec-title {font-size: 1.05rem; font-weight: 700; color: #0f172a; margin-bottom: 4px;}
    .rec-meta {color: #475569; font-size: .92rem; margin-bottom: 10px;}
    .pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        background: #eef6ff;
        color: #1d4ed8;
        font-size: .82rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .small-note {font-size: .9rem; color: #64748b;}
    div[data-testid="stMetricValue"] {font-size: 1.7rem;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_resources():
    cfg = Config()
    dataset = load_dataset(cfg)
    model = load_model(cfg.model_path)
    return cfg, dataset, model


@st.cache_data(show_spinner=False)
def read_metrics(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if file_path.exists():
        return pd.read_csv(file_path)
    return pd.DataFrame(columns=["metric", "value"])


def fmt(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def get_user_profile(users: pd.DataFrame, user_id: int) -> dict:
    row = users[users["user_id"] == user_id]
    if row.empty:
        return {"age_group": "новый пользователь", "declared_interests": "не указаны"}
    return row.iloc[0].to_dict()


def metric_value(metrics_df: pd.DataFrame, name: str) -> float | None:
    if metrics_df.empty or "metric" not in metrics_df.columns:
        return None
    row = metrics_df[metrics_df["metric"] == name]
    if row.empty:
        return None
    return float(row.iloc[0]["value"])


cfg, dataset, model = get_resources()
metrics_df = read_metrics(str(Path(cfg.reports_dir) / "metrics.csv"))

st.markdown(
    """
    <div class="hero">
        <h1>🎯 Прототип рекомендательной системы на основе анализа интересов пользователей</h1>
        <p>
            Веб-приложение демонстрирует следующий функционал: анализ профиля пользователя,
            историю действий, персональные рекомендации, вклад компонентов гибридной модели и качество ранжирования.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Панель управления")
    user_ids = sorted(dataset.users["user_id"].astype(int).unique().tolist())
    selected_user = st.selectbox("Пользователь", user_ids, index=0)
    top_k = st.slider("Количество рекомендаций", 3, 20, 10)
    selected_category = st.selectbox(
        "Фильтр по категории",
        ["Все категории"] + sorted(dataset.items["category"].unique().tolist()),
    )
    st.divider()
    st.caption("Компоненты гибридной модели")
    st.write("• collaborative filtering")
    st.write("• TF-IDF интересы")
    st.write("• контентная близость")
    st.write("• графовый PageRank")

profile = get_user_profile(dataset.users, int(selected_user))
history = (
    dataset.interactions[dataset.interactions["user_id"] == int(selected_user)]
    .merge(dataset.items, on="item_id", how="left")
    .sort_values("timestamp", ascending=False)
)

recs = model.recommend(int(selected_user), top_k=max(top_k, 20), explain=True)
if selected_category != "Все категории":
    recs = recs[recs["category"] == selected_category]
recs = recs.head(top_k).reset_index(drop=True)
if not recs.empty:
    recs["rank"] = range(1, len(recs) + 1)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Пользователей", f"{dataset.users['user_id'].nunique()}")
col2.metric("Объектов", f"{dataset.items['item_id'].nunique()}")
col3.metric("Событий", f"{len(dataset.interactions)}")
col4.metric("История выбранного", f"{len(history)}")

tab_overview, tab_recs, tab_explain, tab_quality, tab_data = st.tabs(
    ["👤 Профиль", "⭐ Рекомендации", "🧠 Объяснение модели", "📈 Качество", "🗂 Данные"]
)

with tab_overview:
    left, right = st.columns([1.05, 1.25])
    with left:
        st.markdown("### Профиль пользователя")
        st.markdown(
            f"""
            <div class="soft-card">
                <div class="rec-title">Пользователь №{selected_user}</div>
                <div class="rec-meta">Возрастная группа: <b>{profile['age_group']}</b></div>
                <div class="rec-meta">Заявленные интересы:</div>
                {''.join([f'<span class="pill">{x}</span>' for x in str(profile['declared_interests']).split('|')])}
                <p class="small-note">
                    Профиль используется не напрямую, а совместно с фактическими действиями пользователя:
                    просмотрами, лайками, закладками, репостами и покупками.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown("### Активность по категориям")
        if history.empty:
            st.info("У пользователя пока нет истории взаимодействий.")
        else:
            cat_counts = history.groupby("category", as_index=False).size().rename(columns={"size": "events"})
            fig = px.pie(cat_counts, values="events", names="category", hole=0.48)
            fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=360)
            st.plotly_chart(fig, width='stretch')

    st.markdown("### Последние действия пользователя")
    if history.empty:
        st.warning("История отсутствует. Для нового пользователя система использует популярность и общие признаки объектов.")
    else:
        st.dataframe(
            history[["timestamp", "title", "category", "event_type", "rating"]].head(12),
            width='stretch',
            hide_index=True,
        )

with tab_recs:
    st.markdown("### Персональная лента рекомендаций")
    if recs.empty:
        st.warning("Для выбранного фильтра нет рекомендаций. Выберите другую категорию или снимите фильтр.")
    else:
        for _, row in recs.iterrows():
            st.markdown(
                f"""
                <div class="rec-card">
                    <div class="rec-title">#{int(row['rank'])} — {row['title']}</div>
                    <div class="rec-meta">Категория: <b>{row['category']}</b> · item_id: {int(row['item_id'])}</div>
                    <span class="pill">score: {fmt(float(row['score']))}</span>
                    <span class="pill">CF: {fmt(float(row['cf_score']))}</span>
                    <span class="pill">Content: {fmt(float(row['content_score']))}</span>
                    <span class="pill">Interest: {fmt(float(row['interest_score']))}</span>
                    <span class="pill">Graph: {fmt(float(row['graph_score']))}</span>
                    <div class="small-note">{row['explanation']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.download_button(
            "⬇️ Скачать рекомендации CSV",
            data=recs.to_csv(index=False).encode("utf-8"),
            file_name=f"recommendations_user_{selected_user}.csv",
            mime="text/csv",
        )

with tab_explain:
    st.markdown("### Как формируется итоговая рекомендация")
    if recs.empty:
        st.info("Нет данных для визуализации.")
    else:
        fig = px.bar(
            recs,
            x="title",
            y="score",
            color="category",
            title="Итоговый скор рекомендаций",
        )
        fig.update_layout(xaxis_title="Объект", yaxis_title="Итоговая оценка", height=420)
        st.plotly_chart(fig, width='stretch')

        score_parts = recs[["title", "cf_score", "content_score", "interest_score", "graph_score"]].melt(
            id_vars="title",
            var_name="component",
            value_name="value",
        )
        fig2 = px.bar(
            score_parts,
            x="title",
            y="value",
            color="component",
            barmode="group",
            title="Вклад компонентов гибридного алгоритма",
        )
        fig2.update_layout(xaxis_title="Объект", yaxis_title="Нормированная оценка", height=470)
        st.plotly_chart(fig2, width='stretch')

        top = recs.iloc[0]
        radar = go.Figure()
        radar.add_trace(
            go.Scatterpolar(
                r=[top["cf_score"], top["content_score"], top["interest_score"], top["graph_score"]],
                theta=["CF", "Content", "Interest", "Graph"],
                fill="toself",
                name=str(top["title"]),
            )
        )
        radar.update_layout(
            title="Профиль лучшей рекомендации по компонентам",
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            height=430,
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(radar, width='stretch')

with tab_quality:
    st.markdown("### Метрики качества ранжирования")

    if metrics_df.empty:
        st.warning("Файл reports/metrics.csv не найден.")
    else:
        m1, m2, m3 = st.columns(3)

        h10 = metric_value(metrics_df, "HitRate@10")
        r10 = metric_value(metrics_df, "Recall@10")
        n10 = metric_value(metrics_df, "NDCG@10")

        m1.metric("HitRate@10", fmt(h10) if h10 is not None else "—")
        m2.metric("Recall@10", fmt(r10) if r10 is not None else "—")
        m3.metric("NDCG@10", fmt(n10) if n10 is not None else "—")

        metrics_long = metrics_df.melt(var_name="metric", value_name="value")

        fig = px.bar(
            metrics_long,
            x="metric",
            y="value",
            title="Сравнение метрик качества",
        )
        fig.update_layout(
            xaxis_title="Метрика",
            yaxis_title="Значение",
            height=430,
        )

        st.plotly_chart(fig, width="stretch")
        st.dataframe(metrics_df, width="stretch", hide_index=True)

with tab_data:
    st.markdown("### Исходные данные проекта")

    data_tab1, data_tab2, data_tab3 = st.tabs(["Пользователи", "Объекты", "Взаимодействия"])
    with data_tab1:
        st.dataframe(dataset.users, width='stretch', hide_index=True)
    with data_tab2:
        st.dataframe(dataset.items, width='stretch', hide_index=True)
    with data_tab3:
        st.dataframe(dataset.interactions.sort_values("timestamp", ascending=False), width='stretch', hide_index=True)
