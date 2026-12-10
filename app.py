"""Streamlit showcase for the music recommendation system."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender import RecommendationEngine, prepare_data


st.set_page_config(page_title="Music Recommendation Lab", page_icon="🎵", layout="wide")


@st.cache_resource
def load_engine() -> RecommendationEngine:
    return RecommendationEngine(prepare_data())


st.title("🎵 Music Recommendation Lab")
st.caption("Collaborative filtering · Content-based similarity · Conversational discovery · Grounded explanations")

try:
    engine = load_engine()
except Exception as error:
    st.error(str(error))
    st.info("请先从 Kaggle 下载 spotify_tracks.csv，并放入 datasets/spotify_tracks.csv。")
    st.stop()

with st.sidebar:
    st.header("Project status")
    st.metric("Tracks", f"{len(engine.tracks):,}")
    st.metric("Simulated users", f"{len(engine.matrix):,}")


def show_result(frame, score_columns):
    display_columns = [c for c in ["track_name", "artists", "track_genre", *score_columns] if c in frame.columns]
    st.dataframe(frame[display_columns].style.format({c: "{:.3f}" for c in score_columns if c in frame.columns}), use_container_width=True, hide_index=True)


tab_conversation, tab_content, tab_collab = st.tabs(["💬 Conversational discovery", "🎧 Similar tracks", "👥 User recommendations"])

with tab_conversation:
    st.subheader("Describe the mood or activity")
    request = st.text_input("Example", "I want something energetic for my workout", key="conversation_request")
    if st.button("Find tracks", type="primary", key="find_tracks"):
        try:
            prefs, parser, step, recommendations = engine.conversational(request, n=5)
            st.success(f"Preference parser: {parser} · Selection: {step}")
            st.json(prefs)
            show_result(recommendations, ["energy", "danceability", "valence", "tempo", "match_score"])
        except Exception as error:
            st.error(str(error))

with tab_content:
    st.subheader("Find tracks with similar audio features")
    tracks = engine.tracks
    seed_index = st.selectbox("Choose a seed track", tracks.index, format_func=lambda i: f"{tracks.loc[i, 'track_name']} — {tracks.loc[i, 'artists']}")
    if st.button("Recommend similar tracks", type="primary", key="similar_tracks"):
        result = engine.content(str(tracks.loc[seed_index, "track_id"]), n=5)
        show_result(result, ["similarity"])
        if st.checkbox("Generate a grounded explanation", key="content_explain"):
            explanation, facts = engine.explain(result.iloc[0], "content-based filtering")
            st.write(explanation)
            st.caption(f"Verified facts: {facts}")

with tab_collab:
    st.subheader("Recommend for a simulated user")
    user_id = st.selectbox("User", list(engine.matrix.index))
    if st.button("Recommend for user", type="primary", key="user_recommendations"):
        result = engine.collaborative(user_id, n=5)
        show_result(result, ["recommendation_score"])
        if st.checkbox("Generate a grounded explanation", key="collab_explain"):
            history_rows = engine.interactions[engine.interactions.user_id.eq(user_id)].sort_values("rating", ascending=False).head(3)
            history = "; ".join(f"{engine.tracks.iloc[int(row.track_index)].track_name} by {engine.tracks.iloc[int(row.track_index)].artists}" for _, row in history_rows.iterrows())
            explanation, facts = engine.explain(result.iloc[0], "collaborative filtering", history)
            st.write(explanation)
            st.caption(f"Verified facts: {facts}")
