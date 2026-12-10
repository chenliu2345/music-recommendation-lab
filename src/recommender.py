"""Data preparation and recommendation logic for the music demo.

The module deliberately keeps the recommendation logic independent from
Streamlit so it can also be imported from notebooks, scripts, or tests.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - requirements.txt includes it
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional at runtime
    OpenAI = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "spotify_tracks.csv"
DATA_DIR = PROJECT_ROOT / "data"
FEATURE_COLUMNS = ["danceability", "energy", "valence", "tempo", "acousticness"]
NUMERIC_COLUMNS = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "loudness",
]
REQUIRED_COLUMNS = {"track_id", "track_name", "artists", *FEATURE_COLUMNS}


@dataclass
class PreparedData:
    tracks: pd.DataFrame
    interactions: pd.DataFrame
    matrix: pd.DataFrame


def find_dataset_path(dataset_path: str | Path | None = None) -> Path:
    """Return the configured dataset path or raise a helpful error."""

    candidates = []
    if dataset_path:
        candidates.append(Path(dataset_path))
    candidates.extend(
        [
            DATASET_PATH,
            PROJECT_ROOT / "spotify_tracks.csv",
            Path.cwd() / "datasets" / "spotify_tracks.csv",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "找不到 spotify_tracks.csv。请从 Kaggle 下载数据，并放到 "
        "datasets/spotify_tracks.csv。下载链接见 README.md。"
    )


def load_tracks(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Load and clean the Kaggle track table."""

    path = find_dataset_path(dataset_path)
    tracks = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(tracks.columns)
    if missing:
        raise ValueError(f"数据集缺少必要字段: {', '.join(sorted(missing))}")

    tracks = tracks.dropna(subset=["track_id"]).drop_duplicates("track_id").copy()
    for column in NUMERIC_COLUMNS:
        if column in tracks.columns:
            tracks[column] = pd.to_numeric(tracks[column], errors="coerce")
    tracks = tracks.dropna(subset=sorted(REQUIRED_COLUMNS)).reset_index(drop=True)
    if len(tracks) < 40_000:
        raise ValueError(f"清洗后只有 {len(tracks):,} 首歌曲，至少需要 40,000 首。")
    return tracks


def generate_interactions(
    tracks: pd.DataFrame, seed: int = 2152, n_users: int = 50
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic synthetic ratings for the assignment demo."""

    rng = np.random.default_rng(seed)
    interaction_rows: list[dict[str, Any]] = []
    for i in range(n_users):
        user_id = f"user_{i:03d}"
        number_of_tracks = int(rng.integers(20, 101))
        indices = rng.choice(len(tracks), size=number_of_tracks, replace=False)
        ratings = rng.integers(1, 6, size=number_of_tracks)
        interaction_rows.extend(
            {
                "user_id": user_id,
                "track_index": int(track_index),
                "rating": int(rating),
            }
            for track_index, rating in zip(indices, ratings)
        )
    interactions = pd.DataFrame(interaction_rows)
    matrix = interactions.pivot(
        index="user_id", columns="track_index", values="rating"
    ).fillna(0)
    matrix.index.name = "user_id"
    return interactions, matrix


def prepare_data(
    dataset_path: str | Path | None = None, force: bool = False
) -> PreparedData:
    """Load cached processed files or create them from the raw dataset."""

    processed = DATA_DIR / "processed_tracks.csv"
    interactions_file = DATA_DIR / "user_track_interactions.csv"
    matrix_file = DATA_DIR / "user_track_matrix.csv"
    if not force and all(path.exists() for path in [processed, interactions_file, matrix_file]):
        tracks = pd.read_csv(processed)
        interactions = pd.read_csv(interactions_file)
        matrix = pd.read_csv(matrix_file, index_col=0)
        matrix.columns = matrix.columns.astype(int)
        return PreparedData(tracks, interactions, matrix)

    tracks = load_tracks(dataset_path)
    interactions, matrix = generate_interactions(tracks)
    DATA_DIR.mkdir(exist_ok=True)
    tracks.to_csv(processed, index=False)
    interactions.to_csv(interactions_file, index=False)
    matrix.to_csv(matrix_file)
    return PreparedData(tracks, interactions, matrix)


def _cosine_to_all(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    vector_norm = np.linalg.norm(vector)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    denominator = matrix_norms * vector_norm
    numerator = matrix @ vector
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


class RecommendationEngine:
    """Collaborative, content-based, and conversational recommendation methods."""

    def __init__(self, data: PreparedData):
        self.tracks = data.tracks
        self.interactions = data.interactions
        self.matrix = data.matrix
        self.feature_columns = [c for c in FEATURE_COLUMNS if c in self.tracks.columns]
        raw = self.tracks[self.feature_columns].to_numpy(dtype=float)
        self.feature_means = raw.mean(axis=0)
        self.feature_stds = raw.std(axis=0)
        self.feature_stds[self.feature_stds == 0] = 1
        self.scaled_features = (raw - self.feature_means) / self.feature_stds

    def collaborative(self, user_id: str, n: int = 5) -> pd.DataFrame:
        if user_id not in self.matrix.index:
            raise ValueError(f"Unknown user_id: {user_id}")
        user_position = self.matrix.index.get_loc(user_id)
        similarities = _cosine_to_all(
            self.matrix.iloc[user_position].to_numpy(dtype=float),
            self.matrix.to_numpy(dtype=float),
        )
        similarities[user_position] = 0
        positions = [p for p in np.argsort(similarities)[::-1] if similarities[p] > 0][:10]
        if positions:
            neighbors = self.matrix.iloc[positions]
            weights = similarities[positions]
            rated = (neighbors > 0).astype(float)
            denominator = rated.mul(weights, axis=0).sum(axis=0).replace(0, np.nan)
            scores = neighbors.mul(weights, axis=0).sum(axis=0).div(denominator).fillna(0)
        else:
            scores = self.matrix.mean(axis=0)
        scores = scores.drop(labels=self.matrix.columns[self.matrix.loc[user_id] > 0], errors="ignore")
        scores = scores.sort_values(ascending=False).head(n)
        result = self.tracks.iloc[scores.index.astype(int)].copy()
        result["track_index"] = scores.index.astype(int)
        result["recommendation_score"] = scores.to_numpy()
        return result[["track_index", "track_id", "track_name", "artists", "track_genre", "recommendation_score"]]

    def content(self, track_id: str, n: int = 5, exclude_indices: list[int] | None = None) -> pd.DataFrame:
        matches = self.tracks.index[self.tracks.track_id.eq(track_id)].tolist()
        if not matches:
            raise ValueError(f"Unknown track_id: {track_id}")
        seed = matches[0]
        scores = _cosine_to_all(self.scaled_features[seed], self.scaled_features)
        excluded = set(exclude_indices or []) | {seed}
        scores[list(excluded)] = -1
        chosen: list[int] = []
        seen_pairs: set[tuple[str, str]] = set()
        for index in np.argsort(scores)[::-1]:
            pair = (str(self.tracks.iloc[index].get("track_name", "")), str(self.tracks.iloc[index].get("artists", "")))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            chosen.append(int(index))
            if len(chosen) == n:
                break
        result = self.tracks.iloc[chosen].copy()
        result["track_index"] = chosen
        result["similarity"] = scores[chosen]
        return result[["track_index", "track_id", "track_name", "artists", "track_genre", "similarity"]]

    @staticmethod
    def rule_based_preferences(text: str) -> dict[str, float]:
        text = text.lower()
        prefs = {"energy_min": 0.45, "danceability_min": 0.45, "valence_min": 0.40, "tempo_min": 0.0, "tempo_max": 250.0}
        if any(word in text for word in ["energetic", "workout", "gym", "high energy", "跑步", "运动"]):
            prefs.update(energy_min=0.75, danceability_min=0.65, tempo_min=120.0)
        if any(word in text for word in ["calm", "relax", "sleep", "study", "放松", "睡眠", "学习"]):
            prefs.update(energy_min=0.20, tempo_max=100.0)
        if any(word in text for word in ["happy", "positive", "uplifting", "开心", "快乐"]):
            prefs["valence_min"] = 0.65
        return prefs

    @staticmethod
    def validate_preferences(values: dict[str, Any], fallback: dict[str, float]) -> dict[str, float]:
        result: dict[str, float] = {}
        for key, default in fallback.items():
            try:
                result[key] = float(values.get(key, default))
            except (TypeError, ValueError):
                result[key] = default
        for key in ["energy_min", "danceability_min", "valence_min"]:
            result[key] = float(np.clip(result[key], 0, 1))
        result["tempo_min"] = float(np.clip(result["tempo_min"], 0, 250))
        result["tempo_max"] = float(np.clip(result["tempo_max"], 0, 250))
        if result["tempo_min"] > result["tempo_max"]:
            result["tempo_min"], result["tempo_max"] = result["tempo_max"], result["tempo_min"]
        return result

    def _llm_client(self):
        if load_dotenv:
            load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key or OpenAI is None:
            return None
        return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    def understand_preferences(self, user_text: str) -> tuple[dict[str, float], str]:
        fallback = self.rule_based_preferences(user_text)
        client = self._llm_client()
        if client is None:
            return fallback, "rule-based fallback"
        prompt = (
            "Return only valid JSON with exactly these numeric keys: "
            "energy_min, danceability_min, valence_min, tempo_min, tempo_max. "
            "energy, danceability, and valence must be between 0 and 1; "
            "tempo must be between 0 and 250. User request: " + user_text
        )
        try:
            raw = client.chat.completions.create(
                model="deepseek-chat", messages=[{"role": "user", "content": prompt}], max_tokens=150
            ).choices[0].message.content or ""
            match = re.search(r"\{.*\}", raw, re.S)
            if match:
                return self.validate_preferences(json.loads(match.group(0)), fallback), "LLM"
        except Exception:
            pass
        return fallback, "rule-based fallback"

    def conversational(self, user_text: str, n: int = 5) -> tuple[dict[str, float], str, str, pd.DataFrame]:
        if not user_text.strip():
            raise ValueError("请描述你想听什么样的音乐。")
        prefs, parser_used = self.understand_preferences(user_text)
        conditions = {
            "energy": self.tracks.energy.ge(prefs["energy_min"]),
            "danceability": self.tracks.danceability.ge(prefs["danceability_min"]),
            "valence": self.tracks.valence.ge(prefs["valence_min"]),
            "tempo": self.tracks.tempo.between(prefs["tempo_min"], prefs["tempo_max"]),
        }
        relaxation_steps = [
            ("all preferences", ["energy", "danceability", "valence", "tempo"]),
            ("relaxed tempo", ["energy", "danceability", "valence"]),
            ("relaxed tempo and valence", ["energy", "danceability"]),
            ("energy and danceability only", ["energy"]),
        ]
        selected = None
        step_label = ""
        for label, active in relaxation_steps:
            mask = pd.Series(True, index=self.tracks.index)
            for key in active:
                mask &= conditions[key]
            candidates = self.tracks[mask].copy()
            if len(candidates) >= n:
                selected, step_label = candidates, label
                break
        if selected is None:
            selected, step_label = self.tracks.copy(), "closest matches after exact filters failed"
        penalties = pd.DataFrame(index=selected.index)
        penalties["energy"] = (prefs["energy_min"] - selected.energy).clip(lower=0)
        penalties["danceability"] = (prefs["danceability_min"] - selected.danceability).clip(lower=0)
        penalties["valence"] = (prefs["valence_min"] - selected.valence).clip(lower=0)
        penalties["tempo"] = np.where(selected.tempo < prefs["tempo_min"], prefs["tempo_min"] - selected.tempo, np.where(selected.tempo > prefs["tempo_max"], selected.tempo - prefs["tempo_max"], 0)) / 250
        selected["match_score"] = (1 - penalties.mean(axis=1)).clip(0, 1)
        result = selected.sort_values(["match_score", "energy"], ascending=[False, False]).head(n)
        columns = ["track_name", "artists", "track_genre", "energy", "danceability", "valence", "tempo", "match_score"]
        return prefs, parser_used, step_label, result[columns]

    def explain(self, row: pd.Series, method: str, history: str = "") -> tuple[str, dict[str, str]]:
        # Recommendation tables intentionally expose only presentation columns.
        # Recover the full source row when an explanation needs audio features.
        if any(column not in row.index for column in ["danceability", "energy", "valence", "tempo"]):
            matches = self.tracks[self.tracks.track_id.eq(row.get("track_id"))]
            if not matches.empty:
                row = matches.iloc[0]

        def level(value: float) -> str:
            return "low" if value <= 0.33 else "medium" if value <= 0.66 else "high"

        facts = {
            "danceability": f"{row.danceability:.2f} ({level(row.danceability)})",
            "energy": f"{row.energy:.2f} ({level(row.energy)})",
            "valence": f"{row.valence:.2f} ({level(row.valence)})",
            "tempo": f"{row.tempo:.1f} BPM",
        }
        fallback = (
            f"{row.track_name} by {row.artists} was selected using {method.lower()}. "
            f"Its energy is {facts['energy']}, danceability is {facts['danceability']}, "
            f"valence is {facts['valence']}, and tempo is {facts['tempo']}."
        )
        client = self._llm_client()
        if client is None:
            return fallback, facts
        prompt = (
            "Explain this music recommendation in exactly two concise sentences using only these facts. "
            f"History: {history}. Track: {row.track_name} by {row.artists}. Method: {method}. "
            f"Verified features: danceability={facts['danceability']}, energy={facts['energy']}, "
            f"valence={facts['valence']}, tempo={facts['tempo']}. Do not categorize tempo."
        )
        try:
            answer = client.chat.completions.create(
                model="deepseek-chat", messages=[{"role": "user", "content": prompt}], max_tokens=150
            ).choices[0].message.content
            if answer and answer.strip():
                return answer.strip(), facts
        except Exception:
            pass
        return fallback, facts
