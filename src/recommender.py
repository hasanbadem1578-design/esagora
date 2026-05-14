"""
Hybrid event recommender:
  - Content-based: TF-IDF on event tags + name, cosine similarity
  - Collaborative: user-item matrix (liked=1, disliked=-1), item-item cosine similarity
  - Hybrid: weighted average of both scores
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .data_loader import load_events, load_users


class EsagoraRecommender:
    def __init__(self, cb_weight: float = 0.4, cf_weight: float = 0.6):
        self.cb_weight = cb_weight
        self.cf_weight = cf_weight
        self.events = None
        self.users = None
        self.cb_sim = None       # content-based similarity (event x event)
        self.cf_sim = None       # collaborative similarity (event x event)
        self.event_ids = None

    # ------------------------------------------------------------------
    def fit(self):
        self.events = load_events()
        self.users = load_users()
        self.event_ids = list(self.events.index)

        self._build_content_similarity()
        self._build_collaborative_similarity()
        return self

    # ------------------------------------------------------------------
    def _build_content_similarity(self):
        corpus = (
            self.events["tags_str"] + " " +
            self.events["eventName"] + " " +
            self.events["description"].str[:200]
        )
        tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        mat = tfidf.fit_transform(corpus.fillna(""))
        sim = cosine_similarity(mat)
        self.cb_sim = pd.DataFrame(sim, index=self.event_ids, columns=self.event_ids)

    # ------------------------------------------------------------------
    def _build_collaborative_similarity(self):
        # Build user-item matrix: +1 liked, -1 disliked, 0 unknown
        mat = pd.DataFrame(0.0, index=self.users.index, columns=self.event_ids)

        for uid, row in self.users.iterrows():
            for eid in row["liked"]:
                if eid in mat.columns:
                    mat.at[uid, eid] = 1.0
            for eid in row["disliked"]:
                if eid in mat.columns:
                    mat.at[uid, eid] = -1.0

        # Item-item cosine similarity on transposed matrix
        sim = cosine_similarity(mat.T)
        self.cf_sim = pd.DataFrame(sim, index=self.event_ids, columns=self.event_ids)

    # ------------------------------------------------------------------
    def _score_for_user(self, liked_ids: list, disliked_ids: list) -> pd.Series:
        """Return a score series over all events for a given preference profile."""
        cb_scores = pd.Series(0.0, index=self.event_ids)
        cf_scores = pd.Series(0.0, index=self.event_ids)

        for eid in liked_ids:
            if eid in self.cb_sim.columns:
                cb_scores += self.cb_sim[eid]
            if eid in self.cf_sim.columns:
                cf_scores += self.cf_sim[eid]

        for eid in disliked_ids:
            if eid in self.cb_sim.columns:
                cb_scores -= 0.5 * self.cb_sim[eid]
            if eid in self.cf_sim.columns:
                cf_scores -= 0.5 * self.cf_sim[eid]

        # Normalise to [0,1]
        def norm(s):
            rng = s.max() - s.min()
            return (s - s.min()) / rng if rng > 0 else s

        hybrid = self.cb_weight * norm(cb_scores) + self.cf_weight * norm(cf_scores)
        return hybrid

    # ------------------------------------------------------------------
    def recommend(self, user_id: str, n: int = 10) -> pd.DataFrame:
        """Top-N recommendations for a known user."""
        if user_id not in self.users.index:
            return self.recommend_cold([], [], n)

        row = self.users.loc[user_id]
        liked, disliked = row["liked"], row["disliked"]
        seen = set(liked) | set(disliked)

        scores = self._score_for_user(liked, disliked)
        scores = scores[~scores.index.isin(seen)]
        top = scores.nlargest(n)

        result = self.events.loc[top.index].copy()
        result["score"] = top.values
        return result.reset_index()

    # ------------------------------------------------------------------
    def recommend_cold(self, liked_ids: list, disliked_ids: list, n: int = 10) -> pd.DataFrame:
        """Top-N for a new user given explicit liked/disliked event IDs."""
        seen = set(liked_ids) | set(disliked_ids)
        scores = self._score_for_user(liked_ids, disliked_ids)
        scores = scores[~scores.index.isin(seen)]
        top = scores.nlargest(n)

        result = self.events.loc[top.index].copy()
        result["score"] = top.values
        return result.reset_index()

    # ------------------------------------------------------------------
    def similar_events(self, event_id: str, n: int = 6) -> pd.DataFrame:
        """Events most similar to a given event (content-based)."""
        if event_id not in self.cb_sim.columns:
            return pd.DataFrame()
        sims = self.cb_sim[event_id].drop(index=event_id).nlargest(n)
        result = self.events.loc[sims.index].copy()
        result["score"] = sims.values
        return result.reset_index()

    # ------------------------------------------------------------------
    def popular_events(self, n: int = 10) -> pd.DataFrame:
        """Fallback: events sorted by participant count."""
        df = self.events.copy()
        df["participants"] = pd.to_numeric(df.get("participants", 0), errors="coerce").fillna(0)
        return df.nlargest(n, "participants").reset_index()
