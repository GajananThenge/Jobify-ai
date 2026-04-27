"""
Stage 2: Semantic Matcher — FAISS-based embedding similarity.

Embeds candidate's project descriptions + skill contexts and compares
against each JD using cosine similarity.

Two similarity signals:
  1. Project-JD similarity: How well do candidate projects match the JD?
  2. Skill-context similarity: Does the candidate's skill usage context match?
"""

import logging
import os
from typing import Optional

import faiss
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)


class SemanticMatcher:

    def __init__(self, embeddings_model=None, provider: Optional[str] = None):
        """
        Args:
            embeddings_model: A LangChain embeddings model. If None, loads from config.
            provider: Override the active LLM provider. Defaults to "euri" for embeddings.
        """
        if embeddings_model is None:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from utils.llm_factory import get_embeddings_model
            # Use Euri for embeddings by default
            self.embeddings = get_embeddings_model(provider=provider or "euri")
        else:
            self.embeddings = embeddings_model

        self._project_index: Optional[faiss.IndexFlatIP] = None
        self._project_texts: list[str] = []

        self._skill_index: Optional[faiss.IndexFlatIP] = None
        self._skill_texts: list[str] = []

    def build_candidate_index(self, profile: dict):
        """
        Pre-compute embeddings for the candidate's projects and skill contexts.
        Call once before scoring jobs.
        """
        # ── Project texts ──
        project_texts = []
        for p in profile.get("projects", []):
            text = f"{p.get('name', '')}: {p.get('description', '')} "
            text += f"Technologies: {', '.join(p.get('technologies', []))}. "
            text += f"Impact: {p.get('impact', '')}"
            project_texts.append(text.strip())

        # Add work experience highlights
        for w in profile.get("work_experience", []):
            for h in w.get("highlights", []):
                text = f"{w.get('role', '')} at {w.get('company', '')}: {h}"
                project_texts.append(text)

        if project_texts:
            self._project_texts = project_texts
            self._project_index = self._build_index(project_texts)
            logger.info("Built project index: %d vectors", len(project_texts))
        else:
            logger.warning("No project texts to embed")

        # ── Skill context texts ──
        skill_texts = []
        for s in profile.get("skills", []):
            if s.get("context"):
                text = f"{s['name']} ({s.get('proficiency', '')}): {s['context']}"
                skill_texts.append(text)

        if skill_texts:
            self._skill_texts = skill_texts
            self._skill_index = self._build_index(skill_texts)
            logger.info("Built skill-context index: %d vectors", len(skill_texts))

    def _build_index(self, texts: list[str]) -> faiss.IndexFlatIP:
        """Embed texts and build a FAISS inner-product index."""
        vectors = self.embeddings.embed_documents(texts)
        matrix = np.array(vectors, dtype="float32")
        faiss.normalize_L2(matrix)  # Normalize for cosine similarity

        dim = matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        return index

    def score(self, jd_text: str) -> dict:
        """
        Compute semantic similarity between JD and candidate profile.

        Returns:
            {
                "project_jd_similarity": float,   # 0-1
                "skill_context_similarity": float, # 0-1
                "overall_semantic_score": float,   # 0-1 (weighted avg)
            }
        """
        project_sim = self._query_index(self._project_index, jd_text, top_k=3)
        skill_sim = self._query_index(self._skill_index, jd_text, top_k=3)

        # Weighted blend: projects matter more than skill contexts
        overall = 0.7 * project_sim + 0.3 * skill_sim

        return {
            "project_jd_similarity": round(project_sim, 3),
            "skill_context_similarity": round(skill_sim, 3),
            "overall_semantic_score": round(overall, 3),
        }

    def _query_index(
        self,
        index: Optional[faiss.IndexFlatIP],
        query_text: str,
        top_k: int = 3,
    ) -> float:
        """Query a FAISS index and return average cosine similarity of top-k."""
        if index is None or index.ntotal == 0:
            return 0.5  # Neutral fallback

        query_vec = np.array(
            self.embeddings.embed_query(query_text), dtype="float32"
        ).reshape(1, -1)
        faiss.normalize_L2(query_vec)

        k = min(top_k, index.ntotal)
        similarities, _ = index.search(query_vec, k)

        # Cosine similarities are in [-1, 1] → rescale to [0, 1]
        avg_sim = float(np.mean(similarities[0][:k]))
        return (avg_sim + 1) / 2
