"""
Reward computation for WebGyms.

Three reward strategies, from simple to powerful:

1. RuleReward      — hardcoded checks (URL, field, text). Fast but brittle.
2. EmbeddingReward — cosine similarity in embedding space. Generalizes to any site.
3. LLMReward       — ask an LLM "did this complete the task?" Most accurate but slow.

EmbeddingReward is the default — it gives dense, shaped reward without
hardcoding anything about specific websites.
"""

from __future__ import annotations

import numpy as np
from typing import Optional


class RuleReward:
    """
    Hardcoded verification checks. Fast but only works for known patterns.
    Use for fixture environments where we control the page.
    """

    def compute(self, task_verify: dict, before_url: str, after_url: str,
                page_text: str = "", **kwargs) -> tuple[float, str]:
        vtype = task_verify.get("type", "")
        expected = task_verify.get("value", "")

        if vtype == "url_changed":
            if after_url != before_url:
                return 1.0, f"URL changed"
            return 0.0, "URL unchanged"

        elif vtype == "url_contains":
            if expected.lower() in after_url.lower():
                return 1.0, f"URL contains '{expected}'"
            return 0.0, f"URL missing '{expected}'"

        elif vtype == "text_visible":
            if expected.lower() in page_text.lower():
                return 1.0, f"Text '{expected}' found"
            return 0.0, f"Text '{expected}' not found"

        elif vtype == "field_contains":
            if expected.lower() in page_text.lower():
                return 0.5, f"Text '{expected}' visible"
            return 0.0, f"'{expected}' not found"

        return 0.0, f"Unknown verify: {vtype}"


class EmbeddingReward:
    """
    Reward based on cosine similarity between page state and goal in embedding space.

    Works for ANY website — no hardcoded URL/DOM patterns.

    The reward is shaped (dense):
        reward_t = sim(page_t, goal) - sim(page_{t-1}, goal)

    Positive = action moved page closer to the goal.
    Negative = action moved page away from the goal.

    Uses sentence-transformers for fast CPU embedding, or any model
    that maps text → vector.

    Usage:
        reward_fn = EmbeddingReward()

        # On reset:
        reward_fn.set_goal("Search results for 'penguin' are visible")
        reward_fn.set_state(initial_page_text)

        # On each step:
        reward, info = reward_fn.step(new_page_text)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Args:
            model_name: sentence-transformers model or any HF model.
                        "all-MiniLM-L6-v2" is 80MB, fast on CPU.
                        Use "all-mpnet-base-v2" for better quality.
        """
        self._model = None
        self._model_name = model_name
        self._goal_embedding: Optional[np.ndarray] = None
        self._prev_similarity: float = 0.0
        self._peak_similarity: float = 0.0

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        except ImportError:
            # Fallback: use transformers directly
            from transformers import AutoTokenizer, AutoModel
            import torch
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._raw_model = AutoModel.from_pretrained(self._model_name)
            self._raw_model.eval()
            self._model = "raw"

    def _encode(self, text: str) -> np.ndarray:
        """Encode text to a normalized embedding vector."""
        self._load()
        if self._model == "raw":
            import torch
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
            with torch.no_grad():
                output = self._raw_model(**inputs)
            # Mean pooling
            embedding = output.last_hidden_state.mean(dim=1).squeeze().numpy()
        else:
            embedding = self._model.encode(text, convert_to_numpy=True)
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two normalized vectors."""
        return float(np.dot(a, b))

    def set_goal(self, goal_text: str):
        """Set the goal — call once per episode on reset."""
        self._goal_embedding = self._encode(goal_text)
        self._prev_similarity = 0.0
        self._peak_similarity = 0.0

    def set_state(self, page_text: str):
        """Set the initial state — call once after reset."""
        if self._goal_embedding is None:
            return
        state_embedding = self._encode(page_text[:1000])
        self._prev_similarity = self._cosine_sim(state_embedding, self._goal_embedding)
        self._peak_similarity = self._prev_similarity

    def step(self, page_text: str) -> tuple[float, dict]:
        """
        Compute reward for this step based on how much closer
        the page moved toward the goal.

        Returns:
            (reward, info_dict)
        """
        if self._goal_embedding is None:
            return 0.0, {"error": "No goal set"}

        state_embedding = self._encode(page_text[:1000])
        current_sim = self._cosine_sim(state_embedding, self._goal_embedding)

        # Shaped reward: delta similarity
        delta = current_sim - self._prev_similarity

        # Bonus for reaching new peak similarity
        bonus = 0.0
        if current_sim > self._peak_similarity:
            bonus = 0.1
            self._peak_similarity = current_sim

        reward = delta + bonus

        info = {
            "similarity": round(current_sim, 4),
            "delta": round(delta, 4),
            "bonus": round(bonus, 4),
            "peak": round(self._peak_similarity, 4),
        }

        self._prev_similarity = current_sim
        return reward, info

    def is_complete(self, threshold: float = 0.85) -> bool:
        """Check if current state is close enough to the goal."""
        return self._prev_similarity >= threshold


class LLMReward:
    """
    Ask an LLM to judge task completion. Most accurate but slowest.

    Uses the LLM as a reward model:
        "Given the task '{instruction}' and the current page showing '{page_text}',
         rate task completion from 0.0 to 1.0."

    Good for final evaluation, too slow for per-step training reward.
    """

    def __init__(self, model_name: str = "gpt2"):
        self._model = None
        self._model_name = model_name

    def compute(self, instruction: str, page_text: str) -> tuple[float, str]:
        """Ask the LLM to rate completion. Returns (score, reasoning)."""
        # Lazy load
        if self._model is None:
            from transformers import pipeline
            self._model = pipeline("text-generation", model=self._model_name,
                                   max_new_tokens=50, temperature=0.1)

        prompt = (
            f"Task: {instruction}\n"
            f"Current page: {page_text[:500]}\n"
            f"Is the task complete? Rate 0.0 to 1.0.\n"
            f"Score:"
        )
        output = self._model(prompt)[0]["generated_text"]
        response = output[len(prompt):].strip()

        # Extract number
        import re
        nums = re.findall(r"[01]\.?\d*", response)
        score = float(nums[0]) if nums else 0.0
        score = min(1.0, max(0.0, score))

        return score, response[:100]
