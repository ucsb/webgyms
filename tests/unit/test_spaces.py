"""Unit tests for spaces.py — WebActionSpace sampling."""

import numpy as np

from webgyms.actions import BASIC, ALL
from webgyms.spaces import WebActionSpace, SAMPLE_WORDS, SAMPLE_KEYS, SAMPLE_URLS


class TestWebActionSpace:
    def test_sample_basic_validity(self):
        space = WebActionSpace(BASIC, 1280, 800)
        np.random.seed(42)
        for _ in range(50):
            s = space.sample()
            assert 0 <= s["type"] < len(BASIC)
            assert 0 <= s["x"] < 1280
            assert 0 <= s["y"] < 800
            assert isinstance(s["text"], str)

    def test_sample_all_validity(self):
        space = WebActionSpace(ALL, 1920, 1080)
        for _ in range(50):
            s = space.sample()
            assert 0 <= s["type"] < len(ALL)
            assert 0 <= s["x"] < 1920
            assert 0 <= s["y"] < 1080

    def test_sensible_text_for_type(self):
        space = WebActionSpace(BASIC, 1280, 800)
        np.random.seed(0)
        for _ in range(100):
            s = space.sample()
            name = BASIC[s["type"]].name
            if name in ("page.type", "page.find"):
                assert s["text"] in SAMPLE_WORDS
            elif name == "page.press":
                assert s["text"] in SAMPLE_KEYS
            elif name == "browser.goto":
                assert s["text"] in SAMPLE_URLS
            elif name == "done":
                assert s["text"] == "task complete"

    def test_contains(self):
        space = WebActionSpace(BASIC, 1280, 800)
        sample = {"type": 0, "x": 640, "y": 400, "text": "hello"}
        assert space.contains(sample)
