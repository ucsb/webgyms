"""Unit tests for task generators — no browser needed."""

from webgyms.tasks.generators import (
    Task, click_task, type_task, search_task, nav_task, curriculum,
)


class TestClickTask:
    def test_generates_valid_task(self):
        t = click_task(seed=42, difficulty=0)
        assert t.env_id == "WebClick-v0"
        assert len(t.html) > 100
        assert len(t.instruction) > 0
        assert len(t.success_fn) > 0
        assert t.difficulty == 0
        assert "target_text" in t.metadata

    def test_all_difficulties(self):
        for d in range(3):
            t = click_task(seed=42, difficulty=d)
            assert t.difficulty == d

    def test_deterministic(self):
        t1 = click_task(seed=42, difficulty=0)
        t2 = click_task(seed=42, difficulty=0)
        assert t1.html == t2.html
        assert t1.instruction == t2.instruction

    def test_different_seeds_diverge(self):
        t1 = click_task(seed=42, difficulty=0)
        t2 = click_task(seed=99, difficulty=0)
        assert t1.metadata != t2.metadata


class TestTypeTask:
    def test_field_counts(self):
        assert type_task(seed=0, difficulty=0).metadata["num_fields"] == 1
        assert type_task(seed=0, difficulty=1).metadata["num_fields"] >= 2
        assert type_task(seed=0, difficulty=2).metadata["num_fields"] >= 3

    def test_expected_values(self):
        t = type_task(seed=42, difficulty=1)
        assert "expected" in t.metadata
        assert len(t.metadata["expected"]) >= 2


class TestSearchTask:
    def test_generates_valid_task(self):
        t = search_task(seed=42, difficulty=0)
        assert t.env_id == "WebSearch-v0"
        assert "query" in t.metadata
        assert "target_id" in t.metadata

    def test_all_difficulties(self):
        for d in range(3):
            t = search_task(seed=42, difficulty=d)
            assert t.difficulty == d


class TestNavTask:
    def test_start_differs_from_target(self):
        t = nav_task(seed=42, difficulty=0)
        assert t.metadata["start"] != t.metadata["target"]

    def test_all_difficulties(self):
        for d in range(3):
            t = nav_task(seed=42, difficulty=d)
            assert t.difficulty == d


class TestCurriculum:
    def test_generates_correct_count(self):
        tasks = curriculum(num_tasks=20, seed=42)
        assert len(tasks) == 20

    def test_balanced_env_types(self):
        tasks = curriculum(num_tasks=20, seed=42)
        env_ids = set(t.env_id for t in tasks)
        assert len(env_ids) == 4

    def test_fixed_difficulty(self):
        tasks = curriculum(num_tasks=12, seed=0, difficulty=0)
        assert all(t.difficulty == 0 for t in tasks)

    def test_deterministic(self):
        t1 = curriculum(num_tasks=10, seed=42)
        t2 = curriculum(num_tasks=10, seed=42)
        assert [t.instruction for t in t1] == [t.instruction for t in t2]
