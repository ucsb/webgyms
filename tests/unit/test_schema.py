"""Unit tests for schema.py — LLM action parsing."""

from webgyms.schema import parse_action, action_schema_prompt
from webgyms.actions import BASIC, ALL


VIEWPORT = (1280, 800)


class TestActionSchemaPrompt:
    def test_contains_actions(self):
        prompt = action_schema_prompt(BASIC)
        assert "page.click" in prompt
        assert "browser.goto" in prompt
        assert "done" in prompt

    def test_uses_paramdef_names(self):
        prompt = action_schema_prompt(BASIC)
        assert '"key"' in prompt      # page.press
        assert '"url"' in prompt      # browser.goto
        assert '"result"' in prompt   # done

    def test_param_types(self):
        prompt = action_schema_prompt(BASIC)
        assert "int" in prompt
        assert "str" in prompt


class TestParseAction:
    def test_valid_click(self):
        result = parse_action(
            '{"action": "page.click", "params": {"x": 640, "y": 400}}',
            BASIC, VIEWPORT,
        )
        assert result["type"] == BASIC["page.click"].id
        assert result["x"] == 640
        assert result["y"] == 400

    def test_type_action(self):
        result = parse_action(
            '{"action": "page.type", "params": {"text": "hello"}}',
            BASIC, VIEWPORT,
        )
        assert result["text"] == "hello"

    def test_press_with_key_param(self):
        result = parse_action(
            '{"action": "page.press", "params": {"key": "Enter"}}',
            BASIC, VIEWPORT,
        )
        assert result["text"] == "Enter"

    def test_goto_with_url_param(self):
        result = parse_action(
            '{"action": "browser.goto", "params": {"url": "https://google.com"}}',
            BASIC, VIEWPORT,
        )
        assert result["text"] == "https://google.com"

    def test_with_thought_field(self):
        result = parse_action(
            '{"thought": "I should click", "action": "page.click", "params": {"x": 100, "y": 200}}',
            BASIC, VIEWPORT,
        )
        assert result["x"] == 100
        assert result["y"] == 200

    def test_code_block_wrapper(self):
        result = parse_action(
            '```json\n{"action": "page.click", "params": {"x": 50, "y": 50}}\n```',
            BASIC, VIEWPORT,
        )
        assert result["x"] == 50

    def test_invalid_json_returns_noop(self):
        result = parse_action("not json at all", BASIC, VIEWPORT)
        assert BASIC[result["type"]].name in ("noop", "done")

    def test_unknown_action_returns_noop(self):
        result = parse_action(
            '{"action": "nonexistent", "params": {}}',
            BASIC, VIEWPORT,
        )
        assert BASIC[result["type"]].name in ("noop", "done")

    def test_coordinate_clamping(self):
        result = parse_action(
            '{"action": "page.click", "params": {"x": 2000, "y": 1500}}',
            BASIC, VIEWPORT,
        )
        assert 0 <= result["x"] < 1280
        assert 0 <= result["y"] < 800

    def test_drag_extra_params(self):
        result = parse_action(
            '{"action": "page.drag", "params": {"x": 100, "y": 100, "to_x": 500, "to_y": 500}}',
            ALL, VIEWPORT,
        )
        assert result.get("to_x") == 500
        assert result.get("to_y") == 500

    def test_scroll_delta_param(self):
        result = parse_action(
            '{"action": "page.scroll", "params": {"x": 640, "y": 400, "delta": 300}}',
            BASIC, VIEWPORT,
        )
        # delta is int type, extracted as extra param
        assert result["type"] == BASIC["page.scroll"].id

    def test_empty_params(self):
        result = parse_action(
            '{"action": "page.click", "params": {}}',
            BASIC, VIEWPORT,
        )
        assert result["x"] == 0
        assert result["y"] == 0
