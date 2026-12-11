"""Unit tests for the actions package — registry, dataclasses, ActionSpace."""

import webgyms
from webgyms.actions import (
    ParamDef, ActionDef, ACTIONS, ActionSpace,
    by_id, all_actions, describe, NUM_ACTIONS,
    ALL, BASIC, DESKTOP, MOBILE,
)


class TestParamDef:
    def test_construction(self):
        p = ParamDef(name="x", type="int")
        assert p.name == "x"
        assert p.type == "int"

    def test_frozen(self):
        p = ParamDef(name="x", type="int")
        try:
            p.name = "y"
            assert False, "Should be frozen"
        except AttributeError:
            pass


class TestActionDef:
    def test_construction(self):
        a = ActionDef(id=0, name="test", category="page",
                      params=(ParamDef("x", "int"),), description="desc")
        assert a.id == 0
        assert a.name == "test"
        assert a.category == "page"
        assert len(a.params) == 1
        assert a.params[0].name == "x"

    def test_frozen(self):
        a = ActionDef(id=0, name="test", category="page", params=(), description="desc")
        try:
            a.id = 1
            assert False, "Should be frozen"
        except AttributeError:
            pass


class TestRegistry:
    def test_total_actions(self):
        assert NUM_ACTIONS == len(set(a.name for a in all_actions()))

    def test_actions_dict_completeness(self):
        assert len(ACTIONS) == NUM_ACTIONS

    def test_all_actions_sorted(self):
        actions = all_actions()
        ids = [a.id for a in actions]
        assert ids == sorted(ids)

    def test_by_id_valid(self):
        for i in range(NUM_ACTIONS):
            a = by_id(i)
            assert a is not None
            assert a.id == i

    def test_by_id_invalid(self):
        assert by_id(999) is None

    def test_describe_output(self):
        desc = describe()
        assert "PAGE" in desc
        assert "BROWSER" in desc
        assert "CONTROL" in desc
        assert "page.click" in desc

    def test_canonical_param_names(self):
        """Param names match the LLM-facing schema."""
        assert ACTIONS["page.press"].params[0].name == "key"
        assert ACTIONS["page.hotkey"].params[0].name == "keys"
        assert ACTIONS["page.scroll"].params[2].name == "delta"
        assert ACTIONS["page.scroll_h"].params[2].name == "delta"
        assert ACTIONS["browser.goto"].params[0].name == "url"
        assert ACTIONS["browser.switch_tab"].params[0].name == "tab"
        assert ACTIONS["done"].params[0].name == "result"

    def test_param_types(self):
        click = ACTIONS["page.click"]
        assert click.params[0].type == "int"  # x
        assert click.params[1].type == "int"  # y
        press = ACTIONS["page.press"]
        assert press.params[0].type == "str"  # key

    def test_categories(self):
        for a in all_actions():
            assert a.category in ("page", "browser", "control")


class TestActionSpace:
    def test_presets(self):
        assert len(ALL) >= 45
        assert len(BASIC) == 6
        assert len(DESKTOP) == 45
        assert len(MOBILE) == 45

    def test_basic_contents(self):
        names = BASIC.names
        assert "page.click" in names
        assert "page.type" in names
        assert "page.press" in names
        assert "page.scroll" in names
        assert "browser.goto" in names
        assert "done" in names

    def test_index_by_int(self):
        assert ALL[0].name == "page.click"

    def test_index_by_name(self):
        assert ALL["page.click"].id == 0

    def test_contains_int(self):
        assert 0 in ALL
        assert -1 not in ALL

    def test_contains_str(self):
        assert "page.click" in ALL
        assert "nonexistent" not in ALL

    def test_len(self):
        assert len(ALL) == ALL.n

    def test_iter(self):
        count = sum(1 for _ in ALL)
        assert count == len(ALL)

    def test_page_property(self):
        page_actions = ALL.page
        assert len(page_actions) > 0
        assert all(a.category == "page" for a in page_actions)

    def test_browser_property(self):
        browser_actions = ALL.browser
        assert len(browser_actions) > 0
        assert all(a.category == "browser" for a in browser_actions)

    def test_custom_subset(self):
        custom = ActionSpace(names=["page.click", "page.type", "done"])
        assert len(custom) == 3
        assert custom[0].name == "page.click"
        assert custom[1].name == "page.type"
        assert custom[2].name == "done"

    def test_category_filter(self):
        page_only = ActionSpace(categories=["page"])
        assert all(a.category == "page" for a in page_only)

    def test_reindexing(self):
        """Subset ActionSpaces get local IDs starting from 0."""
        custom = ActionSpace(names=["browser.goto", "done"])
        assert custom[0].id == 0
        assert custom[1].id == 1

    def test_repr(self):
        assert str(len(ALL)) in repr(ALL)
        assert "6" in repr(BASIC)
