"""Tests for the harder (v2) mock-shop task set, its generator, and the shop features it relies on."""

import json

import pytest

from browser_agent import generate_tasks_v2 as gen
from browser_agent.policy import ScriptedPolicy
from browser_agent.rollout import make_env, run_episode
from browser_agent.tasks import Task, load_tasks
from browser_agent.types import Action, ActionKind
from conftest import CONFIG_DIR, REPO_ROOT

V2_PATH = REPO_ROOT / "data" / "tasks" / "mock_shop_v2.json"
V2_RAW = json.loads(V2_PATH.read_text())
V2_TASKS = load_tasks(V2_PATH)
SPLITS = ("train", "val", "test")
FAMILIES = ("add_to_cart", "update_quantity", "remove_item", "swap_item")


def _target(task) -> tuple[str, str]:
    """The (product_id, option) a task is about, derived from its checks rather than its id."""
    expected = task.success[0].params["items"]
    initial = task.initial_state.get("cart", [])
    if task.family == "add_to_cart":
        (item,) = expected
    elif task.family == "swap_item":
        (item,) = [i for i in initial if i not in expected]  # the line that was removed
    else:
        (item,) = [i for i in initial if i not in expected]
    return item["product_id"], item["option"]


# --------------------------------------------------------------------------- generator


def test_committed_file_matches_generator():
    meta = V2_RAW["generator"]
    regenerated = gen.generate_tasks(seed=meta["seed"], val_fraction=meta["val_fraction"])
    assert regenerated == V2_RAW["tasks"], (
        "data/tasks/mock_shop_v2.json is out of date; run python -m browser_agent.generate_tasks_v2"
    )
    assert meta["held_out_variants"] == sorted(f"{p}:{o}" for p, o in gen.HELD_OUT)


def test_generator_is_deterministic_and_seed_keeps_test_fixed():
    assert gen.generate_tasks(seed=2) == gen.generate_tasks(seed=2)
    # Quantities and pairings are drawn per seed, so ids differ between seeds. What must not
    # change is which variants are test-only (the held-out set) and that every split exists.
    for seed in (0, 1):
        tasks = [Task.model_validate(t) for t in gen.generate_tasks(seed=seed)]
        assert {t.split for t in tasks} == set(SPLITS)
        assert {_target(t) for t in tasks if t.split == "test"} == set(gen.HELD_OUT)
    with pytest.raises(ValueError, match="val_fraction"):
        gen.generate_tasks(val_fraction=1.0)


# --------------------------------------------------------------------------- the v2 file


def test_every_split_covers_every_family_and_train_is_large_enough():
    for split in SPLITS:
        families = {t.family for t in V2_TASKS if t.split == split}
        assert families == set(FAMILIES), f"split {split} is missing families"
    assert sum(t.split == "train" for t in V2_TASKS) >= 100
    assert sum(t.split == "test" for t in V2_TASKS) >= 40


def test_held_out_variants_only_appear_as_test_targets():
    for task in V2_TASKS:
        target = _target(task)
        if task.split == "test":
            assert target in gen.HELD_OUT, f"{task.id}: test task targets a non-held-out variant"
        else:
            assert target not in gen.HELD_OUT, f"{task.id}: held-out variant in {task.split}"


def test_no_task_targets_or_adds_an_out_of_stock_variant():
    for task in V2_TASKS:
        for item in task.success[0].params["items"]:
            p = gen.BY_ID[item["product_id"]]
            assert item["option"] in p.in_stock(), f"{task.id}: {item} is out of stock"


def test_carts_hold_near_duplicates_and_expected_carts_follow_from_initial_state():
    sibling_distractors = 0
    for task in V2_TASKS:
        expected = task.success[0].params["items"]
        initial = task.initial_state.get("cart", [])
        lines = [(i["product_id"], i["option"]) for i in initial]
        assert len(lines) == len(set(lines)), f"{task.id}: duplicate cart line"
        target_product, _ = _target(task)
        for i in initial:
            other = gen.BY_ID[i["product_id"]]
            # Every distractor is in the same category as the target: similar names on purpose.
            assert other.category == gen.BY_ID[target_product].category, task.id
            if other.id == target_product and (i["product_id"], i["option"]) != _target(task):
                sibling_distractors += 1
        if task.family == "add_to_cart":
            assert initial == [] and len(expected) == 1
        elif task.family == "remove_item":
            assert len(expected) == len(initial) - 1 and all(i in initial for i in expected)
        elif task.family == "update_quantity":
            assert len(expected) == len(initial)
            assert len([i for i in initial if i not in expected]) == 1
        else:  # swap_item: one line removed, one new line added
            removed = [i for i in initial if i not in expected]
            added = [i for i in expected if i not in initial]
            assert len(removed) == 1 and len(added) == 1
            assert added[0]["product_id"] != removed[0]["product_id"]
    assert sibling_distractors > 20  # many carts contain another variant of the same product


def test_intents_are_varied():
    openers = {t.intent.split()[0] for t in V2_TASKS if t.family == "add_to_cart"}
    assert len(openers) >= 3
    assert any("instead" in t.intent for t in V2_TASKS if t.family == "swap_item")


def test_search_queries_return_several_hits():
    """Every search term in the demos matches more than one product, so the agent has to pick."""
    for p in gen.CATALOG:
        words = p.search.lower().split()
        hits = [
            q for q in gen.CATALOG if any(w in q.name.lower() or w in q.category for w in words)
        ]
        assert p in hits, f"{p.id}: its own search term doesn't find it"
        assert len(hits) >= 2, f"{p.id}: search {p.search!r} returns only one product"


# --------------------------------------------------------------------------- browser


@pytest.fixture(scope="module")
def env_and_cfg():
    from browser_agent.config import load_config

    cfg = load_config(
        CONFIG_DIR / "base.yaml", [f"tasks.path={V2_PATH}", "env.settle_ms=0"], env_file=None
    )
    env = make_env(cfg)
    yield env, cfg
    env.close()


@pytest.mark.browser
def test_catalog_matches_mock_shop_page(env_and_cfg):
    env, _ = env_and_cfg
    env.reset(V2_TASKS[0])
    page_catalog = env.page.evaluate(
        "() => CATALOG.map(p => [p.id, p.name, p.category, p.optionName, p.options, p.outOfStock])"
    )
    ours = [
        [p.id, p.name, p.category, p.option_name, list(p.options), list(p.out_of_stock)]
        for p in gen.CATALOG
    ]
    assert page_catalog == ours


@pytest.mark.browser
def test_out_of_stock_option_cannot_be_added(env_and_cfg):
    """Picking an out-of-stock variant fails at the dropdown, so the agent must recover."""
    env, _ = env_and_cfg
    env.reset(V2_TASKS[0])
    env.page.goto(env.page.url.split("#")[0] + "#product/travel_mug")
    obs = env.observe()
    color = next(e for e in obs.elements if e.label == "Color")
    assert "White (out of stock)" in color.options
    result = env.step(Action(kind=ActionKind.TYPE, element_id=color.id, text="White"))
    assert result.error is not None  # the exact label is "White (out of stock)"
    assert env.get_state()["cart"] == []


@pytest.mark.browser
def test_listing_add_to_cart_is_a_distractor(env_and_cfg):
    """The listing-page button only opens the product page with a notice, like Magento."""
    env, _ = env_and_cfg
    env.reset(V2_TASKS[0])
    search = next(e for e in env.observe().elements if e.label == "Search")
    result = env.step(Action(kind=ActionKind.TYPE, element_id=search.id, text="mug", submit=True))
    links = [e.label for e in result.observation.elements if e.role == "link"]
    assert {"Ceramic Coffee Mug", "Ceramic Travel Mug", "Coffee Mug Set"} <= set(links)
    quick = [e for e in result.observation.elements if e.label == "Add to Cart"]
    assert len(quick) == 3
    result = env.step(Action(kind=ActionKind.CLICK, element_id=quick[1].id))
    state = env.get_state()
    assert state["page"] == "product/travel_mug" and state["cart"] == []
    assert any("choose a color" in e.lower() for e in result.observation.errors)


@pytest.mark.browser
def test_clear_cart_and_move_to_wishlist_change_the_cart(env_and_cfg):
    env, _ = env_and_cfg
    task = next(t for t in V2_TASKS if t.family == "remove_item")
    env.reset(task)
    env.page.goto(env.page.url.split("#")[0] + "#cart")
    obs = env.observe()
    move = next(e for e in obs.elements if e.label.startswith("Move "))
    env.step(Action(kind=ActionKind.CLICK, element_id=move.id))
    state = env.get_state()
    assert len(state["cart"]) == len(task.initial_state["cart"]) - 1
    assert len(state["wishlist"]) == 1
    clear = next(e for e in env.observe().elements if e.label == "Clear Shopping Cart")
    env.step(Action(kind=ActionKind.CLICK, element_id=clear.id))
    assert env.get_state()["cart"] == []


@pytest.mark.browser
@pytest.mark.parametrize("task", V2_TASKS, ids=lambda t: t.id)
def test_every_generated_demo_succeeds(env_and_cfg, task):
    env, cfg = env_and_cfg
    traj = run_episode(env, ScriptedPolicy(cfg), task, cfg)
    errors = [s.error for s in traj.steps if s.error]
    assert traj.success, f"errors={errors} final_state={traj.final_state}"
    assert not errors
    assert traj.terminated == "stop"
    assert set(traj.subgoals_hit) == {s.id for s in task.subgoals}
