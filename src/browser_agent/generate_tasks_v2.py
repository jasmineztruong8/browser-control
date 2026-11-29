"""Generate the harder (v2) mock-shop task set with deterministic train/validation/test splits.

Command line::

    python -m browser_agent.generate_tasks_v2 --out data/tasks/mock_shop_v2.json

Why a v2: after SFT on the v1 tasks the model solved every task, including the held-out variants,
and sampled RL rollouts had no reward variance. The v1 shop made that easy: five products, one
search hit per query, nothing that could go wrong. v2 targets the properties RL is meant to help
with, mirroring a real Magento store like WebArena's:

- **Discrimination.** 18 products in 4 categories with similar names, and search queries chosen
  to return several hits (``mug`` matches three products). Carts hold near-duplicates (same
  category, or another variant of the same product) that must be left alone.
- **Distractor controls.** Listing-page "Add to Cart" buttons that only open the product page,
  Add to Wish List / Compare, Move to Wish List, Clear Shopping Cart, discount code, checkout,
  sort control. Wrong clicks are mostly recoverable; some (Clear Shopping Cart) are not.
- **Recovery.** Some variants are out of stock: choosing one fails and the error must be read.
  The demos never hit these, so SFT never sees recovery.
- **Longer horizons.** A ``swap_item`` family: remove one cart line, then search for, configure
  and add a different product (7 steps).
- **Varied wording.** Several intent templates per family, picked deterministically per task.

Splits work as in v1 (``generate_tasks.py``): the variants in ``HELD_OUT`` are only ever test
targets; everything else is hashed into train/val by seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from browser_agent.generate_tasks import _demo, _item, _slug
from browser_agent.tasks import Task

DEFAULT_OUT = "data/tasks/mock_shop_v2.json"
DEFAULT_SEED = 0
DEFAULT_VAL_FRACTION = 0.15


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    option_name: str
    options: tuple[str, ...]
    search: str  # a generic query that returns this product among several hits
    singular: str  # intent phrase for one item, with {option} / {option_lower}
    plural: str
    out_of_stock: tuple[str, ...] = field(default_factory=tuple)

    def in_stock(self) -> tuple[str, ...]:
        return tuple(o for o in self.options if o not in self.out_of_stock)


# Mirrors CATALOG in env/fixtures/mock_shop.html (a test checks they match).
CATALOG: tuple[Product, ...] = (
    Product(
        "mug",
        "Ceramic Coffee Mug",
        "drinkware",
        "Color",
        ("Blue", "Red", "Green"),
        "mug",
        "{option_lower} Ceramic Coffee Mug",
        "{option_lower} Ceramic Coffee Mugs",
    ),
    Product(
        "travel_mug",
        "Ceramic Travel Mug",
        "drinkware",
        "Color",
        ("Black", "White", "Blue"),
        "mug",
        "{option_lower} Ceramic Travel Mug",
        "{option_lower} Ceramic Travel Mugs",
        ("White",),
    ),
    Product(
        "mug_set",
        "Coffee Mug Set",
        "drinkware",
        "Pack",
        ("2-pack", "4-pack"),
        "coffee mug",
        "Coffee Mug Set ({option})",
        "Coffee Mug Sets ({option})",
    ),
    Product(
        "tumbler",
        "Insulated Coffee Tumbler",
        "drinkware",
        "Color",
        ("Silver", "Black"),
        "coffee",
        "{option_lower} Insulated Coffee Tumbler",
        "{option_lower} Insulated Coffee Tumblers",
    ),
    Product(
        "bottle",
        "Steel Water Bottle",
        "drinkware",
        "Size",
        ("500 ml", "1 L"),
        "water bottle",
        "{option} Steel Water Bottle",
        "{option} Steel Water Bottles",
    ),
    Product(
        "plastic_bottle",
        "Plastic Water Bottle",
        "drinkware",
        "Size",
        ("500 ml", "750 ml", "1 L"),
        "bottle",
        "{option} Plastic Water Bottle",
        "{option} Plastic Water Bottles",
        ("750 ml",),
    ),
    Product(
        "tshirt",
        "Cotton T-Shirt",
        "apparel",
        "Size",
        ("S", "M", "L"),
        "shirt",
        "Cotton T-Shirt in size {option}",
        "Cotton T-Shirts in size {option}",
    ),
    Product(
        "longsleeve",
        "Cotton Long-Sleeve Shirt",
        "apparel",
        "Size",
        ("S", "M", "L", "XL"),
        "cotton shirt",
        "Cotton Long-Sleeve Shirt in size {option}",
        "Cotton Long-Sleeve Shirts in size {option}",
    ),
    Product(
        "polo",
        "Pique Polo Shirt",
        "apparel",
        "Size",
        ("M", "L", "XL"),
        "shirt",
        "Pique Polo Shirt in size {option}",
        "Pique Polo Shirts in size {option}",
        ("XL",),
    ),
    Product(
        "hoodie",
        "Fleece Hoodie",
        "apparel",
        "Size",
        ("S", "M", "L"),
        "apparel",
        "Fleece Hoodie in size {option}",
        "Fleece Hoodies in size {option}",
    ),
    Product(
        "headphones",
        "Wireless Headphones",
        "electronics",
        "Color",
        ("Black", "White"),
        "headphones",
        "pair of {option_lower} Wireless Headphones",
        "pairs of {option_lower} Wireless Headphones",
    ),
    Product(
        "wired_headphones",
        "Wired Headphones",
        "electronics",
        "Color",
        ("Black", "Red"),
        "headphones",
        "pair of {option_lower} Wired Headphones",
        "pairs of {option_lower} Wired Headphones",
    ),
    Product(
        "earbuds",
        "Wireless Earbuds",
        "electronics",
        "Color",
        ("Black", "White", "Blue"),
        "wireless",
        "pair of {option_lower} Wireless Earbuds",
        "pairs of {option_lower} Wireless Earbuds",
        ("Blue",),
    ),
    Product(
        "speaker",
        "Bluetooth Speaker",
        "electronics",
        "Color",
        ("Black", "Teal"),
        "electronics",
        "{option_lower} Bluetooth Speaker",
        "{option_lower} Bluetooth Speakers",
    ),
    Product(
        "notebook",
        "Spiral Notebook",
        "stationery",
        "Pack",
        ("1-pack", "3-pack"),
        "notebook",
        "Spiral Notebook {option}",
        "Spiral Notebook {option}s",
    ),
    Product(
        "hardcover_notebook",
        "Hardcover Notebook",
        "stationery",
        "Size",
        ("A5", "A4"),
        "notebook",
        "{option} Hardcover Notebook",
        "{option} Hardcover Notebooks",
    ),
    Product(
        "sticky_notes",
        "Sticky Notes",
        "stationery",
        "Pack",
        ("3-pack", "6-pack"),
        "stationery",
        "Sticky Notes {option}",
        "Sticky Notes {option}s",
        ("6-pack",),
    ),
    Product(
        "pens",
        "Gel Pens",
        "stationery",
        "Pack",
        ("5-pack", "10-pack"),
        "stationery",
        "Gel Pens {option}",
        "Gel Pens {option}s",
    ),
)
BY_ID = {p.id: p for p in CATALOG}

# Test-only targets: one in-stock option on about half the products, every category covered.
HELD_OUT: frozenset[tuple[str, str]] = frozenset(
    {
        ("mug", "Green"),
        ("travel_mug", "Blue"),
        ("plastic_bottle", "1 L"),
        ("tshirt", "L"),
        ("longsleeve", "XL"),
        ("earbuds", "White"),
        ("speaker", "Teal"),
        ("hardcover_notebook", "A4"),
        ("pens", "10-pack"),
    }
)

QUANTITIES = (1, 2, 3, 4, 5)
_NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}

ADD_TEMPLATES = (
    "Add {n} {phrase} to the cart.",
    "Put {n} {phrase} in my cart.",
    "I need {n} {phrase}. Add {them} to the shopping cart.",
)
UPDATE_TEMPLATES = (
    "Change the quantity of {label} in the cart to {t}.",
    "Update my cart so it has {t} of the {label}.",
    "Set the quantity of the {label} in my shopping cart to {t}.",
)
UPDATE_SUFFIX = (" Leave the other items unchanged.", " Don't change anything else.", "")
REMOVE_TEMPLATES = (
    "Remove the {label} from the cart and keep everything else.",
    "Take the {label} out of my cart. Leave the rest.",
    "Delete the {label} from the shopping cart; keep the other items.",
)
SWAP_TEMPLATES = (
    "Replace the {old} in the cart with {n} {phrase}.",
    "Remove the {old} from my cart and add {n} {phrase} instead.",
    "Swap the {old} in the shopping cart for {n} {phrase}.",
)


# --------------------------------------------------------------------------- helpers


def _variants() -> list[tuple[Product, str]]:
    return [(p, o) for p in CATALOG for o in p.in_stock()]


def _label(product: Product, option: str) -> str:
    return f"{product.name} ({option})"


def _phrase(product: Product, option: str, quantity: int) -> str:
    template = product.singular if quantity == 1 else product.plural
    return template.format(option=option, option_lower=option.lower())


def _pick(rng: random.Random, templates: tuple[str, ...]) -> str:
    return rng.choice(templates)


def _rng(seed: int, *parts: Any) -> random.Random:
    return random.Random(":".join(str(p) for p in (seed, *parts)))


def _distractors(
    rng: random.Random,
    product: Product,
    option: str,
    count: int,
    *,
    sibling: bool,
    exclude: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Cart lines that must be left alone. Prefer the same category (similar names); with
    ``sibling`` the first distractor is another in-stock variant of the *same* product, so the
    agent has to read the option in the cart label, not just the product name."""
    out: list[dict[str, Any]] = []
    siblings = [o for o in product.in_stock() if o != option]
    if sibling and siblings:
        out.append(_item(product, rng.choice(siblings), rng.choice((1, 2))))
    pool = [
        (p, o)
        for p, o in _variants()
        if p.id != product.id and p.category == product.category and (p.id, o) not in HELD_OUT
    ]
    rng.shuffle(pool)
    used = {product.id, *exclude}
    for p, o in pool:
        if len(out) >= count:
            break
        if p.id in used:
            continue
        used.add(p.id)
        out.append(_item(p, o, rng.choice((1, 2))))
    return out[:count]


def _split(task_id: str, target: tuple[str, str], seed: int, val_fraction: float) -> str:
    if target in HELD_OUT:
        return "test"
    digest = hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()
    return "val" if int(digest, 16) % 10_000 < val_fraction * 10_000 else "train"


def _add_steps(product: Product, option: str, quantity: int) -> list[dict[str, Any]]:
    steps = [
        {"action": "type", "target": "Search", "text": product.search, "submit": True},
        {"action": "click", "target": product.name, "role": "link"},
        {"action": "type", "target": product.option_name, "text": option},
    ]
    if quantity != 1:
        steps.append({"action": "type", "target": "Quantity", "text": str(quantity)})
    steps.append({"action": "click", "target": "Add to Cart"})
    return steps


def _add_subgoals(product: Product, option: str, prefix: str = "") -> list[dict[str, Any]]:
    return [
        {"id": f"{prefix}searched", "check": "search_contains", "text": product.search},
        {"id": f"{prefix}on_product_page", "check": "page_is", "route": f"product/{product.id}"},
        {
            "id": f"{prefix}product_in_cart",
            "check": "cart_contains",
            "product_id": product.id,
            "option": option,
        },
    ]


# --------------------------------------------------------------------------- families


def _add_to_cart(seed: int, product: Product, option: str, quantity: int) -> dict[str, Any]:
    rng = _rng(seed, "add", product.id, option, quantity)
    n = _NUMBER_WORDS.get(quantity, str(quantity))
    intent = _pick(rng, ADD_TEMPLATES).format(
        n=n, phrase=_phrase(product, option, quantity), them="it" if quantity == 1 else "them"
    )
    return {
        "id": f"add_{product.id}_{_slug(option)}_x{quantity}",
        "family": "add_to_cart",
        "intent": intent,
        "success": [{"check": "cart_exact", "items": [_item(product, option, quantity)]}],
        "subgoals": _add_subgoals(product, option),
        "demo": _demo(*_add_steps(product, option, quantity), {"action": "stop"}),
    }


def _update_quantity(
    seed: int,
    product: Product,
    option: str,
    start: int,
    target: int,
    distractors: int,
    sibling: bool,
) -> dict[str, Any]:
    rng = _rng(seed, "update", product.id, option, start, target)
    label = _label(product, option)
    cart = [_item(product, option, start)] + _distractors(
        rng, product, option, distractors, sibling=sibling
    )
    rng.shuffle(cart)
    intent = _pick(rng, UPDATE_TEMPLATES).format(label=label, t=target)
    if len(cart) > 1:
        intent += _pick(rng, UPDATE_SUFFIX)
    expected = [
        dict(i, quantity=target) if (i["product_id"], i["option"]) == (product.id, option) else i
        for i in cart
    ]
    return {
        "id": f"update_{product.id}_{_slug(option)}_{start}_to_{target}",
        "family": "update_quantity",
        "intent": intent,
        "initial_state": {"cart": cart},
        "success": [{"check": "cart_exact", "items": expected}],
        "subgoals": [
            {"id": "on_cart_page", "check": "page_is", "route": "cart"},
            {
                "id": "quantity_updated",
                "check": "cart_quantity",
                "product_id": product.id,
                "option": option,
                "quantity": target,
            },
        ],
        "demo": _demo(
            {"action": "click", "target": "Cart", "role": "link"},
            {"action": "type", "target": f"Quantity for {label}", "text": str(target)},
            {"action": "click", "target": f"Update {label}"},
            {"action": "stop"},
        ),
    }


def _remove_item(
    seed: int, product: Product, option: str, distractors: int, sibling: bool
) -> dict[str, Any]:
    rng = _rng(seed, "remove", product.id, option, distractors)
    label = _label(product, option)
    cart = [_item(product, option, rng.choice((1, 2)))] + _distractors(
        rng, product, option, distractors, sibling=sibling
    )
    rng.shuffle(cart)
    expected = [i for i in cart if (i["product_id"], i["option"]) != (product.id, option)]
    return {
        "id": f"remove_{product.id}_{_slug(option)}_from_{len(cart)}",
        "family": "remove_item",
        "intent": _pick(rng, REMOVE_TEMPLATES).format(label=label),
        "initial_state": {"cart": cart},
        "success": [{"check": "cart_exact", "items": expected}],
        "subgoals": [
            {"id": "on_cart_page", "check": "page_is", "route": "cart"},
            {
                "id": "target_removed",
                "check": "cart_not_contains",
                "product_id": product.id,
                "option": option,
            },
        ],
        "demo": _demo(
            {"action": "click", "target": "Cart", "role": "link"},
            {"action": "click", "target": f"Remove {label}"},
            {"action": "stop"},
        ),
    }


def _swap_item(
    seed: int, old: Product, old_option: str, new: Product, new_option: str, quantity: int
) -> dict[str, Any]:
    """Remove ``old`` from the cart, then search for, configure and add ``new``."""
    rng = _rng(seed, "swap", old.id, old_option, new.id, new_option)
    old_label = _label(old, old_option)
    # The product being added must not already be in the cart, or the add would merge into it.
    cart = [_item(old, old_option, rng.choice((1, 2)))] + _distractors(
        rng, old, old_option, 1, sibling=False, exclude=frozenset({new.id})
    )
    rng.shuffle(cart)
    expected = [i for i in cart if (i["product_id"], i["option"]) != (old.id, old_option)]
    expected.append(_item(new, new_option, quantity))
    n = _NUMBER_WORDS.get(quantity, str(quantity))
    return {
        "id": f"swap_{old.id}_{_slug(old_option)}_for_{new.id}_{_slug(new_option)}_x{quantity}",
        "family": "swap_item",
        "intent": _pick(rng, SWAP_TEMPLATES).format(
            old=old_label, n=n, phrase=_phrase(new, new_option, quantity)
        ),
        "initial_state": {"cart": cart},
        "success": [{"check": "cart_exact", "items": expected}],
        "subgoals": [
            {"id": "on_cart_page", "check": "page_is", "route": "cart"},
            {
                "id": "target_removed",
                "check": "cart_not_contains",
                "product_id": old.id,
                "option": old_option,
            },
            *_add_subgoals(new, new_option),
        ],
        "demo": _demo(
            {"action": "click", "target": "Cart", "role": "link"},
            {"action": "click", "target": f"Remove {old_label}"},
            *_add_steps(new, new_option, quantity),
            {"action": "stop"},
        ),
    }


# --------------------------------------------------------------------------- entry points


def generate_tasks(
    seed: int = DEFAULT_SEED, val_fraction: float = DEFAULT_VAL_FRACTION
) -> list[dict[str, Any]]:
    """Enumerate every task with its split assigned. Deterministic for a given seed."""
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    specs: list[tuple[dict[str, Any], tuple[str, str]]] = []
    variants = _variants()

    for product, option in variants:
        rng = _rng(seed, "plan", product.id, option)
        for quantity in sorted(rng.sample(QUANTITIES, 2)):
            specs.append((_add_to_cart(seed, product, option, quantity), (product.id, option)))

        # Two update cases with different (start, target) pairs: one with a sibling variant of
        # the same product in the cart, one with two other same-category products.
        first = tuple(rng.sample(QUANTITIES, 2))
        second = first
        while second == first:
            second = tuple(rng.sample(QUANTITIES, 2))
        for (start, target), distractors, sibling in ((first, 1, True), (second, 2, False)):
            task = _update_quantity(seed, product, option, start, target, distractors, sibling)
            specs.append((task, (product.id, option)))

        specs.append((_remove_item(seed, product, option, 2, sibling=True), (product.id, option)))

    # swap_item: for half the variants, swap for a different product in the same category.
    for product, option in variants:
        rng = _rng(seed, "swap-plan", product.id, option)
        if rng.random() >= 0.5:
            continue
        pool = [
            (p, o)
            for p, o in variants
            if p.id != product.id and p.category == product.category and (p.id, o) not in HELD_OUT
        ]
        new, new_option = rng.choice(pool)
        quantity = rng.choice((1, 2))
        task = _swap_item(seed, product, option, new, new_option, quantity)
        specs.append((task, (product.id, option)))

    tasks: list[dict[str, Any]] = []
    for task, target in specs:
        split = _split(task["id"], target, seed, val_fraction)
        ordered = {"id": task["id"], "family": task["family"], "split": split}
        ordered.update({k: v for k, v in task.items() if k not in ordered})
        Task.model_validate(ordered)
        tasks.append(ordered)

    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise RuntimeError(f"generated duplicate task ids: {dupes}")
    return tasks


def write_task_file(
    path: str | Path, seed: int = DEFAULT_SEED, val_fraction: float = DEFAULT_VAL_FRACTION
) -> list[dict[str, Any]]:
    tasks = generate_tasks(seed, val_fraction)
    payload = {
        "description": (
            "Harder generated mock-shop tasks (v2): 18 products with similar names, multi-hit "
            "searches, out-of-stock variants, distractor controls, near-duplicate cart lines and "
            "a swap_item family. Deterministic train/val/test splits. Regenerate with: "
            "python -m browser_agent.generate_tasks_v2"
        ),
        "generator": {
            "module": "browser_agent.generate_tasks_v2",
            "seed": seed,
            "val_fraction": val_fraction,
            "held_out_variants": sorted(f"{p}:{o}" for p, o in HELD_OUT),
        },
        "tasks": tasks,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the harder (v2) mock-shop tasks.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Task file to write")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    args = parser.parse_args(argv)

    tasks = write_task_file(args.out, args.seed, args.val_fraction)
    counts: dict[str, dict[str, int]] = {}
    for t in tasks:
        counts.setdefault(t["family"], {}).setdefault(t["split"], 0)
        counts[t["family"]][t["split"]] += 1
    for family, splits in counts.items():
        row = "  ".join(f"{s}={splits.get(s, 0)}" for s in ("train", "val", "test"))
        print(f"{family:<18} {row}")
    totals = {s: sum(1 for t in tasks if t["split"] == s) for s in ("train", "val", "test")}
    print(f"{'total':<18} " + "  ".join(f"{s}={n}" for s, n in totals.items()))
    print(f"Wrote {len(tasks)} tasks to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
