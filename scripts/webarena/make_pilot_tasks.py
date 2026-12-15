"""Build a small cart-task set on the live WebArena shopping site for the pilot.

    python scripts/webarena/make_pilot_tasks.py --url http://localhost:7770 \\
        --container webarena-shopping --out data/tasks/webarena_pilot.json

Candidates come from the site's MySQL database (in-stock, searchable products with exactly one
radio-button option such as Color). A product is kept only if a short search query built from
its name brings it into the agent's observation of the search results, so every scripted demo
is possible within the element budget. Families follow the mock shop's: ``add_to_cart``
(start on the home page, empty cart), ``update_quantity`` and ``remove_item`` (start on the
cart page with the product already in it). Every task is in the ``--split`` split (``test`` by
default). For training sets, ``--exclude`` skips the products of other task files (e.g. the
test set), and ``--prefix`` keeps task ids distinct:

    python scripts/webarena/make_pilot_tasks.py --split train --prefix wa_train --seed 1 \
        --exclude data/tasks/webarena_pilot.json --add 120 --update 40 --remove 40 --out train.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import subprocess
import sys

from playwright.sync_api import sync_playwright

from browser_agent.config import load_config
from browser_agent.observe import observe

SQL = r"""
SELECT e.entity_id, url.value, nm.value, ot.title,
  (SELECT GROUP_CONCAT(DISTINCT tt.title ORDER BY v.sort_order SEPARATOR '|')
     FROM catalog_product_option_type_value v
     JOIN catalog_product_option_type_title tt ON tt.option_type_id = v.option_type_id
    WHERE v.option_id = o.option_id)
FROM catalog_product_entity e
JOIN catalog_product_option o ON o.product_id = e.entity_id AND o.type = 'radio'
JOIN catalog_product_option_title ot ON ot.option_id = o.option_id AND ot.store_id = 0
JOIN catalog_product_entity_varchar url ON url.entity_id = e.entity_id AND url.store_id = 0
  AND url.attribute_id = (SELECT attribute_id FROM eav_attribute
                           WHERE attribute_code = 'url_key' AND entity_type_id = 4)
JOIN catalog_product_entity_varchar nm ON nm.entity_id = e.entity_id AND nm.store_id = 0
  AND nm.attribute_id = (SELECT attribute_id FROM eav_attribute
                          WHERE attribute_code = 'name' AND entity_type_id = 4)
JOIN cataloginventory_stock_item s ON s.product_id = e.entity_id AND s.is_in_stock = 1
WHERE e.entity_id IN (SELECT product_id FROM catalog_product_option
                      GROUP BY product_id HAVING COUNT(*) = 1)
  AND CHAR_LENGTH(nm.value) < 90
ORDER BY RAND({seed}) LIMIT {limit};
"""


def candidates(container: str, seed: int, limit: int) -> list[dict]:
    out = subprocess.run(
        [
            *shlex.split(os.environ.get("DOCKER", "docker")),
            "exec",
            container,
            "mysql",
            "-u",
            "magentouser",
            "-pMyPassword",
            "magentodb",
            "-N",
            "-B",
            "-e",
            SQL.format(seed=seed, limit=limit),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = []
    for line in out.splitlines():
        _id, key, name, opt_title, values = line.split("\t")
        vals = [v for v in values.split("|") if v and v != "NULL"]
        if 2 <= len(vals) <= 5 and all(len(v) <= 30 for v in vals):
            rows.append({"key": key, "name": name, "option_title": opt_title, "values": vals})
    return rows


def short_name(name: str, words: int = 6) -> str:
    return " ".join(re.sub(r"[,()\[\]|]+", " ", name).split()[:words])


def query_for(name: str, n: int) -> str:
    return " ".join(re.sub(r"[^A-Za-z0-9 ]+", " ", name).lower().split()[:n])


def findable(page, cfg, base: str, query: str, label_prefix: str) -> bool:
    page.goto(f"{base}/catalogsearch/result/?q={query}")
    obs = observe(page, cfg.observation)
    return any(e.role == "link" and e.label.startswith(label_prefix) for e in obs.elements)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:7770")
    ap.add_argument("--container", default="webarena-shopping")
    ap.add_argument("--out", default="data/tasks/webarena_pilot.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--add", type=int, default=8, help="add_to_cart tasks")
    ap.add_argument("--update", type=int, default=3, help="update_quantity tasks")
    ap.add_argument("--remove", type=int, default=3, help="remove_item tasks")
    ap.add_argument("--split", default="test", help="split of every task (train, val or test)")
    ap.add_argument("--prefix", default="wa", help="task id prefix")
    ap.add_argument("--exclude", nargs="*", default=[], help="task files whose products to skip")
    args = ap.parse_args(argv)
    excluded = set()
    for path in args.exclude:
        for t in json.load(open(path))["tasks"]:
            items = list(t.get("initial_state", {}).get("cart", []))
            items += [i for c in t["success"] for i in c.get("items", [])]
            excluded |= {i["product_id"] for i in items}
    base = args.url.rstrip("/")
    cfg = load_config("experiments/configs/base.yaml")
    rng = random.Random(args.seed)
    need = args.add + args.update + args.remove

    chosen = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.route("**/*", lambda r: r.continue_() if base in r.request.url else r.abort())
        for c in candidates(args.container, args.seed, limit=12 * need):
            if len(chosen) >= need:
                break
            if c["key"] in excluded:
                continue
            prefix = c["name"][:40]
            for n in (3, 4, 5):
                q = query_for(c["name"], n)
                if len(q) >= 6 and findable(page, cfg, base, q, prefix):
                    chosen.append({**c, "query": q, "prefix": prefix})
                    print(f"ok   {q!r:45} -> {c['name'][:60]}", file=sys.stderr)
                    break
            else:
                print(f"skip {c['name'][:60]}", file=sys.stderr)
        browser.close()
    if len(chosen) < need:
        print(f"only {len(chosen)} of {need} products were findable", file=sys.stderr)

    tasks = []
    for i, c in enumerate(chosen):
        key, opt = c["key"], rng.choice(c["values"])
        product = short_name(c["name"])
        if i < args.add:
            qty = rng.choice([1, 2, 3])
            item = {"product_id": key, "option": opt, "quantity": qty}
            tasks.append(
                {
                    "id": f"{args.prefix}_add_{i:02d}",
                    "family": "add_to_cart",
                    "split": args.split,
                    "intent": f'Add {qty} of the "{product}" with {c["option_title"]} "{opt}" '
                    "to my cart.",
                    "start_path": "/",
                    "success": [{"check": "cart_exact", "items": [item]}],
                    "subgoals": [
                        {
                            "id": "searched",
                            "check": "search_contains",
                            "text": c["query"].split()[0],
                        },
                        {"id": "on_product", "check": "page_is", "route": f"/{key}.html"},
                        {"id": "in_cart", "check": "cart_contains", "product_id": key},
                    ],
                    "demo": [
                        {
                            "action": "type",
                            "target": "Search",
                            "role": "combobox",
                            "text": c["query"],
                            "submit": True,
                        },
                        {"action": "click", "target": c["prefix"], "role": "link"},
                        {"action": "click", "target": opt, "role": "radio"},
                        {"action": "type", "target": "Qty", "text": str(qty)},
                        {"action": "click", "target": "Add to Cart", "role": "button"},
                        {"action": "stop", "answer": "done"},
                    ],
                }
            )
        elif i < args.add + args.update:
            new_qty = rng.choice([2, 3, 4])
            start = {"product_id": key, "option": opt, "quantity": 1}
            tasks.append(
                {
                    "id": f"{args.prefix}_update_{i:02d}",
                    "family": "update_quantity",
                    "split": args.split,
                    "intent": f'Change the quantity of the "{product}" in my cart to {new_qty}.',
                    "start_path": "/checkout/cart/",
                    "initial_state": {"cart": [start]},
                    "success": [{"check": "cart_exact", "items": [{**start, "quantity": new_qty}]}],
                    "subgoals": [
                        {
                            "id": "qty_set",
                            "check": "cart_quantity",
                            "product_id": key,
                            "quantity": new_qty,
                        }
                    ],
                    "demo": [
                        {"action": "type", "target": "Qty", "text": str(new_qty)},
                        {"action": "click", "target": "Update Shopping Cart", "role": "button"},
                        {"action": "stop", "answer": "done"},
                    ],
                }
            )
        else:
            start = {"product_id": key, "option": opt, "quantity": 1}
            tasks.append(
                {
                    "id": f"{args.prefix}_remove_{i:02d}",
                    "family": "remove_item",
                    "split": args.split,
                    "intent": f'Remove the "{product}" from my cart.',
                    "start_path": "/checkout/cart/",
                    "initial_state": {"cart": [start]},
                    "success": [{"check": "cart_exact", "items": []}],
                    "subgoals": [
                        {"id": "removed", "check": "cart_not_contains", "product_id": key}
                    ],
                    "demo": [
                        {"action": "click", "target": "Remove item", "role": "link"},
                        {"action": "stop", "answer": "done"},
                    ],
                }
            )
    with open(args.out, "w") as f:
        json.dump({"version": "webarena_pilot", "site": base, "tasks": tasks}, f, indent=2)
        f.write("\n")
    print(f"wrote {len(tasks)} tasks to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
