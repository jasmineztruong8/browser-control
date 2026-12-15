"""WebArena's shopping site (Magento 2 "One Stop Market"), self-hosted in Docker.

Set ``env.start_url`` to the site, e.g. ``${WEBARENA_SHOPPING_URL:-http://localhost:7770}``.
``scripts/webarena/start_shop.sh`` starts the WebArena-Verified image on port 7770.

Resets need no container restart: each episode gets a fresh browser context, i.e. a new guest
session with an empty cart on the server. A task's ``initial_state.cart`` is then added through
the site's own product pages before the agent starts. The state for the checks comes from
Magento's ``customer/section/load`` endpoint, in the schema ``checks.py`` expects::

    {"page": "/checkout/cart/", "last_search": "nail polish", "url": "...",
     "cart": [{"product_id": "<url key>", "option": "Pink", "quantity": 2}]}

``product_id`` is the product's URL key (the page name without ``.html``); ``option`` joins the
item's custom option values with ", " (``None`` if it has none).
"""

from __future__ import annotations

from html import unescape
from typing import Any
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Error as PlaywrightError

from browser_agent.env.playwright_env import PlaywrightEnv
from browser_agent.registry import ENVS
from browser_agent.tasks import Task
from browser_agent.types import Observation

DEFAULT_URL = "http://localhost:7770"


def url_key(url: str) -> str:
    path = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
    return path[: -len(".html")] if path.endswith(".html") else path


@ENVS.register("webarena_shop")
class WebArenaShopEnv(PlaywrightEnv):
    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        self._last_search: str | None = None

    @property
    def base_url(self) -> str:
        return (self.cfg.env.start_url or DEFAULT_URL).rstrip("/")

    def start_url(self, task: Task) -> str:
        return self.base_url + (task.start_path or "/")

    def prepare(self, task: Task) -> None:
        self._last_search = None
        for item in task.initial_state.get("cart", []):
            self._add_to_cart(item["product_id"], item.get("option"), item.get("quantity", 1))
        if task.initial_state.get("cart"):
            self._page.goto(self.start_url(task))

    def _add_to_cart(self, product_id: str, option: str | None, quantity: int) -> None:
        page = self._page
        page.goto(f"{self.base_url}/{product_id}.html")
        if option:
            # One radio option per product here, and its label can itself contain ", " (e.g.
            # 'Throw Pillow, 18.5" x 18.5"'): try the whole value before splitting it. A label
            # can also carry a price surcharge after the value, hence the prefix match.
            full = page.get_by_label(option, exact=True)
            values = [option] if full.count() else option.split(", ")
            for value in values:
                exact = page.get_by_label(value, exact=True)
                (exact if exact.count() else page.get_by_label(value)).first.check()
        page.locator("#qty").fill(str(quantity))
        page.locator("#product-addtocart-button").click()
        page.locator(".message-success").first.wait_for(timeout=15000)

    def _settle(self) -> None:
        super()._settle()
        # Add to Cart and the cart's Update/Remove run over AJAX after the page has loaded.
        try:
            self._page.wait_for_load_state("networkidle", timeout=3000)
        except PlaywrightError:
            pass

    def observe(self) -> Observation:
        # A form post (e.g. Update Shopping Cart) can still be navigating: wait and retry.
        for attempt in range(3):
            try:
                return super().observe()
            except PlaywrightError:
                if attempt == 2:
                    raise
                try:
                    self._page.wait_for_load_state("load", timeout=10000)
                except PlaywrightError:
                    pass
        raise AssertionError("unreachable")

    def get_state(self) -> dict[str, Any]:
        url = self._page.url
        parts = urlsplit(url)
        if parts.path.startswith("/catalogsearch/result"):
            q = parse_qs(parts.query).get("q")
            if q:
                self._last_search = q[0]
        cart: list[dict[str, Any]] = []
        try:
            resp = self._page.context.request.get(
                f"{self.base_url}/customer/section/load/?sections=cart"
                "&force_new_section_timestamp=true"
            )
            items = resp.json().get("cart", {}).get("items", [])
        except (PlaywrightError, ValueError):
            items = []
        for it in items:
            values = [unescape(o["value"]) for o in it.get("options") or [] if o.get("value")]
            cart.append(
                {
                    "product_id": url_key(it.get("product_url") or ""),
                    "option": ", ".join(values) or None,
                    "quantity": int(float(it.get("qty") or 0)),
                    "sku": it.get("product_sku"),
                    "name": unescape(it.get("product_name") or ""),
                }
            )
        return {"page": parts.path, "url": url, "last_search": self._last_search, "cart": cart}
