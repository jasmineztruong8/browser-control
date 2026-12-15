# Feasibility: running our agent on WebArena's shopping site on the GCP VM

**Verdict: feasible, at moderate cost.** The infrastructure fits on our existing `g2-standard-8` (1× L4) VM with a bigger disk. The software side needs a new environment class, new tasks and an observation change. The trained adapters won't transfer as they are, so expect to redo SFT and RL on the real site. Rough effort: 1–2 days to get the site running and connected, then 3–5 days for tasks, demos and observation tuning, then about the same GPU budget as the current experiments, with each RL run taking roughly 2–3× longer.

The numbers below come from our own measurements in `results/` where noted. The rest are estimates to check with a short pilot.

## 1. Infrastructure

| Item | What WebArena needs | Our VM today | Change needed |
| --- | --- | --- | --- |
| Site | One Docker container, `shopping_final_0712` (Magento 2 with MySQL and search, port 7770) | Docker likely already on the Deep Learning VM image (check this) | `docker load` and `docker run`, then set the base URL to `http://localhost:7770` |
| Disk | Image tar plus the loaded image. That's tens of GB; the exact size wasn't confirmed (see note) | 150 GB, of which about 15 GB is CUDA, the venv and the model | Raise `DISK_GB` to about 250, or delete the tar after `docker load` |
| RAM | Magento, MySQL and the search engine: roughly 4–8 GB | 32 GB; the model runs on the GPU | None |
| CPU | PHP rendering plus Chromium | 8 vCPU | Fine for one rollout worker |
| Network | Browser and site on the same host | No public IP (Columbia policy), IAP SSH, Cloud NAT | None: everything stays on `localhost`, and `WEBARENA_SHOPPING_URL` already defaults to `http://localhost:7770` |
| Download | Mirrors: Google Drive, archive.org, metis.lti.cs.cmu.edu | Cloud NAT allows outbound traffic | Download once and copy it to a GCS bucket in `us-central1`, so rebuilding the VM is fast and free |

Two alternatives:

- **Separate CPU VM for the site** (e.g. `e2-standard-4`, about $0.13/h). This keeps site resets and slow PHP off the GPU box, at the cost of private-network setup between the two VMs. Not needed at first.
- **WebArena-Verified image** (`am1n3e/webarena-verified-shopping` on Docker Hub). It has a built-in reset endpoint (`POST :8877/init`) and pulls straight from Docker Hub with no Drive download. That is easier to operate; check that its catalog matches the original.

**Cost.** GPU hours are the same as today, about $0.70–0.90/h. Extra disk costs a few dollars a month. Cloud NAT egress for one tens-of-GB download is about $1–3.

## 2. Code gaps

The environment interface was designed for this swap (`env/base.py`, `docs/architecture.md`), but nothing for WebArena has been written yet: `env.name` only accepts `mock_shop`.

1. **A `webarena_shop` environment**, a subclass of `PlaywrightEnv`, with three hooks:
   - `start_url`: `WEBARENA_SHOPPING_URL` plus the task path.
   - `prepare` (reset): Magento keeps the cart on the server, so a fresh browser context alone doesn't give a clean state. Plan: sign in as a dedicated test customer, then clear and seed the cart (and wishlist/compare) through Magento's REST API (`/rest/V1/integration/customer/token`, `/rest/V1/carts/mine/items`). That should take about a second per episode. Restarting the whole container (about a minute) is only needed between evaluation runs.
   - `get_state`: map REST cart items to the schema the checks expect, `{product_id: sku, option: <configurable option label>, quantity}`. Derive `page` and `last_search` from the URL (`/catalogsearch/result/?q=...`). With that in place, `checks.py`, `rewards.py` and the trainers work without changes.
2. **Observation: the biggest technical risk.** `observe.py` keeps the first `max_elements=60` interactive elements in DOM order. On a real Magento page those are the header, account links and the category mega-menu, so product options, the quantity box and "Add to Cart" are likely cut off. The 600-character page text would be mostly menu text too. Fixes, cheapest first: keep only elements inside `main`/`#maincontent` or in the viewport, drop the nav menu, then raise `max_elements` if needed. Also check that Magento's colour and size swatches (`div.swatch-option`) are picked up. The selector includes `[role=option]`, but that depends on the Magento version's markup.
3. **Task set.** The current tasks (`data/tasks/mock_shop_v2.json`) refer to mock product ids. We need a generator built on the real catalog: pick configurable products with options, write cart tasks in the same families (add, update, remove, swap), and use real search queries. Scripted demos resolve targets by label, so the approach carries over, but every label needs checking against the live site. `tests/test_generate_tasks_v2.py` already shows how to verify that every demo succeeds.
4. **Official WebArena tasks (optional).** WebArena's own shopping tasks are mostly information lookups (order history, reviews, prices) graded by `string_match`, `url_match` or `program_html`. Our `stop "answer"` action and the `answer_contains` check cover string answers. `url_match` and `program_html` would need new checks. Expect a low score from a 3B model with 12 steps; this works as an extra benchmark, not as the main experiment.

## 3. Will the current adapters work?

Probably not well. The adapters only ever saw the mock shop's markup, which has 60 or fewer elements and short labels. Real pages are longer and noisier. Running `checkpoints/sft` and `checkpoints/grpo_subgoal` zero-shot is a cheap and useful first measurement. Plan on new SFT demos from the real site and rerunning conditions A to D there.

## 4. Throughput and GPU budget

| | Mock shop (measured, `results/token_ablation/throughput.csv`) | WebArena shopping (estimate) |
| --- | ---: | ---: |
| Browser time per step | 0.27 s | 1–3 s (Magento page loads, first visits not cached) |
| Generation time per step | 0.77 s | about 1 s (longer prompts) |
| Prompt tokens per step | 545 | 1,000–2,500, depending on the observation fix |
| RL interactions per GPU hour | about 3,100 | about 1,000–1,500 |
| One 5,000-interaction RL run | 1.7 h (measured) | about 3.5–5 h |
| Peak GPU memory | 10 GB | probably under 18 GB; the L4 has 24 GB |

Pre-warming Magento's caches (visit every product page used by the tasks once after start-up) should push browser time toward the low end. `MAX_RUN_HOURS=8` still covers one run, but set it higher if you queue several.

## 5. Recommended first step: a one-day pilot

1. `DISK_GB=250 scripts/gcp/vm.sh create`, then `setup`. Load the shopping image (stage it in GCS first) and set the base URL to `http://localhost:7770`.
2. Write a minimal `webarena_shop` environment: `get_state` through REST, `prepare` that clears the cart.
3. Hand-write about 10 add/update/remove tasks on real products, then run the scripted policy to confirm the demos and checks pass.
4. Run both committed adapters zero-shot on those tasks. Log prompt tokens, element counts and browser seconds per step.

Those four steps confirm or rule out every estimate above before any bigger investment.

## Open items not verified here

- The size of the `shopping_final_0712` tar. The container this was written in can't reach archive.org, and the WebArena README doesn't state it.
- Whether Docker is already installed on the Deep Learning VM image (`apt install docker.io` otherwise).
- Which Magento version is inside the image and how its swatch markup looks.

Sources: [WebArena environment_docker README](https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md), [WebArena-Verified](https://github.com/ServiceNow/webarena-verified).
