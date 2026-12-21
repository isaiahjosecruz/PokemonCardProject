# CardAdvisor

[![Checks](https://github.com/isaiahjosecruz/PokemonCardProject/actions/workflows/checks.yml/badge.svg)](https://github.com/isaiahjosecruz/PokemonCardProject/actions/workflows/checks.yml)

Given a physical Pokémon single and its market price on a decision date, should you **Buy** it or **Pass** for a six-month resale? **Up** means the six-month market price is at least 1.20 times the entry market price. At that threshold, a selling cost of 15% of the resale price leaves about 2% of the entry price as surplus before other costs.

Thanks to [TCGCSV](https://tcgcsv.com/) for republishing and archiving TCGplayer data. See the [FAQ](https://tcgcsv.com/faq) and [usage guidelines](https://tcgcsv.com/docs).

## Jupyter notebook

Open [CardAdvisor.ipynb](CardAdvisor.ipynb) in Jupyter or the IDE notebook editor. The saved outputs show the data audit, split checks, hand-worked logic cases, and example. To rerun it, use a Python kernel with the archive-reader dependency installed and start from the repository root with the original `downloads/` folder. Follow the approved fetch steps below if the cache is empty. The notebook applies a $1 entry-price floor to its own analysis and deliberately withholds the example's three-month trend.

## Run locally

Use Python 3.9 or newer. Keep the same local checkout and the `downloads/` folder for later builds and market analysis. Review and approve each network command before running it. The first command block sets up the local environment and installs the archive reader.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip --disable-pip-version-check --retries 0 install -r requirements.txt
```

Approve the dry-run fetch first, then inspect its local output. It uses one price archive and one set, Silver Tempest.

```sh
python data.py dry-fetch
python data.py dry-check
```

After checking the dry run, approve the full fetch. It requests only missing quarterly archives and the Pokémon product catalogs needed for the decision snapshots. It identifies itself as `CardAdvisor/1.0`, pauses at least 100 ms between requests, and keeps successfully downloaded files. The catalog is a pinned snapshot starting with the source's build timestamp. If a download fails, stop and report the failed endpoint. An incomplete file has a `.partial` suffix, which prevents an automatic reattempt. Use the backup supplied by the project owner if needed.

```sh
python data.py fetch --through 2026-11-08
```

Build and evaluate from the saved files. Data builds, evaluation, and checks use local inputs. Approve the test dependency installation separately.

```sh
python data.py build --through 2026-11-08
python advisor.py
python advisor.py --price 75 --previous 69
python -m pip --disable-pip-version-check --retries 0 install -r requirements-test.txt
python -m pytest -q
python self_check.py
```

The data build writes `output/cards.csv`. The advisor derives the Boolean evidence and action permissions for every card row and writes `output/evidence.csv`. A blank Up means the six-month price is unavailable. The evaluation prints the split, held-out results, and a real example with its raw prices, facts, inferred permissions, posterior probability, and recommendation. The custom price command uses the same fitted model and assumes the input is a physical single.

## Data and time split

- Category 3 is TCGCSV's Pokémon category. The unit of observation is one product ID and printing on one decision date. Normal, Holofoil, and Reverse Holofoil can have different market prices.
- A physical single has card number or rarity metadata, with code cards and named card lots excluded. This is a catalog heuristic. Today’s catalog can omit historical products or lack identifying metadata, and its coverage can therefore affect the historical sample.
- Snapshots are three calendar months apart, anchored on February 8, 2024, the first archive date. The frozen snapshot range ends November 8, 2026. This yields ten decision dates through May 8, 2026, each with an available six-month snapshot. The earliest quarter has no three-month price.
- The table uses finite positive USD market prices. Rows with a valid decision price stay in the table when the earlier or later price is unavailable. Missing six-month prices leave `up` blank and are excluded from training and evaluation.
- The latest two labeled decision dates form the test set. A training row must have an earlier decision date and an outcome date at or before the first test date. This purges the intervening decision date whose six-month price arrives too late.
- The per-date and pooled test reports include the action/outcome counts and Brier score. The comparison probability is the training Up rate. An always-Pass policy is the baseline for interpreting action counts.

## Rulebook

`single(x)` comes from the filtered card table. `price_bin` and `trend_bin` carry symbols derived from entry market price and the ratio to the three-month price. The notebook explains the bins and shows the worked derivation.

```text
price_bin(x, at_least_20) → price_at_least_20(x)
price_bin(x, under_20)    → price_under_20(x)
trend_bin(x, rising)      → rising(x)
single(x)                 → permitted(x, Pass)
single(x)                 → permitted(x, Buy)
```

Both actions are permitted for every single, regardless of price. The unifier follows [AIMA Figure 9.1](https://aima.eecs.berkeley.edu/4th-ed/pdfs/newchap09.pdf#page=7), and the positive clauses use fixed-point forward chaining as in [Figure 9.3](https://aima.cs.berkeley.edu/~russell/aima/global-algorithms.pdf#page=24).

## Bayesian network and decision policy

The binary Up node is the parent of the Boolean `price_at_least_20` and `rising` nodes. The network learns the prior and the conditional tables from the earlier labeled evidence rows with add-one smoothing. An evidence category counts as False when the rules do not derive it. A deliberately withheld node is unobserved during inference. Buy requires permission and a posterior above 0.5. Otherwise the action is Pass.

Downloads and generated tables are excluded from Git. GitHub Actions runs pytest and the offline self-check on every push.

## Interpreting the example

The example selector takes the latest test date, requires a prior quote and an entry price from $20 up to but excluding $200, then picks the printing closest to $75. This represents a mid-budget purchase with a price history to inspect. Neither the future price nor the outcome determines the ranking. The budget applies only to the worked example. The command line uses the observed trend, while the notebook withholds it and uses a $1 floor.

The 0.5 decision threshold assumes equal costs for a missed Up and a mistaken Buy. On the November 2026 snapshot build, the command line passed on all 81,014 labeled holdout rows. Of those, 44,918 reached Up. Treat this as a conservative baseline. Changing the threshold after seeing those results would require a fresh future test.
