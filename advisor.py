"""Evaluate a rule-constrained Bayesian Buy/Pass recommender."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path

from logic import Variable, Term, Rule, closure


def atom(symbol, *args):
    return Term(symbol, args)


X = Variable("x")
NODES = ("price_at_least_20", "rising")

RULES = (
    Rule(atom("price_at_least_20", X), (atom("price_bin", X, "20_to_under_200"),)),
    Rule(atom("price_at_least_20", X), (atom("price_bin", X, "exactly_200"),)),
    Rule(atom("price_at_least_20", X), (atom("price_bin", X, "over_200"),)),
    Rule(atom("rising", X), (atom("trend_bin", X, "rising"),)),
    Rule(atom("Abnormal", X, "Buy"), (atom("price_bin", X, "over_200"),)),
    Rule(atom("permitted", X, "Pass"), (atom("single", X),)),
)
# Rule 7 is a default. Its negative guard is checked after rules 1–6 close.
BUY_DEFAULT = Rule(atom("permitted", X, "Buy"), (atom("single", X),))


def evidence(price, previous):
    """Bin raw prices before constructing any logical facts."""
    if price < 20:
        band = "under_20"
    elif price < 200:
        band = "20_to_under_200"
    elif price == 200:
        band = "exactly_200"
    else:
        band = "over_200"
    if previous is None:
        return band, "missing"
    if price < previous * Decimal("0.90"):
        return band, "falling"
    if price >= previous * Decimal("1.10"):
        return band, "rising"
    return band, "flat"


def row_evidence(row):
    previous = row["price_3m_before"]
    return evidence(Decimal(row["price"]), Decimal(previous) if previous else None)


@lru_cache(maxsize=32)
def reason(features, subject):
    band, trend = features
    facts = [atom("single", subject), atom("price_bin", subject, band)]
    if trend is not None:
        facts.append(atom("trend_bin", subject, trend))
    initial = closure(facts, RULES)
    if atom("Abnormal", subject, "Buy") in initial:
        return initial
    return closure(facts, RULES + (BUY_DEFAULT,))


def node_values(proofs, subject):
    return tuple(atom(node, subject) in proofs for node in NODES)


def evidence_row(row):
    proofs = reason(row_evidence(row), "card")
    result = {key: row[key] for key in ("decision_date", "outcome_date",
                                       "product_id", "printing", "card_name")}
    result.update(zip(NODES, node_values(proofs, "card")))
    result.update(
        buy_permitted=atom("permitted", "card", "Buy") in proofs,
        pass_permitted=atom("permitted", "card", "Pass") in proofs,
    )
    future = row["price_6m_after"]
    result["up"] = (str(int(Decimal(future) >= Decimal("1.20") * Decimal(row["price"])))
                    if future else "")
    return result


def build_evidence(rows, path):
    evidence_rows = [evidence_row(row) for row in rows]
    if not evidence_rows:
        raise ValueError("No card rows to process")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".partial")
    with staged.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(evidence_rows[0]))
        writer.writeheader()
        writer.writerows(evidence_rows)
    staged.replace(path)
    return evidence_rows


class BayesianNetwork:
    """Binary Up parent with two conditionally independent Boolean children."""

    def __init__(self, rows):
        self.outcomes = Counter()
        self.counts = Counter()
        for row in rows:
            up = int(row["up"])
            self.outcomes[up] += 1
            for node in NODES:
                self.counts[up, node, row[node]] += 1

    def probability(self, evidence_values):
        weights = []
        for up in (0, 1):
            weight = (self.outcomes[up] + 1) / (sum(self.outcomes.values()) + 2)
            for node, value in zip(NODES, evidence_values):
                if value is not None:
                    weight *= (self.counts[up, node, value] + 1) / (self.outcomes[up] + 2)
            weights.append(weight)
        return weights[1] / sum(weights)


def split(rows):
    labeled = [row for row in rows if row["up"] in ("0", "1")]
    dates = sorted({row["decision_date"] for row in labeled})
    if len(dates) < 3:
        raise ValueError("Need at least three labeled decision dates")
    first_test = dates[-2]
    train = [row for row in labeled if row["decision_date"] < first_test
             and row["outcome_date"] <= first_test]
    test = [row for row in labeled if row["decision_date"] >= first_test]
    if not train:
        raise ValueError("No labeled training rows satisfy the outcome cutoff")
    purged = len(labeled) - len(train) - len(test)
    return train, test, purged


def decide(probability, proofs, subject):
    buy_allowed = atom("permitted", subject, "Buy") in proofs
    return "Buy" if buy_allowed and probability > 0.5 else "Pass"


def evaluate(train, test, purged, model):
    training_rate = model.outcomes[1] / len(train)
    print(json.dumps({
        "training_dates": sorted({row["decision_date"] for row in train}),
        "latest_training_price_date": max(row["outcome_date"] for row in train),
        "test_dates": sorted({row["decision_date"] for row in test}),
        "training_rows": len(train),
        "purged_rows": purged,
        "test_rows": len(test),
        "training_up_rate": training_rate,
    }, indent=2))
    for day in sorted({row["decision_date"] for row in test} | {"all"}):
        count = Counter()
        for row in test:
            if day != "all" and day != row["decision_date"]:
                continue
            up = int(row["up"])
            probability = model.probability(tuple(row[node] for node in NODES))
            action = "Buy" if row["buy_permitted"] and probability > 0.5 else "Pass"
            count["rows"] += 1
            count[action, up] += 1
            count["brier"] += (probability - up) ** 2
            count["baseline_brier"] += (training_rate - up) ** 2
        buys = count["Buy", 1] + count["Buy", 0]
        print(json.dumps({
            "test_date": day, "rows": count["rows"],
            "buy_up": count["Buy", 1], "buy_not_up": count["Buy", 0],
            "pass_up": count["Pass", 1], "pass_not_up": count["Pass", 0],
            "buy_success_rate": count["Buy", 1] / buys if buys else None,
            "brier": count["brier"] / count["rows"],
            "training_rate_baseline_brier": count["baseline_brier"] / count["rows"],
        }))


def print_recommendation(model, features, subject):
    proofs = reason(features, subject)
    probability = model.probability(node_values(proofs, subject))
    for fact, proof in proofs.items():
        rendered = f"{fact.symbol}({', '.join(fact.args)})"
        print(f"  {rendered}" if proof is None else f"  {rendered} [rule {proof[0]}]")
    print(f"P(Up | decision-date evidence) = {probability:.4f}")
    print(f"Recommendation = {decide(probability, proofs, subject)}")


def example(test, model):
    latest = max(row["decision_date"] for row in test)
    candidates = [row for row in test if row["decision_date"] == latest
                  and Decimal("20") <= Decimal(row["price"]) < Decimal("200")
                  and row["price_3m_before"]]
    if not candidates:
        raise ValueError("No eligible example on the latest test date")
    row = min(candidates, key=lambda item: (abs(Decimal(item["price"]) - 75),
                                            int(item["product_id"]), item["printing"]))
    subject = row["product_id"] + "/" + row["printing"]
    print("\nExample card")
    print(json.dumps(row, indent=2))
    print_recommendation(model, row_evidence(row), subject)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=Path, default=Path("output/cards.csv"))
    parser.add_argument("--evidence", type=Path, default=Path("output/evidence.csv"))
    parser.add_argument("--price", type=Decimal, help="current single-card market price")
    parser.add_argument("--previous", type=Decimal, help="market price three months ago")
    args = parser.parse_args()
    for price in (args.price, args.previous):
        if price is not None and (not price.is_finite() or price <= 0):
            parser.error("Prices must be finite and positive")
    if args.previous is not None and args.price is None:
        parser.error("--previous requires --price")
    with args.cards.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    train, test, purged = split(build_evidence(rows, args.evidence))
    model = BayesianNetwork(train)
    if args.price is not None:
        print_recommendation(model, evidence(args.price, args.previous), "card")
    else:
        evaluate(train, test, purged, model)
        example(split(rows)[1], model)


if __name__ == "__main__":
    main()
