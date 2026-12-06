"""Run a small offline check of evidence, permissions, and prediction."""

from advisor import BayesianNetwork, NODES, evidence_row


def main():
    base = {
        "decision_date": "2025-02-08", "outcome_date": "2025-08-08",
        "product_id": "demo", "printing": "Normal", "card_name": "Example",
    }
    within_budget = evidence_row(dict(base, price="200.00", price_3m_before="",
                                      price_6m_after="240.00"))
    over_budget = evidence_row(dict(base, price="200.01", price_3m_before="180.00",
                                    price_6m_after="200.01"))
    assert within_budget["buy_permitted"] and not over_budget["buy_permitted"]
    assert all(row["pass_permitted"] for row in (within_budget, over_budget))
    assert not within_budget["rising"] and over_budget["rising"]
    assert within_budget["up"] == "1" and over_budget["up"] == "0"
    network = BayesianNetwork([within_budget, over_budget])
    for row in (within_budget, over_budget):
        assert 0 < network.probability(tuple(row[node] for node in NODES)) < 1
    print("Self-check PASS | Boolean evidence, Up boundary, budget exception, Pass, and Bayesian scoring")


if __name__ == "__main__":
    main()
