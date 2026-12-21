"""Run a small offline check of evidence, permissions, and prediction."""

from advisor import BayesianNetwork, NODES, evidence_row


def main():
    base = {
        "decision_date": "2025-02-08", "outcome_date": "2025-08-08",
        "product_id": "demo", "printing": "Normal", "card_name": "Example",
    }
    exact_threshold = evidence_row(dict(base, price="200.00", price_3m_before="",
                                      price_6m_after="240.00"))
    expensive = evidence_row(dict(base, price="200.01", price_3m_before="180.00",
                                    price_6m_after="200.01"))
    assert exact_threshold["buy_permitted"] and expensive["buy_permitted"]
    assert all(row["pass_permitted"] for row in (exact_threshold, expensive))
    assert not exact_threshold["rising"] and expensive["rising"]
    assert exact_threshold["up"] == "1" and expensive["up"] == "0"
    network = BayesianNetwork([exact_threshold, expensive])
    for row in (exact_threshold, expensive):
        assert 0 < network.probability(tuple(row[node] for node in NODES)) < 1
    print("Self-check PASS | Boolean evidence, Up boundary, uncapped permissions, Pass, and Bayesian scoring")


if __name__ == "__main__":
    main()
