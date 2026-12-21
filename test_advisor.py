from decimal import Decimal
import unittest

import pytest

from advisor import atom, build_evidence, decide, evidence, reason, split
from logic import Rule, Variable, closure, unify


class AdvisorTests(unittest.TestCase):
    def test_unifier_checks_repeated_variable_and_occurs_check(self):
        x = Variable("x")
        self.assertEqual(unify(atom("pair", x, x), atom("pair", "a", "a")), {x: "a"})
        self.assertIsNone(unify(atom("pair", x, x), atom("pair", "a", "b")))
        self.assertIsNone(unify(x, atom("function", x)))

    def test_forward_chaining_joins_facts_across_rounds(self):
        x, y, z = (Variable(name) for name in ("x", "y", "z"))
        facts = [atom("edge", "a", "b"), atom("edge", "b", "c"), atom("edge", "c", "a")]
        rules = [
            Rule(atom("path", x, y), (atom("edge", x, y),)),
            Rule(atom("path", x, z), (atom("path", x, y), atom("edge", y, z))),
        ]
        proofs = closure(facts, rules)
        self.assertIn(atom("path", "a", "a"), proofs)
        self.assertEqual(len(proofs), 12)

    def test_permissions(self):
        for price in ("19.99", "200", "200.01", "1584.56"):
            proofs = reason(evidence(Decimal(price), None), "single")
            self.assertIn(atom("permitted", "single", "Buy"), proofs)
            self.assertIn(atom("permitted", "single", "Pass"), proofs)
            self.assertEqual(decide(1.0, proofs, "single"), "Buy")
            self.assertEqual(decide(0.5, proofs, "single"), "Pass")

    def test_split_purges_training_rows_with_late_outcomes(self):
        days = ["2024-02-08", "2024-05-08", "2024-08-08", "2024-11-08",
                "2025-02-08", "2025-05-08"]
        rows = [{"decision_date": day, "outcome_date": future, "up": "1"}
                for day, future in zip(days, days[2:])]
        train, test, purged = split(rows)
        self.assertEqual(train, rows[:1])
        self.assertEqual(test, rows[2:])
        self.assertEqual(purged, 1)
        self.assertEqual(train[0]["outcome_date"], test[0]["decision_date"])


# Expected answers are transcribed from the notebook's hand-worked plan.
x, y, z, c, p = (Variable(name) for name in "xyzcp")

query = atom("Knows", "John", x)
unification_cases = [
    ("Book 1", query, atom("Knows", "John", "Jane"), {x: "Jane"}),
    ("Book 2", query, atom("Knows", y, "Bill"), {y: "John", x: "Bill"}),
    ("Book 3", query, atom("Knows", y, atom("Mother", y)),
     {y: "John", x: atom("Mother", "John")}),
    ("Book 4", query, atom("Knows", x, "Elizabeth"), None),
    ("Card 1", atom("Printing", x, "ReverseHolo"), atom("Printing", "Charmander", p),
     {x: "Charmander", p: "ReverseHolo"}),
    ("Card 2", atom("Lookup", atom("Variant", c, "Holo"), c),
     atom("Lookup", atom("Variant", "Pikachu", "Holo"), "Pikachu"), {c: "Pikachu"}),
    ("Card 3", atom("SameCard", c, c), atom("SameCard", "Pikachu", "Eevee"), None),
    ("Card 4", c, atom("Variant", c, "Holo"), None),
]

def clause(head, *body):
    return Rule(head, body)


crime_facts = (
    atom("American", "West"), atom("Missile", "M1"),
    atom("Owns", "Nono", "M1"), atom("Enemy", "Nono", "America"),
)
crime_rules = (
    clause(atom("Criminal", x), atom("American", x), atom("Weapon", y),
           atom("Sells", x, y, z), atom("Hostile", z)),
    clause(atom("Sells", "West", x, "Nono"), atom("Missile", x), atom("Owns", "Nono", x)),
    clause(atom("Weapon", x), atom("Missile", x)),
    clause(atom("Hostile", x), atom("Enemy", x, "America")),
)
card_facts = (atom("single", "Charmander"), atom("entry_band", "Charmander", "Mid"))
card_rules = (
    clause(atom("budget", x), atom("entry_band", x, "Mid")),
    clause(atom("permitted", x, "Pass"), atom("single", x)),
    clause(atom("permitted", x, "Buy"), atom("single", x), atom("budget", x)),
)


def proof_passes(proofs):
    # Recover each first derivation pass from the engine proof premises.
    depth = {}
    for fact, proof in proofs.items():
        depth[fact] = 0 if proof is None else 1 + max(
            (depth[premise] for premise in proof[1]), default=0)
    return [
        {fact for fact, pass_number in depth.items() if pass_number == number}
        for number in range(max(depth.values(), default=0) + 2)
    ]


forward_cases = [
    ("Book crime", crime_facts, crime_rules, [
        set(crime_facts),
        {atom("Sells", "West", "M1", "Nono"), atom("Weapon", "M1"), atom("Hostile", "Nono")},
        {atom("Criminal", "West")}, set(),
    ]),
    ("Card case", card_facts, card_rules, [
        set(card_facts), {atom("budget", "Charmander"), atom("permitted", "Charmander", "Pass")},
        {atom("permitted", "Charmander", "Buy")}, set(),
    ]),
]

@pytest.mark.parametrize("name,left,right,expected", unification_cases,
                         ids=[case[0] for case in unification_cases])
def test_hand_unification(name, left, right, expected):
    assert unify(left, right) == expected


@pytest.mark.parametrize("name,given,rules,expected", forward_cases,
                         ids=[case[0] for case in forward_cases])
def test_hand_forward_chaining(name, given, rules, expected):
    proofs = closure(given, rules)
    assert proof_passes(proofs) == expected
    assert set(proofs) == set().union(*expected)


def test_evidence_table_keeps_all_rows_and_uses_future_only_for_up(tmp_path):
    row = {
        "decision_date": "2025-02-08", "outcome_date": "2025-08-08",
        "product_id": "84217", "printing": "Reverse Holofoil", "card_name": "Charmander",
        "price": "75", "price_3m_before": "", "price_6m_after": "90",
    }
    path = tmp_path / "evidence.csv"
    first, second = build_evidence([row, dict(row, price_6m_after="")], path)
    assert first["price_at_least_20"] is True and first["rising"] is False
    assert first["buy_permitted"] and first["pass_permitted"]
    assert first["up"] == "1" and second["up"] == ""
    assert {k: v for k, v in first.items() if k != "up"} == {
        k: v for k, v in second.items() if k != "up"
    }
    assert "price_6m_after" not in first and len(path.read_text().splitlines()) == 3


def test_example_budget_is_strict_and_independent_of_permissions():
    from advisor import example

    row = dict(decision_date="2026-05-08", price="200", price_3m_before="190")
    with pytest.raises(ValueError, match="No eligible example"):
        example([row], None)
