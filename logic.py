"""First-order unification and bottom-up definite-clause inference."""

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Variable:
    name: str


@dataclass(frozen=True)
class Term:
    symbol: str
    args: tuple


@dataclass(frozen=True)
class Rule:
    head: Term
    body: tuple


def substitute(value, bindings):
    while isinstance(value, Variable) and value in bindings:
        value = bindings[value]
    if isinstance(value, Term):
        return Term(value.symbol, substitute(value.args, bindings))
    if isinstance(value, tuple):
        return tuple(substitute(arg, bindings) for arg in value)
    return value


def variables(value):
    if isinstance(value, Variable):
        yield value
    elif isinstance(value, Term):
        yield from variables(value.args)
    elif isinstance(value, tuple):
        for arg in value:
            yield from variables(arg)


def unify(left, right, bindings=None):
    """Return the extended substitution or None if the expressions conflict."""
    result = dict(bindings or {})

    def match(a, b):
        a, b = substitute(a, result), substitute(b, result)
        if a == b:
            return True
        if isinstance(b, Variable) and not isinstance(a, Variable):
            a, b = b, a
        if isinstance(a, Variable):
            if a in variables(b):
                return False
            result[a] = b
            return True
        if isinstance(a, Term) and isinstance(b, Term):
            return a.symbol == b.symbol and match(a.args, b.args)
        if isinstance(a, tuple) and isinstance(b, tuple):
            return len(a) == len(b) and all(match(x, y) for x, y in zip(a, b))
        return False

    return result if match(left, right) else None


def closure(facts, rules):
    """Return every entailed ground fact and its first derivation."""
    proofs = dict.fromkeys(facts)
    if any(tuple(variables(fact)) for fact in proofs):
        raise ValueError("Initial facts must be ground")
    for rule in rules:
        if set(variables(rule.head)) - set(variables(rule.body)):
            raise ValueError("Every head variable must occur in the body")
        if any(isinstance(arg, (Term, tuple))
               for atom in (rule.head, *rule.body) for arg in atom.args):
            raise ValueError("Forward chaining requires function-free clauses")
    while True:
        by_predicate = defaultdict(list)
        for fact in proofs:
            by_predicate[fact.symbol].append(fact)
        inferred = {}
        for number, rule in enumerate(rules, 1):
            # Bindings start fresh for each clause and only match ground facts.
            matches = [({}, ())]
            for atom in rule.body:
                extensions = []
                for bindings, premises in matches:
                    for fact in by_predicate[atom.symbol]:
                        extended = unify(atom, fact, bindings)
                        if extended is not None:
                            extensions.append((extended, (*premises, fact)))
                matches = extensions
            for bindings, premises in matches:
                conclusion = substitute(rule.head, bindings)
                if conclusion not in proofs:
                    inferred.setdefault(conclusion, (number, premises))
        if not inferred:
            return proofs
        proofs.update(inferred)
