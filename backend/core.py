from dataclasses import asdict, dataclass
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AGES = np.arange(10, 71)


@dataclass(frozen=True)
class Policy:
    threshold: float = .95
    diversity: float = .20
    cost: float = .15
    max_questions: int = 40
    estimator: str = "median"

    def __post_init__(self):
        if not .60 <= self.threshold <= .99:
            raise ValueError("threshold must be in [0.60, 0.99]")
        if not 0 <= self.diversity <= 1 or not 0 <= self.cost <= 1:
            raise ValueError("weights must be in [0, 1]")
        if type(self.max_questions) is not int or not 5 <= self.max_questions <= 40:
            raise ValueError("max_questions must be an integer in [5, 40]")
        if self.estimator not in ("map", "median"):
            raise ValueError("estimator must be map or median")

    def to_dict(self):
        return asdict(self)


def binary_entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def entropy(p):
    return float(-(p * np.log2(np.clip(p, 1e-300, 1))).sum())


class QuestionBank:
    def __init__(self, path=None):
        raw = json.loads(Path(path or ROOT / "data/questions.json").read_text())
        self.metadata = {k: v for k, v in raw.items() if k != "questions"}
        self.questions = raw["questions"]
        ids = [q["id"] for q in self.questions]
        if len(ids) != len(set(ids)) or len(ids) < 40:
            raise ValueError("At least 40 unique questions are required")
        self.categories = list(dict.fromkeys(q["category"] for q in self.questions))
        self.category_ids = np.array([self.categories.index(q["category"]) for q in self.questions])
        self.costs = np.array([q["answer_cost"] for q in self.questions])
        if not np.all((self.costs >= 0) & (self.costs <= 1)):
            raise ValueError("Invalid answer cost")
        curves = []
        for q in self.questions:
            m = q["likelihood_model"]
            if m["spread"] <= 0 or not 0 < m["floor"] < 1 or not 0 < m["amplitude"] < 1-m["floor"]:
                raise ValueError("Invalid likelihood model")
            z = (AGES - m["peak_age"]) / m["spread"]
            if m["type"] == "gaussian_peak":
                shape = np.exp(-.5 * z*z)
            elif m["type"] == "logistic":
                shape = 1 / (1 + np.exp(-z))
            else:
                raise ValueError("Unknown likelihood model")
            curves.append(m["floor"] + m["amplitude"] * shape)
        self.likelihood = np.array(curves)
        self.conditional_entropy = binary_entropy(self.likelihood)


def update(posterior, likelihood, answer):
    if answer == "unknown":
        return posterior.copy()
    if answer not in ("yes", "no"):
        raise ValueError("Invalid answer")
    result = posterior * (likelihood if answer == "yes" else 1-likelihood)
    return result / result.sum()


def estimates(posterior, rule="median"):
    p = np.atleast_2d(posterior)
    if rule == "median":
        indices = (np.cumsum(p, axis=1) >= .5).argmax(axis=1)
    elif rule == "map":
        ties = np.isclose(p, p.max(axis=1, keepdims=True), rtol=1e-12, atol=1e-15)
        indices = np.array([np.flatnonzero(row)[(int(row.sum())-1)//2] for row in ties])
    else:
        raise ValueError("Unknown estimator")
    ages = AGES[indices]
    confidence = (p * (abs(AGES[None, :] - ages[:, None]) <= 2)).sum(axis=1)
    return ages, confidence


def information_gain(posterior, bank):
    # Mutual information identity, equivalent to expected posterior entropy reduction.
    return np.maximum(0, binary_entropy(posterior @ bank.likelihood.T)
                      - posterior @ bank.conditional_entropy.T)


def choose(posterior, bank, used, recent, policy, method="adaptive", rng=None):
    """One shared vectorized selector for interactive games and simulations."""
    p = np.atleast_2d(posterior)
    gains = information_gain(p, bank)
    available = ~used
    if method == "random":
        scores = rng.random(used.shape)
    elif method == "fixed":
        scores = np.broadcast_to(-np.arange(len(bank.questions), dtype=float), used.shape).copy()
    else:
        maximum = np.where(available, gains, 0).max(axis=1, keepdims=True)
        scores = gains / np.maximum(maximum, 1e-12)
        if method == "adaptive":
            valid = recent >= 0
            different = (bank.category_ids[None, :, None] != recent[:, None, :]) & valid[:, None, :]
            diversity = different.sum(axis=2) / np.maximum(valid.sum(axis=1, keepdims=True), 1)
            scores += policy.diversity * diversity - policy.cost * bank.costs
        elif method != "ig":
            raise ValueError("Unknown selection method")
    scores = np.where(available, scores, -np.inf)
    selected = scores.argmax(axis=1)
    return selected, gains[np.arange(len(p)), selected]
