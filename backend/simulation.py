from dataclasses import dataclass
import numpy as np
from .core import AGES, choose, estimates


@dataclass
class Cohort:
    ages: np.ndarray
    answers: np.ndarray  # -1 unknown, 0 no, 1 yes; sampled once per person/question
    seed: int
    scenario: str


def make_cohort(bank, n, seed, scenario="matched"):
    rng = np.random.default_rng(seed)
    ages = np.concatenate([np.tile(AGES, n//len(AGES)),
                           rng.choice(AGES, n % len(AGES), replace=False)])
    rng.shuffle(ages)
    if scenario == "matched":
        probabilities = bank.likelihood[:, ages-10].T
    elif scenario == "shifted":
        effective = np.clip(ages + rng.integers(-3, 4, n), 10, 70)
        p = bank.likelihood[:, effective-10].T
        bias = rng.normal(0, .65, (n, len(bank.categories)))[:, bank.category_ids]
        probabilities = 1 / (1 + np.exp(-(np.log(p/(1-p)) + bias)))
        probabilities = .05 + .90*probabilities
    else:
        raise ValueError("Unknown scenario")
    answers = (rng.random(probabilities.shape) < probabilities).astype(np.int8)
    answers[rng.random(answers.shape) < (.08 if scenario == "matched" else .15)] = -1
    return Cohort(ages, answers, seed, scenario)


def play_cohort(bank, policy, cohort, method="adaptive", seed=0):
    n, k = cohort.answers.shape
    posterior = np.full((n, len(AGES)), 1/len(AGES))
    used = np.zeros((n, k), dtype=bool)
    recent = np.full((n, 5), -1)
    count, effective = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    rng = np.random.default_rng(seed)
    active = np.ones(n, dtype=bool)
    for _ in range(min(policy.max_questions, k)):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        q, _ = choose(posterior[idx], bank, used[idx], recent[idx], policy, method, rng)
        answer = cohort.answers[idx, q]
        likelihood = bank.likelihood[q]
        factor = np.where(answer[:, None] == 1, likelihood,
                          np.where(answer[:, None] == 0, 1-likelihood, 1))
        p = posterior[idx]*factor
        posterior[idx] = p/p.sum(axis=1, keepdims=True)
        used[idx, q] = True
        recent[idx] = np.roll(recent[idx], 1, axis=1)
        recent[idx, 0] = bank.category_ids[q]
        count[idx] += 1
        effective[idx] += answer != -1
        _, conf = estimates(posterior[idx], policy.estimator)
        active[idx] = (conf < policy.threshold) & (count[idx] < policy.max_questions) & ~used[idx].all(axis=1)
    ages, confidence = estimates(posterior, policy.estimator)
    # No-information games retain the central prior estimate (40), reported separately.
    map_ages, _ = estimates(posterior, "map")
    median_ages, _ = estimates(posterior, "median")
    error = abs(ages-cohort.ages)
    bins = []
    bucket_ids = np.clip(np.floor(confidence*5).astype(int), 0, 4)
    for bin_index in range(5):
        mask = bucket_ids == bin_index
        if mask.any():
            bins.append({"bin": bin_index, "count": int(mask.sum()), "confidence": float(confidence[mask].mean()),
                         "accuracy": float((error[mask] <= 2).mean())})
    metrics = {
        "mae": float(error.mean()), "questions": float(count.mean()),
        "objective": float(error.mean()+.2*count.mean()),
        "exact_accuracy": float((error == 0).mean()), "within2_accuracy": float((error <= 2).mean()),
        "mean_confidence": float(confidence.mean()), "confidence_met_rate": float((confidence >= policy.threshold).mean()),
        "no_information_rate": float((effective == 0).mean()),
        "calibration_error": float(sum(b["count"]/n*abs(b["confidence"]-b["accuracy"]) for b in bins)),
        "posterior_map_mae": float(abs(map_ages-cohort.ages).mean()),
        "posterior_median_mae": float(abs(median_ages-cohort.ages).mean()),
        "reliability": bins,
    }
    records = [{"user": i, "true_age": int(cohort.ages[i]), "predicted_age": int(ages[i]),
                "questions": int(count[i]), "effective_answers": int(effective[i]),
                "confidence": float(confidence[i]), "absolute_error": int(error[i]),
                "estimator": policy.estimator, "map_age": int(map_ages[i]), "median_age": int(median_ages[i]),
                "map_absolute_error": int(abs(map_ages[i]-cohort.ages[i])),
                "median_absolute_error": int(abs(median_ages[i]-cohort.ages[i]))} for i in range(n)]
    return metrics, records
