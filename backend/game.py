from time import monotonic
from uuid import uuid4
from copy import deepcopy
import numpy as np
from .core import AGES, Policy, choose, entropy, estimates, information_gain, update


class Game:
    def __init__(self, bank, policy=None, selection="adaptive", seed=None):
        if selection not in ("random", "adaptive", "ig"):
            raise ValueError("Unknown selection method")
        self.id = uuid4().hex
        self.created = monotonic()
        self.bank, self.policy = bank, policy or Policy()
        self.selection = selection
        self.rng = np.random.default_rng(seed)
        self.version = 0
        self._rng_history = []
        self.posterior = np.ones(len(AGES)) / len(AGES)
        self.used = np.zeros((1, len(bank.questions)), dtype=bool)
        self.recent = np.full((1, 5), -1)
        self.history = []
        self.question_index = None
        self.gain = None
        self.reason = None
        self._advance()

    def _advance(self):
        _, c = estimates(self.posterior, self.policy.estimator)
        if c[0] >= self.policy.threshold:
            self.reason = "confidence"
        elif self.used.all():
            self.reason = "bank_exhausted"
        elif len(self.history) >= self.policy.max_questions:
            self.reason = "question_limit"
        if self.reason:
            self.question_index, self.gain = None, None
        else:
            q, gain = choose(self.posterior, self.bank, self.used, self.recent, self.policy,
                             self.selection, self.rng)
            self.question_index, self.gain = int(q[0]), float(gain[0])

    def answer(self, question_id, answer, version):
        if self.reason:
            raise ValueError("Game already finished")
        if version != self.version or question_id != self.bank.questions[self.question_index]["id"]:
            raise ValueError("Stale answer; reload the current game")
        i = self.question_index
        posterior = update(self.posterior, self.bank.likelihood[i], answer)
        self._rng_history.append(deepcopy(self.rng.bit_generator.state))
        self.posterior = posterior
        self.history.append({"question_id": question_id, "answer": answer, "information_gain": self.gain})
        self.used[0, i] = True
        self.recent = np.roll(self.recent, 1, axis=1)
        self.recent[0, 0] = self.bank.category_ids[i]
        self.version += 1
        self._advance()

    def undo(self, version):
        if version != self.version or not self.history:
            raise ValueError("No answer to undo or stale version")
        last = self.history.pop()
        self.rng.bit_generator.state = self._rng_history.pop()
        self.posterior = np.ones(len(AGES)) / len(AGES)
        self.used[:] = False
        self.recent[:] = -1
        by_id = {q["id"]: i for i, q in enumerate(self.bank.questions)}
        for item in self.history:
            i = by_id[item["question_id"]]
            self.posterior = update(self.posterior, self.bank.likelihood[i], item["answer"])
            self.used[0, i] = True
            self.recent = np.roll(self.recent, 1, axis=1)
            self.recent[0, 0] = self.bank.category_ids[i]
        self.reason = None
        self.question_index = by_id[last["question_id"]]
        self.gain = float(information_gain(self.posterior, self.bank)[self.question_index])
        self.version += 1

    def state(self):
        ages, confidence = estimates(self.posterior, self.policy.estimator)
        cdf = self.posterior.cumsum()
        q = self.bank.questions[self.question_index] if self.question_index is not None else None
        effective = sum(h["answer"] != "unknown" for h in self.history)
        return {
            "id": self.id, "version": self.version, "done": self.reason is not None,
            "selection": self.selection, "bank_version": self.bank.metadata["version"],
            "can_undo": bool(self.history), "question_bank_size": len(self.bank.questions),
            "question": {k: q[k] for k in ("id", "category", "question")} if q else None,
            "question_count": len(self.history), "effective_answers": effective,
            "policy": self.policy.to_dict(), "predicted_age": int(ages[0]) if effective else None,
            "confidence": float(confidence[0]), "confidence_met": bool(confidence[0] >= self.policy.threshold),
            "credible_interval": [int(AGES[min(np.searchsorted(cdf, t), len(AGES)-1)]) for t in (.025, .975)],
            "entropy": entropy(self.posterior), "next_information_gain": self.gain,
            "ages": AGES.tolist(), "posterior": self.posterior.tolist(),
            "history": self.history.copy(), "stop_reason": self.reason,
        }
