from time import perf_counter
import warnings
import numpy as np
import torch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.optim import optimize_acqf
from .core import Policy
from .simulation import play_cohort


def policy_from_unit(x):
    return Policy(threshold=.95, diversity=float(x[0]), cost=float(x[1]))


def search(bank, cohort, budget=30, seed=0, method="bo"):
    if budget < 6:
        raise ValueError("At least six evaluations are needed (five initial plus one adaptive)")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    initial = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed).draw(5).double().numpy()
    side = int(np.ceil(np.sqrt(budget-5)))
    grid = np.array([(x, y) for x in np.linspace(0, 1, side) for y in np.linspace(0, 1, side)])
    # Spread a partial grid across both dimensions rather than taking only its first rows.
    grid = grid[np.linspace(0, len(grid)-1, budget-5, dtype=int)]
    xs, ys, trace = [], [], []
    for step in range(budget):
        started = perf_counter()
        notes = []
        if step < 5:
            candidate, source = initial[step], "initial_sobol"
        elif method == "random":
            candidate, source = rng.random(2), "random"
        elif method == "grid":
            candidate, source = grid[step-5], "grid"
        elif method == "bo":
            X = torch.tensor(np.array(xs), dtype=torch.double)
            Y = torch.tensor(ys, dtype=torch.double).unsqueeze(-1)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = SingleTaskGP(X, Y, train_Yvar=torch.full_like(Y, 1e-6))
                fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model),
                                optimizer_kwargs={"options": {"maxiter": 80}})
                acq = LogExpectedImprovement(model, best_f=Y.min(), maximize=False)
                point, _ = optimize_acqf(acq, bounds=torch.tensor([[0., 0.], [1., 1.]], dtype=torch.double),
                                        q=1, num_restarts=5, raw_samples=64,
                                        options={"maxiter": 80})
                candidate = point.detach().numpy().ravel()
                notes = sorted({str(w.message) for w in caught})
            source = "gp_log_expected_improvement"
            if np.min(np.linalg.norm(np.array(xs)-candidate, axis=1)) < 1e-6:
                # Evaluate the acquisition on unseen candidates if the continuous solver repeats a point.
                pool = rng.random((512, 2))
                with torch.no_grad():
                    values = acq(torch.tensor(pool, dtype=torch.double).unsqueeze(1)).numpy()
                candidate = pool[int(values.argmax())]
                source = "gp_log_ei_candidate_pool"
        else:
            raise ValueError("Unknown search method")
        policy = policy_from_unit(candidate)
        metrics, _ = play_cohort(bank, policy, cohort)
        xs.append(candidate.tolist())
        ys.append(metrics["objective"])
        trace.append({"iteration": step+1, "policy": policy.to_dict(), "objective": ys[-1],
                      "best_so_far": float(min(ys)), "mae": metrics["mae"], "questions": metrics["questions"],
                      "confidence_met_rate": metrics["confidence_met_rate"], "source": source,
                      "seconds": perf_counter()-started, "warnings": notes})
    best = int(np.argmin(ys))
    return {"method": method, "seed": seed, "trace": trace, "best_policy": trace[best]["policy"],
            "best_objective": ys[best]}
