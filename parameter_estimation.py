"""Fit two positive thermal resistances from steady or transient observations."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from thermal_network import simulate_thermal_network


@dataclass
class EstimationResult:
    interface_resistance: float
    cooling_resistance: float
    converged: bool
    message: str
    evaluations: int
    rank: int
    singular_values: np.ndarray
    condition_number: float
    identifiable: bool
    at_bound: bool
    rmse: float
    weighted_rmse: float
    sensitivity_matrix: np.ndarray
    predicted_component: np.ndarray
    predicted_heatsink: np.ndarray


def estimate_resistances(
    time, component_observations=None, heatsink_observations=None, *,
    power=20.0, component_capacitance=10.0, heatsink_capacitance=40.0,
    ambient_temperature=20.0, initial_temperatures=None,
    mode="transient", sigma_component=0.2, sigma_heatsink=0.2,
    initial_guess=(0.4, 0.8), bounds=(0.02, 3.0), rank_rtol=1e-6
):
    """Estimate R1 and R2 in K/W using weighted nonlinear least squares.

    Arrays align with time; NaN means an absent reading, None an absent sensor.
    Steady-state mode assumes every observation is an equilibrium measurement
    under the same known power and ambient temperature; time is just an index.
    Transient mode assumes known constant capacitances and initial temperatures
    (ambient by default). Sigmas are assumed independent sensor noise in K.
    Rank is local numerical rank in log-resistance coordinates, not proof of
    global or practical identifiability. Rank-deficient fits are candidates only.
    """
    time = np.asarray(time, dtype=float)
    if mode not in ("steady_state", "transient"):
        raise ValueError("Invalid observation mode.")
    if (time.ndim != 1 or len(time) < (2 if mode == "transient" else 1)
            or not np.all(np.isfinite(time)) or time[0] < 0
            or not np.all(np.diff(time) > 0)):
        raise ValueError("Time must be finite, nonnegative and strictly increasing.")
    if not np.isfinite(power) or power < 0:
        raise ValueError("Power must be finite and nonnegative.")
    if not np.isfinite(ambient_temperature) or ambient_temperature < -273.15:
        raise ValueError("Invalid ambient temperature.")
    for value in (component_capacitance, heatsink_capacitance,
                  sigma_component, sigma_heatsink):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Capacitances and sensor sigmas must be positive and finite.")
    if not np.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be between zero and one.")
    lower, upper = [np.broadcast_to(np.asarray(x, dtype=float), (2,)) for x in bounds]
    guess = np.asarray(initial_guess, dtype=float)
    if (guess.shape != (2,) or not np.all(np.isfinite([lower, upper, guess]))
            or np.any(lower <= 0) or np.any(upper <= lower)
            or np.any(guess < lower) or np.any(guess > upper)):
        raise ValueError("Supply positive ordered bounds and an initial guess within them.")

    def prepare(observations):
        if observations is None:
            return np.full(time.shape, np.nan)
        array = np.asarray(observations, dtype=float)
        if array.shape != time.shape or np.any(np.isinf(array)):
            raise ValueError("Observations must align with time; missing values use NaN.")
        return array

    observed1 = prepare(component_observations)
    observed2 = prepare(heatsink_observations)
    mask1, mask2 = np.isfinite(observed1), np.isfinite(observed2)
    if not (mask1.any() or mask2.any()):
        raise ValueError("At least one temperature observation is required.")

    def predict(log_resistances):
        r1, r2 = np.exp(log_resistances)
        if mode == "steady_state":
            return (np.full(time.shape, ambient_temperature + power * (r1 + r2)),
                    np.full(time.shape, ambient_temperature + power * r2))
        return simulate_thermal_network(time, power, r1, r2,
                                        component_capacitance, heatsink_capacitance,
                                        ambient_temperature, initial_temperatures)

    def residuals(log_resistances, weighted=True):
        t1, t2 = predict(log_resistances)
        e1, e2 = t1[mask1] - observed1[mask1], t2[mask2] - observed2[mask2]
        if weighted:
            e1, e2 = e1 / sigma_component, e2 / sigma_heatsink
        return np.concatenate((e1, e2))

    fit = least_squares(residuals, np.log(guess),
                        bounds=(np.log(lower), np.log(upper)),
                        jac="3-point", method="trf", max_nfev=200,
                        ftol=1e-9, xtol=1e-9, gtol=1e-9)
    r1, r2 = np.exp(fit.x)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    singular = np.pad(singular, (0, 2 - len(singular)))
    threshold = max(rank_rtol * singular[0], 1e-10)
    rank = int(np.sum(singular > threshold))
    condition = float(singular[0] / singular[1]) if rank == 2 else float("inf")
    pred1, pred2 = predict(fit.x)
    return EstimationResult(
        float(r1), float(r2), bool(fit.success), str(fit.message), int(fit.nfev),
        rank, singular, condition, bool(fit.success and rank == 2),
        bool(np.any(fit.active_mask != 0)),
        float(np.sqrt(np.mean(residuals(fit.x, weighted=False) ** 2))),
        float(np.sqrt(np.mean(fit.fun ** 2))),
        fit.jac, pred1, pred2
    )