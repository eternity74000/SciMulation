import numpy as np
from scipy.integrate import solve_ivp


def simulate_thermal_network(
    time,
    power,
    interface_resistance,
    cooling_resistance,
    component_capacitance,
    heatsink_capacitance,
    ambient_temperature=20.0,
    initial_temperatures=None
):
    """Return component and heat sink temperatures (deg C).

    Time is in seconds, power in W, resistances in K/W and
    capacitances in J/K. Power and ambient are constant over the run.
    Initial temperatures apply at time[0].
    """
    time = np.asarray(time, dtype=float)
    if (time.ndim != 1 or len(time) < 2 or
            not np.all(np.isfinite(time)) or
            not np.all(np.diff(time) > 0) or time[0] < 0):
        raise ValueError("Time must be finite, nonnegative and strictly increasing.")

    parameters = [interface_resistance, cooling_resistance,
                  component_capacitance, heatsink_capacitance]
    if not all(np.isfinite(v) and v > 0 for v in parameters):
        raise ValueError("Resistances and capacitances must be finite and positive.")
    if not np.isfinite(power) or power < 0:
        raise ValueError("Heating power must be finite and nonnegative.")
    if not np.isfinite(ambient_temperature) or ambient_temperature < -273.15:
        raise ValueError("Invalid ambient temperature.")

    if initial_temperatures is None:
        initial_temperatures = [ambient_temperature, ambient_temperature]
    initial_temperatures = np.asarray(initial_temperatures, dtype=float)
    if (initial_temperatures.shape != (2,) or
            not np.all(np.isfinite(initial_temperatures)) or
            np.any(initial_temperatures < -273.15)):
        raise ValueError("Two valid initial temperatures are required.")

    def temperature_derivatives(t, temperatures):
        component_temp, heatsink_temp = temperatures
        interface_heat = (component_temp - heatsink_temp) / interface_resistance
        cooling_heat = (heatsink_temp - ambient_temperature) / cooling_resistance

        dT1_dt = (power - interface_heat) / component_capacitance
        dT2_dt = (interface_heat - cooling_heat) / heatsink_capacitance
        return [dT1_dt, dT2_dt]

    solution = solve_ivp(
        temperature_derivatives,
        (time[0], time[-1]),
        initial_temperatures,
        t_eval=time,
        method="RK45",
        rtol=1e-8,
        atol=1e-9
    )
    if not solution.success or not np.all(np.isfinite(solution.y)):
        raise RuntimeError(f"Thermal integration failed: {solution.message}")

    return solution.y[0], solution.y[1]
