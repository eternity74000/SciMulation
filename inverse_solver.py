import math


def estimate_thermal_conductivity(
    measured_heat_rate,
    cross_sectional_area,
    left_boundary_temp,
    right_boundary_temp,
    length
):

    inputs = [
        measured_heat_rate,
        cross_sectional_area,
        left_boundary_temp,
        right_boundary_temp,
        length
    ]

    if not all(math.isfinite(value) for value in inputs):
        raise ValueError("All input values must be finite.")

    if cross_sectional_area <= 0:
        raise ValueError("Cross-sectional area must be positive.")

    if length <= 0:
        raise ValueError("Length must be positive.")

    if left_boundary_temp < -273.15 or right_boundary_temp < -273.15:
        raise ValueError("Temperature cannot be below absolute zero.")

    temperature_difference = left_boundary_temp - right_boundary_temp

    if temperature_difference == 0:
        raise ValueError(
            "Thermal conductivity cannot be identified "
            "when the temperature difference is zero."
        )

    estimated_conductivity = (
        measured_heat_rate * length
    ) / (
        cross_sectional_area * temperature_difference
    )

    if not math.isfinite(estimated_conductivity):
        raise ValueError("Estimated conductivity must be finite.")

    if estimated_conductivity <= 0:
        raise ValueError(
            "Measurements are inconsistent with positive thermal conductivity."
        )

    return estimated_conductivity


def estimate_thermal_resistance(
    measured_heat_rate,
    left_boundary_temp,
    right_boundary_temp
):

    inputs = [
        measured_heat_rate,
        left_boundary_temp,
        right_boundary_temp
    ]

    if not all(math.isfinite(value) for value in inputs):
        raise ValueError("All input values must be finite.")

    if left_boundary_temp < -273.15 or right_boundary_temp < -273.15:
        raise ValueError("Temperature cannot be below absolute zero.")

    if measured_heat_rate == 0:
        raise ValueError(
            "Thermal resistance cannot be estimated from zero heat transfer."
        )

    temperature_difference = left_boundary_temp - right_boundary_temp

    estimated_resistance = temperature_difference / measured_heat_rate

    if not math.isfinite(estimated_resistance):
        raise ValueError("Estimated resistance must be finite.")

    if estimated_resistance <= 0:
        raise ValueError(
            "Measurements are inconsistent with positive thermal resistance."
        )

    return estimated_resistance