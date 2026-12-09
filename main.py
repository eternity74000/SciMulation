import math

from thermal_conduction_calculator import heat_transfer_rate, temp_distribution
from visualisation import plot_temperature_distribution, plot_comparison
from numerical_solver import steady_state_solver
from verification import (
    pointwise_error,
    maximum_error,
    mean_absolute_error,
    root_mean_square_error,
    residual_error,
    energy_balance
)


def main():

    thermal_conductivity = 205
    cross_sectional_area = 0.01
    left_boundary_temp = 100
    right_boundary_temp = 20
    length = 0.2
    number_of_nodes = 11
    tolerance = 0.001
    maximum_iterations = 10000

    dx = length / (number_of_nodes - 1)

    heat_rate = heat_transfer_rate(
        thermal_conductivity,
        cross_sectional_area,
        left_boundary_temp,
        right_boundary_temp,
        length
    )

    position_list, temp_list = temp_distribution(
        left_boundary_temp,
        right_boundary_temp,
        length,
        number_of_nodes
    )

    (
        position_list_numerical,
        temp_list_new,
        completed_iterations,
        converge,
        max_difference
    ) = steady_state_solver(
        left_boundary_temp,
        right_boundary_temp,
        length,
        number_of_nodes,
        tolerance,
        maximum_iterations
    )

    if len(position_list) != len(position_list_numerical):
        raise ValueError("Analytical and numerical grids have different lengths.")

    for i in range(len(position_list)):
        if not math.isclose(
            position_list[i],
            position_list_numerical[i],
            rel_tol=1e-9,
            abs_tol=1e-12
        ):
            raise ValueError("Analytical and numerical node positions do not match.")

    error_list = pointwise_error(temp_list, temp_list_new)

    max_error = maximum_error(error_list)
    mae = mean_absolute_error(error_list)
    rmse = root_mean_square_error(error_list)

    residual_list = residual_error(temp_list_new, dx)

    max_residual = maximum_error(residual_list)
    rms_residual = root_mean_square_error(residual_list)

    (
        heat_transfer_list,
        global_imbalance,
        maximum_local_imbalance,
        heat_transfer_variation
    ) = energy_balance(
        temp_list_new,
        dx,
        thermal_conductivity,
        cross_sectional_area
    )

    print("\n" + "=" * 60)
    print("           SCIMULATION THERMAL SIMULATOR")
    print("              NUMERICAL VERIFICATION REPORT")
    print("=" * 60)

    print("\nSIMULATION PARAMETERS")
    print("-" * 60)

    print(f"Thermal conductivity       : {thermal_conductivity} W/(m K)")
    print(f"Cross-sectional area       : {cross_sectional_area} m²")
    print(f"Rod length                 : {length} m")
    print(f"Number of nodes            : {number_of_nodes}")
    print(f"Spatial step               : {dx:.6f} m")
    print(f"Left boundary temperature  : {left_boundary_temp} °C")
    print(f"Right boundary temperature : {right_boundary_temp} °C")
    print(f"Solver tolerance           : {tolerance:.6f} K")
    print(f"Maximum iterations allowed : {maximum_iterations}")

    print("\nSOLVER PERFORMANCE")
    print("-" * 60)

    if converge:
        print("Convergence status         : Converged")
    else:
        print("Convergence status         : NOT CONVERGED")
        print("WARNING: Numerical results may be unreliable.")

    print(f"Completed iterations       : {completed_iterations}")
    print(f"Final iteration change     : {max_difference:.6e} K")

    print("\nNUMERICAL ACCURACY")
    print("-" * 60)

    print(f"Maximum absolute error     : {max_error:.6e} K")
    print(f"Mean absolute error        : {mae:.6e} K")
    print(f"Root mean square error     : {rmse:.6e} K")

    print("\nRESIDUAL ANALYSIS")
    print("-" * 60)

    print(f"Maximum absolute residual  : {max_residual:.6e} K/m²")
    print(f"RMS residual               : {rms_residual:.6e} K/m²")

    print("\nENERGY BALANCE")
    print("-" * 60)

    print(f"Analytical heat transfer   : {heat_rate:.6f} W")
    print(f"Numerical heat transfer in : {heat_transfer_list[0]:.6f} W")
    print(f"Numerical heat transfer out: {heat_transfer_list[-1]:.6f} W")
    print(f"Global energy imbalance    : {global_imbalance:.6e} W")
    print(f"Maximum local imbalance    : {maximum_local_imbalance:.6e} W")
    print(f"Heat transfer variation    : {heat_transfer_variation:.6e} W")

    print("\nNODE-WISE VERIFICATION")
    print("-" * 60)

    print(
        f"{'Node':<6}"
        f"{'Position (m)':<15}"
        f"{'Exact (°C)':<15}"
        f"{'Numerical (°C)':<18}"
        f"{'Error (K)'}"
    )

    for i in range(number_of_nodes):
        print(
            f"{i:<6}"
            f"{position_list[i]:<15.6f}"
            f"{temp_list[i]:<15.6f}"
            f"{temp_list_new[i]:<18.6f}"
            f"{error_list[i]:.6e}"
        )

    print("\n" + "=" * 60)
    print("              END OF VERIFICATION REPORT")
    print("=" * 60)

    plot_comparison(
        position_list,
        temp_list,
        position_list_numerical,
        temp_list_new
    )


if __name__ == "__main__":
    main()