from thermal_conduction_calculator import heat_transfer_rate, temp_distribution
from visualisation import plot_temperature_distribution, plot_comparison
from numerical_solver import steady_state_solver

def main():
    thermal_conductivity = 205
    cross_sectional_area = 0.01
    left_boundary_temp = 100
    right_boundary_temp = 20
    length = 0.2
    number_of_nodes = 11
    tolerance = 0.001
    maximum_iterations = 10000

    heat_rate = heat_transfer_rate(thermal_conductivity, cross_sectional_area, left_boundary_temp, right_boundary_temp, length)

    print ("SciMulation Thermal Simulator")
    print (f"Heat transfer rate: {heat_rate:.2f} W")

    position_list, temp_list = temp_distribution(
        left_boundary_temp,
        right_boundary_temp,
        length,
        number_of_nodes
    )
    (position_list_numerical, temp_list_new, completed_iterations, converge, max_difference) = steady_state_solver(left_boundary_temp, right_boundary_temp, length, number_of_nodes, tolerance, maximum_iterations)

    plot_comparison(
    position_list,
    temp_list,
    position_list_numerical,
    temp_list_new
    )

    

if __name__ == "__main__":
    main()
