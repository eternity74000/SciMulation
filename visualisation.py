import matplotlib.pyplot as plt

def plot_temperature_distribution(position_list, temp_list):
    if len(position_list) != len(temp_list):
        raise ValueError("Unequal number of values")
    plt.figure()
    plt.plot(position_list, temp_list, marker = "o")
    plt.xlabel("Position (m)")
    plt.ylabel("Temperature (°C)")
    plt.title("Steady-State Temperature Distribution")
    plt.grid(True)
    plt.show()


def plot_comparison(analytical_positions, analytical_temps,
                    numerical_positions, numerical_temps):

    if len(analytical_positions) != len(analytical_temps):
        raise ValueError("Invalid analytical data")

    if len(numerical_positions) != len(numerical_temps):
        raise ValueError("Invalid numerical data")

    if not analytical_positions or not numerical_positions:
        raise ValueError("Empty simulation data")

    plt.figure(figsize=(9, 6))

    plt.plot(analytical_positions, analytical_temps,
             color="blue",
             linestyle="-",
             label="Analytical Solution")

    plt.plot(numerical_positions, numerical_temps,
             color="red",
             linestyle="--",
             marker="o",
             markersize=5,
             label="Numerical Solution")

    plt.xlabel("Position (m)")
    plt.ylabel("Temperature (°C)")
    plt.title("SciMulation - Analytical vs Numerical Solution")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()