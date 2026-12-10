from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from thermal_network import simulate_thermal_network


def main():
    time = np.linspace(0, 300, 151)
    cases = {
        "Healthy": (.25, .75),
        "Interface degradation": (.5, .75),
        "Cooling degradation": (.25, 1.0)
    }
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (r1, r2) in cases.items():
        t1, t2 = simulate_thermal_network(time, 20, r1, r2, 10, 40)
        axes[0].plot(time, t1, label=name)
        axes[1].plot(time, t2, label=name)
        np.savetxt(output / (name.lower().replace(" ", "_") + ".csv"),
                   np.column_stack((time, t1, t2)), delimiter=",",
                   header="time_s,component_temp_c,heatsink_temp_c", comments="")
        print(f"{name:24s}  T1={t1[-1]:.3f} C  T2={t2[-1]:.3f} C")
    for ax, title in zip(axes, ["Component temperature", "Heat sink temperature"]):
        ax.set(title=title, xlabel="Time (s)", ylabel="Temperature (deg C)")
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("SciMulation | Synthetic thermal degradation experiments")
    fig.tight_layout()
    fig.savefig(output / "degradation_comparison.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
