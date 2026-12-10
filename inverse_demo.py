"""Reproducible synthetic experiment comparing different sensor configurations."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from thermal_network import simulate_thermal_network
from parameter_estimation import estimate_resistances


def main():
    out = Path('outputs/inverse')
    out.mkdir(parents=True, exist_ok=True)
    time = np.linspace(0, 180, 91)
    sigma = .2
    rng = np.random.default_rng(42)
    true_r1, true_r2 = .5, .75
    true1, true2 = simulate_thermal_network(time, 20, true_r1, true_r2, 10, 40)
    obs1 = true1 + rng.normal(0, sigma, len(time))
    obs2 = true2 + rng.normal(0, sigma, len(time))
    np.savetxt(out/'synthetic_measurements.csv', np.column_stack((time, obs1, obs2)),
               delimiter=',', header='time_s,component_temp_c,heatsink_temp_c', comments='')

    cases = {
        'Steady, component only (A)': estimate_resistances([0], [45], mode='steady_state', initial_guess=(.25,1.)),
        'Steady, component only (B)': estimate_resistances([0], [45], mode='steady_state', initial_guess=(.8,.45)),
        'Steady, both sensors': estimate_resistances([0], [45], [35], mode='steady_state'),
        'Transient, component only': estimate_resistances(time, obs1),
        'Transient, both sensors': estimate_resistances(time, obs1, obs2),
    }
    print('SCIMULATION | SYNTHETIC INVERSE EXPERIMENT')
    print('Ground truth: R1=0.500 K/W, R2=0.750 K/W; transient noise sigma=0.2 K')
    print('Steady-state observations are ideal, noise-free examples.')
    print(f'{"Observation setup":33s} {"R1":>9s} {"R2":>9s} {"Rank":>5s} {"Cond.":>9s} {"RMSE K":>9s}')
    with (out/'estimation_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['setup','interface_K_per_W','cooling_K_per_W','rank','condition_number','rmse_K','converged','at_bound','local_full_rank'])
        for name, result in cases.items():
            print(f'{name:33s} {result.interface_resistance:9.4f} {result.cooling_resistance:9.4f} {result.rank:5d} {result.condition_number:9.2f} {result.rmse:9.4f}')
            if not result.identifiable:
                print('  WARNING: parameters are not jointly identifiable; shown values are one candidate.')
            writer.writerow([name,result.interface_resistance,result.cooling_resistance,result.rank,result.condition_number,result.rmse,result.converged,result.at_bound,result.identifiable])

    fit = cases['Transient, both sensors']
    fig, axes = plt.subplots(1, 2, figsize=(11,4.4))
    for ax, observed, predicted, exact, name in zip(axes, (obs1,obs2),
            (fit.predicted_component,fit.predicted_heatsink),(true1,true2),('Component','Heat sink')):
        ax.scatter(time, observed, s=12, alpha=.55, label='Synthetic readings')
        ax.plot(time, predicted, label='Inverse model fit', linewidth=2)
        ax.plot(time, exact, '--', label='Ground truth', linewidth=1)
        ax.set(title=name, xlabel='Time (s)', ylabel='Temperature (°C)')
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle('SciMulation | Noisy transient measurements and inverse fit')
    fig.tight_layout(); fig.savefig(out/'transient_fit.png', dpi=180); plt.close(fig)

    r1 = np.linspace(.05,1.2,150)
    r2 = np.linspace(.05,1.4,150)
    x,y = np.meshgrid(r1,r2)
    j1 = ((20*(x+y)-25)/sigma)**2
    j2 = j1 + ((20*y-15)/sigma)**2
    fig, axes = plt.subplots(1,2,figsize=(10,4.3),sharey=True)
    for ax, objective, title in zip(axes,(j1,j2),('One steady-state sensor','Two steady-state sensors')):
        cs = ax.contourf(x,y,np.log10(1+objective),levels=np.linspace(0,4.5,19),extend='max')
        ax.scatter([true_r1],[true_r2],marker='x',s=75,color='white',label='Ground truth')
        ax.set(title=title,xlabel='Interface resistance (K/W)',ylabel='Cooling resistance (K/W)')
        ax.legend(loc='upper right',fontsize=8)
    fig.colorbar(cs,ax=axes,label='log10(1 + weighted squared residual)',shrink=.8)
    fig.suptitle('Identifiability: a valley of solutions versus an isolated minimum')
    fig.subplots_adjust(left=.1,right=.85,bottom=.15,top=.83,wspace=.3)
    fig.savefig(out/'identifiability_landscape.png',dpi=180); plt.close(fig)


if __name__ == '__main__':
    main()
