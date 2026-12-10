import unittest
import numpy as np
from scipy.linalg import expm
from parameter_estimation import estimate_resistances


def independent_transient(time, r1=.5, r2=.75):
    """Exact constant-power linear ODE solution via matrix exponential."""
    c1, c2, p, ambient = 10., 40., 20., 20.
    a = np.array([[-1/(c1*r1), 1/(c1*r1)],
                  [1/(c2*r1), -(1/r1+1/r2)/c2]])
    steady = np.array([p*(r1+r2), p*r2])
    return np.array([ambient + steady - expm(a*t) @ steady for t in time]).T


class TestParameterEstimation(unittest.TestCase):
    def test_steady_two_sensors(self):
        fit = estimate_resistances([0], [45], [35], mode="steady_state")
        self.assertTrue(fit.identifiable)
        self.assertAlmostEqual(fit.interface_resistance, .5, places=6)
        self.assertAlmostEqual(fit.cooling_resistance, .75, places=6)

    def test_steady_one_sensor(self):
        fit = estimate_resistances([0], [45], mode="steady_state")
        self.assertTrue(fit.converged)
        self.assertFalse(fit.identifiable)
        self.assertEqual(fit.rank, 1)
        self.assertAlmostEqual(fit.interface_resistance + fit.cooling_resistance, 1.25, places=6)

    def test_repeated_steady_measurements_do_not_fix_rank(self):
        fit = estimate_resistances([0, 1, 2], [45, 45, 45], mode="steady_state")
        self.assertEqual(fit.rank, 1)

    def test_steady_heatsink_only(self):
        fit = estimate_resistances([0], None, [35], mode="steady_state")
        self.assertEqual(fit.rank, 1)
        self.assertAlmostEqual(fit.cooling_resistance, .75, places=6)

    def test_transient_two_sensors_independent_reference(self):
        time = np.linspace(0, 180, 31)
        t1, t2 = independent_transient(time)
        fit = estimate_resistances(time, t1, t2)
        self.assertTrue(fit.identifiable)
        self.assertAlmostEqual(fit.interface_resistance, .5, places=5)
        self.assertAlmostEqual(fit.cooling_resistance, .75, places=5)

    def test_transient_one_sensor_independent_reference(self):
        time = np.linspace(0, 180, 31)
        t1, _ = independent_transient(time)
        fit = estimate_resistances(time, t1)
        self.assertTrue(fit.identifiable)
        self.assertAlmostEqual(fit.interface_resistance, .5, places=5)
        self.assertAlmostEqual(fit.cooling_resistance, .75, places=5)

    def test_noisy_recovery(self):
        time = np.linspace(0, 180, 61)
        t1, t2 = independent_transient(time, .25, 1.)
        rng = np.random.default_rng(42)
        fit = estimate_resistances(time, t1+rng.normal(0,.2,len(time)),
                                   t2+rng.normal(0,.2,len(time)))
        self.assertTrue(fit.identifiable)
        self.assertAlmostEqual(fit.interface_resistance, .25, delta=.02)
        self.assertAlmostEqual(fit.cooling_resistance, 1., delta=.02)

    def test_missing_readings(self):
        time = np.linspace(0, 180, 31)
        t1, t2 = independent_transient(time)
        t1[::3] = np.nan
        t2[1::3] = np.nan
        fit = estimate_resistances(time, t1, t2)
        self.assertTrue(fit.identifiable)
        self.assertAlmostEqual(fit.interface_resistance, .5, places=5)

    def test_zero_power_at_equilibrium(self):
        fit = estimate_resistances([0, 1], [20, 20], [20, 20], power=0)
        self.assertEqual(fit.rank, 0)
        self.assertFalse(fit.identifiable)

    def test_invalid_inputs(self):
        for args, kwargs in [(([0], [45]), {}), (([0,1],), {}),
                             (([0,1], [45]), {}), (([0,1], [45,np.inf]), {}),
                             (([0,1], [45,45]), {"sigma_component":0}),
                             (([0,1], [45,45]), {"initial_guess":(-.5,.75)})]:
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    estimate_resistances(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
