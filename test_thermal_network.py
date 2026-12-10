import unittest
import numpy as np
from scipy.integrate import trapezoid
from thermal_network import simulate_thermal_network


class TestThermalNetwork(unittest.TestCase):
    def test_initial_conditions(self):
        t1, t2 = simulate_thermal_network([0, 1], 20, .25, .75, 10, 40)
        self.assertAlmostEqual(t1[0], 20)
        self.assertAlmostEqual(t2[0], 20)

    def test_zero_power_at_ambient(self):
        t1, t2 = simulate_thermal_network([0, 100], 0, .25, .75, 10, 40)
        np.testing.assert_allclose(t1, [20, 20], atol=1e-8)
        np.testing.assert_allclose(t2, [20, 20], atol=1e-8)

    def test_steady_state(self):
        t1, t2 = simulate_thermal_network([0, 1000], 20, .25, .75, 10, 40)
        self.assertAlmostEqual(t1[-1], 40, places=5)
        self.assertAlmostEqual(t2[-1], 35, places=5)

    def test_nonambient_initial_state(self):
        t1, t2 = simulate_thermal_network([0, 1000], 0, .25, .75, 10, 40,
                                          initial_temperatures=[50, 35])
        self.assertAlmostEqual(t1[0], 50)
        self.assertAlmostEqual(t2[0], 35)
        self.assertAlmostEqual(t1[-1], 20, places=5)
        self.assertAlmostEqual(t2[-1], 20, places=5)

    def test_initial_heating_rate(self):
        dt = 1e-5
        t1, t2 = simulate_thermal_network([0, dt], 20, .25, .75, 10, 40)
        self.assertAlmostEqual((t1[1]-t1[0])/dt, 2, places=4)
        self.assertAlmostEqual((t2[1]-t2[0])/dt, 0, places=4)

    def test_energy_conservation(self):
        time = np.linspace(0, 120, 12001)
        t1, t2 = simulate_thermal_network(time, 20, .25, .75, 10, 40)
        energy_input = 2400
        energy_stored = 10*(t1[-1]-20) + 40*(t2[-1]-20)
        energy_lost = trapezoid((t2-20)/.75, time)
        self.assertAlmostEqual(energy_stored + energy_lost, energy_input, places=3)

    def test_degradation_scenarios(self):
        a1, a2 = simulate_thermal_network([0, 1000], 20, .5, .75, 10, 40)
        b1, b2 = simulate_thermal_network([0, 1000], 20, .25, 1, 10, 40)
        self.assertAlmostEqual(a1[-1], 45, places=5)
        self.assertAlmostEqual(b1[-1], 45, places=5)
        self.assertAlmostEqual(a2[-1], 35, places=5)
        self.assertAlmostEqual(b2[-1], 40, places=5)

    def test_invalid_inputs(self):
        for args in [([0, 0], 20, .25, .75, 10, 40),
                     ([0, 1], -20, .25, .75, 10, 40),
                     ([0, 1], 20, 0, .75, 10, 40),
                     ([0, 1], 20, .25, .75, -10, 40),
                     ([0, 1], 20, np.nan, .75, 10, 40)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    simulate_thermal_network(*args)


if __name__ == "__main__":
    unittest.main()
