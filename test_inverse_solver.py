import unittest
import math

from inverse_solver import (
    estimate_thermal_conductivity,
    estimate_thermal_resistance
)

from thermal_conduction_calculator import heat_transfer_rate


class TestInverseThermalConductivity(unittest.TestCase):

    def test_aluminium_conductivity(self):
        actual = estimate_thermal_conductivity(
            820, 0.01, 100, 20, 0.2
        )

        self.assertAlmostEqual(actual, 205, places=7)

    def test_copper_conductivity(self):
        actual = estimate_thermal_conductivity(
            1600, 0.01, 100, 20, 0.2
        )

        self.assertAlmostEqual(actual, 400, places=7)

    def test_steel_conductivity(self):
        actual = estimate_thermal_conductivity(
            200, 0.01, 100, 20, 0.2
        )

        self.assertAlmostEqual(actual, 50, places=7)

    def test_reverse_heat_transfer(self):
        actual = estimate_thermal_conductivity(
            -820, 0.01, 20, 100, 0.2
        )

        self.assertAlmostEqual(actual, 205, places=7)

    def test_zero_temperature_difference(self):
        with self.assertRaises(ValueError):
            estimate_thermal_conductivity(
                0, 0.01, 50, 50, 0.2
            )

    def test_inconsistent_heat_transfer_direction(self):
        with self.assertRaises(ValueError):
            estimate_thermal_conductivity(
                -820, 0.01, 100, 20, 0.2
            )

    def test_zero_heat_transfer(self):
        with self.assertRaises(ValueError):
            estimate_thermal_conductivity(
                0, 0.01, 100, 20, 0.2
            )

    def test_invalid_cross_sectional_area(self):
        for area in [0, -0.01]:
            with self.subTest(area=area):
                with self.assertRaises(ValueError):
                    estimate_thermal_conductivity(
                        820, area, 100, 20, 0.2
                    )

    def test_invalid_length(self):
        for length in [0, -0.2]:
            with self.subTest(length=length):
                with self.assertRaises(ValueError):
                    estimate_thermal_conductivity(
                        820, 0.01, 100, 20, length
                    )

    def test_invalid_temperature(self):
        with self.assertRaises(ValueError):
            estimate_thermal_conductivity(
                820, 0.01, 100, -300, 0.2
            )

    def test_non_finite_inputs(self):
        valid_inputs = [820, 0.01, 100, 20, 0.2]

        for index in range(len(valid_inputs)):
            for invalid_value in [math.nan, math.inf, -math.inf]:

                inputs = valid_inputs.copy()
                inputs[index] = invalid_value

                with self.subTest(
                    index=index,
                    invalid_value=invalid_value
                ):
                    with self.assertRaises(ValueError):
                        estimate_thermal_conductivity(*inputs)


class TestInverseThermalResistance(unittest.TestCase):

    def test_positive_thermal_resistance(self):
        actual = estimate_thermal_resistance(
            20, 40, 20
        )

        self.assertAlmostEqual(actual, 1.0, places=7)

    def test_reverse_heat_transfer(self):
        actual = estimate_thermal_resistance(
            -20, 20, 40
        )

        self.assertAlmostEqual(actual, 1.0, places=7)

    def test_zero_heat_transfer(self):
        with self.assertRaises(ValueError):
            estimate_thermal_resistance(
                0, 40, 20
            )

    def test_inconsistent_measurements(self):
        invalid_cases = [
            (-20, 40, 20),
            (20, 40, 40),
            (20, 100, -300)
        ]

        for inputs in invalid_cases:
            with self.subTest(inputs=inputs):
                with self.assertRaises(ValueError):
                    estimate_thermal_resistance(*inputs)

    def test_non_finite_inputs(self):
        valid_inputs = [20, 40, 20]

        for index in range(len(valid_inputs)):
            for invalid_value in [math.nan, math.inf, -math.inf]:

                inputs = valid_inputs.copy()
                inputs[index] = invalid_value

                with self.subTest(
                    index=index,
                    invalid_value=invalid_value
                ):
                    with self.assertRaises(ValueError):
                        estimate_thermal_resistance(*inputs)


class TestForwardInverseIntegration(unittest.TestCase):

    def test_conductivity_recovery(self):

        known_conductivity = 205
        cross_sectional_area = 0.01
        left_boundary_temp = 100
        right_boundary_temp = 20
        length = 0.2

        simulated_heat_rate = heat_transfer_rate(
            known_conductivity,
            cross_sectional_area,
            left_boundary_temp,
            right_boundary_temp,
            length
        )

        estimated_conductivity = estimate_thermal_conductivity(
            simulated_heat_rate,
            cross_sectional_area,
            left_boundary_temp,
            right_boundary_temp,
            length
        )

        self.assertAlmostEqual(
            estimated_conductivity,
            known_conductivity,
            places=7
        )

    def test_thermal_resistance_recovery(self):

        known_conductivity = 200
        cross_sectional_area = 0.01
        left_boundary_temp = 100
        right_boundary_temp = 20
        length = 0.2

        simulated_heat_rate = heat_transfer_rate(
            known_conductivity,
            cross_sectional_area,
            left_boundary_temp,
            right_boundary_temp,
            length
        )

        expected_resistance = 0.1

        estimated_resistance = estimate_thermal_resistance(
            simulated_heat_rate,
            left_boundary_temp,
            right_boundary_temp
        )

        self.assertAlmostEqual(
            estimated_resistance,
            expected_resistance,
            places=7
        )


if __name__ == "__main__":
    unittest.main()