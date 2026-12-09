import unittest
#unittest.TestCase: Base class for organising tests
#assertEqual(): Checks whether two values are equal
#assertAlmostEqual(): Compares floating-point numbers within a specified precision
#assertRaises(): Checks whether a function raises an expected exception
#unittest.main(): Executes the tests
from verification import (
    pointwise_error,
    maximum_error,
    mean_absolute_error,
    root_mean_square_error,
    residual_error,
    energy_balance
)

class TestPointwiseError(unittest.TestCase):
    
    def test_identical_temperatures(self):
        analytical_temperatures = [100, 80, 60, 40, 20]
        numerical_temperatures = [100, 80, 60, 40, 20]
        expected_error = [0, 0, 0, 0, 0]

        actual_error = pointwise_error(analytical_temperatures, numerical_temperatures)

        self.assertEqual(actual_error, expected_error)

    def test_different_temperatures(self):
        analytical_temperatures = [100, 80, 60, 40, 20]
        numerical_temperatures = [100, 79, 58, 39, 20]
        expected_error = [0, 1, 2, 1, 0]
        actual_error = pointwise_error(analytical_temperatures, numerical_temperatures)
        
        self.assertEqual(actual_error, expected_error)

    def test_absolute_difference(self):
        analytical_temperatures = [100, 80, 60, 40, 20]
        numerical_temperatures = [100, 82, 57, 43, 20]
        expected_error = [0, 2, 3, 3, 0]

        actual_error = pointwise_error(analytical_temperatures, numerical_temperatures)

        self.assertEqual(actual_error, expected_error)

    def test_unequal_lengths(self):
        analytical_temperatures = [100, 80, 60]
        numerical_temperatures = [100, 80]

        with self.assertRaises(ValueError):
            pointwise_error(analytical_temperatures, numerical_temperatures)

    def test_empty_lists(self):
        analytical_temperatures = []
        numerical_temperatures = []

        with self.assertRaises(ValueError):
            pointwise_error(analytical_temperatures, numerical_temperatures)


class TestMaximumError(unittest.TestCase):

    def test_zero_errors(self):
        error_list = [0, 0, 0]
        expected_error = 0

        actual_error = maximum_error(error_list)

        self.assertEqual(actual_error, expected_error)

    def test_positive_errors(self):
        error_list = [0, 1, 2, 1, 0]
        expected_error = 2

        actual_error = maximum_error(error_list)

        self.assertEqual(actual_error, expected_error)

    def test_signed_errors(self):
        error_list = [-1, 2, -3]
        expected_error = 3

        actual_error = maximum_error(error_list)

        self.assertEqual(actual_error, expected_error)

    def test_empty_list(self):
        error_list = []

        with self.assertRaises(ValueError):
            maximum_error(error_list)
        
class TestMeanAbsoluteError(unittest.TestCase):

    def test_zero_errors(self):
        error_list = [0, 0, 0]
        expected_error = 0.0

        actual_error = mean_absolute_error(error_list)

        self.assertAlmostEqual(actual_error, expected_error, places=7)

    def test_positive_errors(self):
        error_list = [0, 1, 2, 1, 0]
        expected_error = 0.8

        actual_error = mean_absolute_error(error_list)

        self.assertAlmostEqual(actual_error, expected_error, places=7)

    def test_signed_errors(self):
        error_list = [-1, 2, -3]
        expected_error = 2.0

        actual_error = mean_absolute_error(error_list)

        self.assertAlmostEqual(actual_error, expected_error, places=7)

    def test_empty_list(self):
        error_list = []

        with self.assertRaises(ValueError):
            mean_absolute_error(error_list)


class TestRootMeanSquareError(unittest.TestCase):

    def test_zero_errors(self):
        error_list = [0, 0, 0]
        expected_error = 0.0

        actual_error = root_mean_square_error(error_list)

        self.assertAlmostEqual(actual_error, expected_error, places=7)

    def test_positive_errors(self):
        error_list = [0, 1, 2, 1, 0]
        expected_error = 1.0954451150103321

        actual_error = root_mean_square_error(error_list)

        self.assertAlmostEqual(actual_error, expected_error, places=7)

    def test_signed_errors(self):
        error_list = [-1, 2, -3]
        expected_error = 2.160246899469287

        actual_error = root_mean_square_error(error_list)

        self.assertAlmostEqual(actual_error, expected_error, places=7)

    def test_empty_list(self):
        error_list = []

        with self.assertRaises(ValueError):
            root_mean_square_error(error_list)


class TestResidualError(unittest.TestCase):

    def test_linear_temperature_distribution(self):
        numerical_temperature = [100, 80, 60, 40, 20]
        dx = 0.25
        expected_residual = [0.0, 0.0, 0.0]

        actual_residual = residual_error(numerical_temperature, dx)

        self.assertEqual(actual_residual, expected_residual)

    def test_nonlinear_temperature_distribution(self):
        numerical_temperature = [100, 79, 58, 39, 20]
        dx = 0.25
        expected_residual = [0.0, 32.0, 0.0]

        actual_residual = residual_error(numerical_temperature, dx)

        self.assertEqual(actual_residual, expected_residual)

    def test_constant_temperature_distribution(self):
        numerical_temperature = [50, 50, 50]
        dx = 0.1
        expected_residual = [0.0]

        actual_residual = residual_error(numerical_temperature, dx)

        self.assertEqual(actual_residual, expected_residual)

    def test_negative_residual(self):
        numerical_temperature = [100, 70, 20]
        dx = 0.5
        expected_residual = [-80.0]

        actual_residual = residual_error(numerical_temperature, dx)

        self.assertEqual(actual_residual, expected_residual)

    def test_insufficient_nodes(self):
        numerical_temperature = [100, 20]
        dx = 0.5

        with self.assertRaises(ValueError):
            residual_error(numerical_temperature, dx)

    def test_invalid_grid_spacing(self):
        numerical_temperature = [100, 60, 20]
        dx = 0

        with self.assertRaises(ValueError):
            residual_error(numerical_temperature, dx)


class TestEnergyBalance(unittest.TestCase):

    def test_perfect_energy_balance(self):
        numerical_temperature = [100, 80, 60, 40, 20]
        dx = 0.25
        thermal_conductivity = 200
        cross_sectional_area = 0.01

        expected_heat_transfer = [160.0, 160.0, 160.0, 160.0]
        expected_global_imbalance = 0.0
        expected_local_imbalance = 0.0
        expected_variation = 0.0

        heat_transfer, global_imbalance, local_imbalance, variation = energy_balance(
            numerical_temperature, dx, thermal_conductivity, cross_sectional_area
        )

        self.assertEqual(heat_transfer, expected_heat_transfer)
        self.assertAlmostEqual(global_imbalance, expected_global_imbalance, places=7)
        self.assertAlmostEqual(local_imbalance, expected_local_imbalance, places=7)
        self.assertAlmostEqual(variation, expected_variation, places=7)

    def test_energy_imbalance(self):
        numerical_temperature = [100, 79, 58, 39, 20]
        dx = 0.25
        thermal_conductivity = 200
        cross_sectional_area = 0.01

        expected_heat_transfer = [168.0, 168.0, 152.0, 152.0]
        expected_global_imbalance = 16.0
        expected_local_imbalance = 16.0
        expected_variation = 16.0

        heat_transfer, global_imbalance, local_imbalance, variation = energy_balance(
            numerical_temperature, dx, thermal_conductivity, cross_sectional_area
        )

        self.assertEqual(heat_transfer, expected_heat_transfer)
        self.assertAlmostEqual(global_imbalance, expected_global_imbalance, places=7)
        self.assertAlmostEqual(local_imbalance, expected_local_imbalance, places=7)
        self.assertAlmostEqual(variation, expected_variation, places=7)

    def test_constant_temperature(self):
        numerical_temperature = [50, 50, 50]
        dx = 0.25
        thermal_conductivity = 200
        cross_sectional_area = 0.01

        heat_transfer, global_imbalance, local_imbalance, variation = energy_balance(
            numerical_temperature, dx, thermal_conductivity, cross_sectional_area
        )

        self.assertEqual(heat_transfer, [0.0, 0.0])
        self.assertAlmostEqual(global_imbalance, 0.0, places=7)
        self.assertAlmostEqual(local_imbalance, 0.0, places=7)
        self.assertAlmostEqual(variation, 0.0, places=7)

    def test_reverse_heat_transfer(self):
        numerical_temperature = [20, 40, 60, 80, 100]
        dx = 0.25
        thermal_conductivity = 200
        cross_sectional_area = 0.01

        heat_transfer, global_imbalance, local_imbalance, variation = energy_balance(
            numerical_temperature, dx, thermal_conductivity, cross_sectional_area
        )

        self.assertEqual(heat_transfer, [-160.0, -160.0, -160.0, -160.0])
        self.assertAlmostEqual(global_imbalance, 0.0, places=7)
        self.assertAlmostEqual(local_imbalance, 0.0, places=7)
        self.assertAlmostEqual(variation, 0.0, places=7)

    def test_local_imbalance_and_variation(self):
        numerical_temperature = [100, 90, 70, 40, 0]
        dx = 0.25
        thermal_conductivity = 200
        cross_sectional_area = 0.01

        heat_transfer, global_imbalance, local_imbalance, variation = energy_balance(
            numerical_temperature, dx, thermal_conductivity, cross_sectional_area
        )

        self.assertEqual(heat_transfer, [80.0, 160.0, 240.0, 320.0])
        self.assertAlmostEqual(global_imbalance, 240.0, places=7)
        self.assertAlmostEqual(local_imbalance, 80.0, places=7)
        self.assertAlmostEqual(variation, 240.0, places=7)

    def test_insufficient_nodes(self):
        with self.assertRaises(ValueError):
            energy_balance([100, 20], 0.25, 200, 0.01)

    def test_invalid_grid_spacing(self):
        with self.assertRaises(ValueError):
            energy_balance([100, 60, 20], 0, 200, 0.01)

    def test_invalid_thermal_conductivity(self):
        with self.assertRaises(ValueError):
            energy_balance([100, 60, 20], 0.25, 0, 0.01)

    def test_invalid_cross_sectional_area(self):
        with self.assertRaises(ValueError):
            energy_balance([100, 60, 20], 0.25, 200, 0)


if __name__ == "__main__":
    unittest.main()