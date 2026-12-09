from thermal_conduction_calculator import heat_transfer_rate
import math

def pointwise_error(analytical_temperatures, numerical_temperatures):
    if len(analytical_temperatures) != len(numerical_temperatures):
        raise ValueError("Length of lists are not equal.")
    elif len(analytical_temperatures) == 0 or len(numerical_temperatures) == 0:
        raise ValueError("Either or both lists are empty.")

    error = []

    for i in range(len(analytical_temperatures)):
        error.append(abs(analytical_temperatures[i] - numerical_temperatures[i]))

    return error


def maximum_error(error_list):
    if len(error_list) == 0:
        raise ValueError("Error List is empty.")

    absolute_list = []
    for i in error_list:
        absolute_list.append(abs(i))
    largest_error = max(absolute_list)

    return largest_error


def mean_absolute_error(error_list):
    if len(error_list) == 0:
        raise ValueError("Error List is empty.")

    sum_error = 0
    for i in error_list:
        sum_error += abs(i)
    mean_error = sum_error / len(error_list)

    return mean_error


def root_mean_square_error(error_list):
    if len(error_list) == 0:
        raise ValueError("Error List is empty.")

    squared_sum = 0
    for i in error_list:
        squared_sum += i**2
    mean_squared_error = squared_sum / len(error_list)

    return math.sqrt(mean_squared_error)

def residual_error(numerical_temperature, dx):
    if len(numerical_temperature) <3:
        raise ValueError("Atleast three temperature nodes required.")
    elif dx <= 0:
        raise ValueError("Value of dx should be greater than 0.")

    residual_list = []
        
    for i in range(1, len(numerical_temperature)-1):
        left_temp = numerical_temperature[i-1]
        temp = numerical_temperature [i]
        right_temp = numerical_temperature[i+1]
        error = (left_temp - 2*temp + right_temp)/(dx**2)
        residual_list.append(error)
    return residual_list

def energy_balance(numerical_temperature, dx, thermal_conductivity, cross_sectional_area):
    if len(numerical_temperature) <3:
         raise ValueError("Atleast three temperature nodes required.")
    elif dx <= 0:
        raise ValueError("Value of dx should be greater than 0.")
    elif thermal_conductivity <= 0:
        raise ValueError("Thermal conductivity has to be positive.")
    elif cross_sectional_area <= 0:
        raise ValueError("Cross Sectional Area should be positive.")

    heat_transfer_list = []
    for i in range (1, len(numerical_temperature)):
        heat_transfer_list.append(heat_transfer_rate(thermal_conductivity, cross_sectional_area, numerical_temperature[i-1], numerical_temperature[i], dx))

    absolute_difference = abs(heat_transfer_list[0]-heat_transfer_list[-1])

    local_imbalance_list = []
    for i in range (1, len(heat_transfer_list)):
        local_imbalance_list.append(abs(heat_transfer_list[i-1]-heat_transfer_list[i]))

    maximum_local_imbalance = max(local_imbalance_list)

    heat_transfer_variation = max(heat_transfer_list)-min(heat_transfer_list)

    return heat_transfer_list, absolute_difference, maximum_local_imbalance, heat_transfer_variation
        

	
        
    
    
	

	