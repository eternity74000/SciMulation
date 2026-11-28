

def heat_transfer_rate (thermal_conductivity, cross_sectional_area, left_boundary_temp, right_boundary_temp, length):
    if thermal_conductivity <= 0:
        raise ValueError("Thermal conductivity cannot be negative.")
    elif cross_sectional_area <= 0 or length <= 0:
         raise ValueError("Measurement must be positive.")
    elif left_boundary_temp < -273.15 or right_boundary_temp < -273.15 :
         raise ValueError("Temperature cannot be less than -273.15 degree celcius.")
    
    temp_difference = left_boundary_temp - right_boundary_temp
    heat_transfer_rate_value = (thermal_conductivity*cross_sectional_area*temp_difference)/length
    return heat_transfer_rate_value

def temp_at_position (left_boundary_temp, right_boundary_temp, length, position):
    if length <= 0:
         raise ValueError("Measurement must be positive.")
    elif left_boundary_temp < -273.15 or right_boundary_temp < -273.15 :
         raise ValueError("Temperature cannot be less than -273.15 degree celcius.")
    if position < 0 or position > length:
        raise ValueError("Position error")

    temp_gradient = (right_boundary_temp - left_boundary_temp)/length
    temp_at_position_value = left_boundary_temp + (temp_gradient)*position
    return temp_at_position_value

def temp_distribution (left_boundary_temp, right_boundary_temp, length, number_of_nodes):
    if length <= 0:
         raise ValueError("Measurement must be positive.")
    elif left_boundary_temp < -273.15 or right_boundary_temp < -273.15 :
         raise ValueError("Temperature cannot be less than -273.15 degree celcius.")
    elif isinstance(number_of_nodes, int) == False or number_of_nodes < 2:
        raise ValueError ("Invalid number of nodes")
    spatial_step = length/(number_of_nodes -1)
    position_list = []
    temp_list = []

    for i in range (0, number_of_nodes):
        position_list.append(i * spatial_step)
        temp_list.append(temp_at_position(left_boundary_temp, right_boundary_temp, length, position_list[i]))

    return position_list, temp_list



        





