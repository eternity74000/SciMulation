import math

def steady_state_solver (left_boundary_temp, right_boundary_temp, length, number_of_nodes, tolerance, maximum_iterations):
    if length <= 0:
         raise ValueError("Measurement must be positive.")
    elif left_boundary_temp < -273.15 or right_boundary_temp < -273.15 :
         raise ValueError("Temperature cannot be less than -273.15 degree celcius.")
    elif isinstance(number_of_nodes, int) == False or number_of_nodes < 2:
        raise ValueError ("Invalid number of nodes")
    elif isinstance(maximum_iterations, int) == False or maximum_iterations < 1:
        raise ValueError ("Invalid number of maximum iteration")
    elif tolerance <= 0 or  not math.isfinite(tolerance):
        raise ValueError ("Invalid tolerance value.")
    spatial_step_numerical = length/(number_of_nodes -1)
    position_list_numerical = []
    temp_list_old = []
    
    for i in range(number_of_nodes):
        position_list_numerical.append(spatial_step_numerical*i)
        if i ==0:
            temp_list_old.append(left_boundary_temp)
        else:
            temp_list_old.append(right_boundary_temp)
    
    temp_list_new = temp_list_old.copy()
    converge = False
    completed_iterations = 0 

    for itr in range(maximum_iterations):
        max_difference = 0
        for i in range(1, number_of_nodes-1):
            temp_list_new[i] = (temp_list_old[i-1] + temp_list_old[i+1])/2
            if max_difference < abs(temp_list_new[i] - temp_list_old[i]):
                max_difference = abs(temp_list_new[i] - temp_list_old[i])
        completed_iterations += 1
        temp_list_old = temp_list_new.copy()
        print (temp_list_old)
        print (f"Maximum difference is {max_difference}")
        if max_difference < tolerance:
            converge = True
            break
    return (position_list_numerical, temp_list_new, completed_iterations,
       converge, max_difference)


