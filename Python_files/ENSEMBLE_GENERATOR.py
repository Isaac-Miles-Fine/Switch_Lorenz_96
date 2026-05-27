
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch
from tqdm import tqdm
import math
from Python_files import base_functions as BF
# This works for a single time step
# We are going to start by defining a function that will generate ensembles for the GETLM 
def GETLM_ensemble_generator_SS(x_current, F_in, switch_values, ensemble_size, standard_deviation,model_parameters):
    (N, dx, dt, alpha, beta)  = model_parameters

    # The first step is to perturb the inputed run
    # We start by making 'ensemble size' copies of the input vector
    x_current_matrix = x_current.repeat(1, ensemble_size)

    # print(x_current_matrix.shape)



    X = torch.randn_like(x_current_matrix) * standard_deviation
    
    # We are now going to add random normal noise to this matrix to give us our original function 
    Xg = x_current_matrix + X
    # print('hello')
    # print(X.shape)

    Xi = torch.zeros(N, ensemble_size)
    # We now iterate though each of the ensemble members to run the model
    for member in range(ensemble_size):
        # print('member:', member)
        state_pert = Xg[:,member]
        state_pert = state_pert.reshape(N,1)
        # print(state_pert.shape)

        F_in_pert = F_in
        state = x_current_matrix[:,member]
        F_in_unpert = F_in
        # print(state)
        # print(state[0])

        state_pert = Xg[:, member:member+1]
        state = x_current_matrix[:, member:member+1]

        state_pert, F_in_pert, switch_used = BF.L96_switch(state_pert, F_in_pert, model_parameters, switch_values)

        
        state, F_in_unpert, switch_used = BF.L96_switch(state, F_in_unpert, model_parameters, switch_values)
        # print(state_pert[0].shape) 
        # print(state[0].shape)
        # print(state_pert[0].shape)
        
        # print(state_pert[0].shape)

        # print(state[0].shape)
        # print(Xi[:, member].shape)

        Xi[:, member] = (state_pert - state).squeeze()

    return Xi, X




        

