import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import torch
from tqdm import tqdm
import math



def little_LETLM(current_subset, past_subset):
    etlm = current_subset @ past_subset.T@(torch.inverse(past_subset@ past_subset.T))
    return etlm


    


        
def put_in_place(x_i, N, x_tilde, grid_index, stencil_members):
    # print(len(stencil_members))
    # print(x_i.shape)
    num_elements = len(stencil_members[0]) + len(stencil_members[1])
    for i in range(num_elements):
        # print(i)

        # Have to add an if block
        if grid_index < N:
            stencil = stencil_members[0]
            local = grid_index + stencil[i]
            x_tilde[grid_index, local%N] = x_i[0,i]
        else:
            stencil = stencil_members[1]
            local = grid_index + stencil[i] + N
            x_tilde[grid_index, local%N] = x_i[0,i]
    return x_tilde


def stencil_selector(grid_index, Ensemble, N, ensemble_size,stencil_members):

    i = grid_index
    # print(i)
    # print(stencil_members)
    num_elements = len(stencil_members[0]) + len(stencil_members[1])

    subset = torch.zeros(num_elements, ensemble_size)
    # print(subset.shape)
    for ii in range(len(stencil_members)):
        if grid_index < N:
            stencil = stencil_members[0]
            j = grid_index + stencil[ii]
            # print(j)
            subset[(ii%N),:] = Ensemble[(j%N),:]
        else:
            stencil = stencil_members[1]
            j = grid_index + stencil[ii] + N
            # print(j)
            subset[(ii%(2*N)),:] = Ensemble[(j%(2*N)),:]
        

    return subset



def LETLM_generator(Xi, X, stencil_members_large, model_parameters, ensemble_size):
    current_members = stencil_members_large[0]
    past_members = stencil_members_large[1]


    (N, dx, dt, alpha, beta) = model_parameters 
    M_tilde = torch.zeros(2*N,2*N)
    current_members = stencil_members_large[0]
    past_members = stencil_members_large[1]
    for grid_index in range(2*N):
        print('grid_index:', grid_index)

        X_i = stencil_selector(grid_index, X, N, ensemble_size,past_members)
        Xi_i = stencil_selector(grid_index, Xi, N, ensemble_size,current_members)
        # print(Xi_i.shape)
        # print('hello')

        m_i = little_LETLM(Xi_i, X_i)
        # print(sum(abs(Xi_i - m_i @ X_i)))
        M_tilde = put_in_place(m_i, N, M_tilde, grid_index, past_members)
        

    
    return  M_tilde
