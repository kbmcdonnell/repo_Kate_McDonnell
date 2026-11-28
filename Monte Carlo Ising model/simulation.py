"""
Functions used to simulate and process results obtained using the monte carlo method for the ising model
Implementations are provided for the metropolis and the Swendsen-Wang algorithm

Made by Kate McDonnell, Tijm Nagtegaal and Huib Baetsen
May 2024
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import scipy.optimize as scp
from skeleton import *

# General comments
# =============================================================================
# h is in terms of k_B
# T is in terms of k_B
# H & E are in terms of k_B
# =============================================================================

def calc_observables_data(data,
             n_eq_MCS,
             calc_spec_heat = True, 
             calc_mag = True, 
             calc_suscep = True, 
             calc_E = True,
             algorithm = 'metropolis'
             ):
    """
    Calculate observables and errors from datafile

    Parameters
    ----------
    data : dict
        Data dictionary
    n_eq_MCS : int
        Number of MCS from the end of a simulation to take into account when calculating errors.
    calc_spec_heat, calc_mag, calc_suscep, plot_bool : bool
        Whether to compute observables

    Returns
    -------
    [multiple values] : nd.array(s)
        Observable values
    [multiple Errors] : float(s)
        Observable errors
    
    """
    j_coupling, h_field, grid_size, tau, energies, magnetisations = data.values()
    tau = np.array(tau)
    tau_steps = len(tau)
    beta = 1/(tau*abs(j_coupling))

    # Preallocate observables
    spec_heat = np.zeros(tau_steps)
    magnet    = np.zeros(tau_steps)
    suscep    = np.zeros(tau_steps)
    E         = np.zeros(tau_steps)
    
    # Only keep datapoints in equilibrium
    if algorithm == 'SW':
        n_eq_datapoints = int(n_eq_MCS)
        sample_rate = 10
    else:
        n_eq_datapoints = int(n_eq_MCS*grid_size**2)
        sample_rate = 1000

    energies = energies[:,-n_eq_datapoints:]
    magnetisations = magnetisations[:,-n_eq_datapoints:]

    for i in range(len(tau)):
        if calc_spec_heat: 
            spec_heat[i] = specific_heat(energies[i,:], beta[i], grid_size, j_coupling)

        if calc_mag:
            magnet[i] = np.abs(np.average(magnetisations[i,:]))

        if calc_E:
            E[i] = np.average(energies[i,:])
        
        if calc_suscep:
            suscep[i] = susceptibility(magnetisations[i,:], beta[i], grid_size)
    
    error_m  = np.zeros(tau_steps)
    error_m2 = np.zeros(tau_steps)
    error_E  = np.zeros(tau_steps)
    error_E2 = np.zeros(tau_steps)

    for i in range(len(tau)):
        error_m[i]  = Error_calc_chi(magnetisations[i,:], sample_rate)
        error_m2[i] = Error_calc_chi(np.square(magnetisations[i,:]), sample_rate)
        error_E[i]  = Error_calc_chi(energies[i,:], sample_rate )
        error_E2[i] = Error_calc_chi(np.square(energies[i,:]), sample_rate )
    
    # Compute other errors from error propagation
    error_suscep    = beta*(error_m*2*magnet + error_m2)*grid_size**2
    error_spec_heat = beta**2/grid_size**2*(error_E*2*np.abs(E) + error_E2)

    return tau, beta, spec_heat, magnet, suscep, energies, magnetisations, error_suscep, error_spec_heat, error_m


def calc_observables(grid_size,
             tau,
             j_coupling, 
             h_field,
             n_eq_MCS,
             hot_initialize = False, 
             calc_spec_heat = True, 
             calc_mag = True, 
             calc_suscep = True, 
             calc_E = True,
             number_MCS = int(1e4),
             plot_bool = False):

    """
    Simulate the Ising model using the metropolis algorithm for a range of temperatures
    and calculate observables

    Parameters
    ----------
    grid_size : int
        Size of the grid in 1D
    tau : nd.array
        array of non-dimensionalised temperatures
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    n_eq_MCS : int
        Number of MCS from the end of a simulation to take into account when calculating errors.
    hot_initialize: bool
        If set to true, random initialisation is chosen, if False uniform initialisation is applied.
    calc_spec_heat, calc_mag, calc_suscep, plot_bool : bool
        Whether to compute observables
    number_MCS : int
        Amount of Monte Carlo Steps to take (1 step is grid_size x grid_size trials)
    plot_bool : bool
        Boolean to determine whether to plot or not

    Returns
    -------
    [multiple values] : nd.array(s)
        Observable values
    [multiple Errors] : float(s)
        Observable errors
    
    """

    tau, energies, magnetisations = simulate(grid_size, tau, j_coupling, h_field, hot_initialize, number_MCS, plot_bool)

    tau_steps = len(tau)
    beta = 1/(tau*np.abs(j_coupling))
    
    # Preallocate arrays for measurements
    spec_heat   = np.zeros(tau_steps)
    magnet      = np.zeros(tau_steps)
    suscep      = np.zeros(tau_steps)
    E           = np.zeros(tau_steps)

    # Only keep datapoints in equilibrium
    n_eq_datapoints = int(n_eq_MCS*grid_size**2)
    energies = energies[:,-n_eq_datapoints:]
    magnetisations = magnetisations[:,-n_eq_datapoints:]

    
    for i in range(len(tau)):
        if calc_spec_heat: 
            spec_heat[i] = specific_heat(energies[i,:], beta[i], grid_size, j_coupling)

        if calc_mag:
            magnet[i] = np.abs(np.average(magnetisations[i,:]))

        if calc_E:
            E[i] = np.average(energies[i,:])
        
        if calc_suscep:
            suscep[i] = susceptibility(magnetisations[i,:], beta[i], grid_size)

    error_m  = np.zeros(tau_steps)
    error_m2 = np.zeros(tau_steps)
    error_E  = np.zeros(tau_steps)
    error_E2 = np.zeros(tau_steps)

    for i in range(len(tau)):
        error_m[i]  = Error_calc_chi(magnetisations[i,:], 1000)
        error_m2[i] = Error_calc_chi(magnetisations[i,:]**2, 1000)
        error_E[i]  = Error_calc_chi(energies[i,:], 1000 )
        error_E2[i] = Error_calc_chi(energies[i,:]**2, 1000 )
    
    # Compute other errors from error propagation    
    error_suscep = beta*(error_m*2*np.abs(magnet) + error_m2)*grid_size**2
    error_spec_heat = (beta**2)/(grid_size**2)*(error_E*2*np.abs(E) + error_E2)

    return tau, beta, spec_heat, magnet, suscep, energies, magnetisations, error_suscep, error_spec_heat, error_m


def simulate(grid_size, 
             tau, 
             j_coupling, 
             h_field = 0,
             hot_initialize = False,
             number_MCS = int(1e3),
             plot_bool = False,
             algorithm = 'metropolis'
             ):
    """
    Simulate the Ising model using the metropolis algorithm for a range of temperatures

    Parameters
    ----------
    grid_size : int
        Size of the grid in 1D
    tau : nd.array
        array of non-dimensionalised temperatures
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    hot_initialize: bool
        If set to true, random initialisation is chosen, if False uniform initialisation is applied.
    number_MCS : int
        Amount of Monte Carlo Steps to take (1 step is grid_size x grid_size trials)
    plot_bool : bool
        Boolean to determine whether to plot or not
    algorithm : string
        Switch between metropolis and Swendsen-Wang

    Returns
    -------
    tau : nd.array
        non-dimensional temperatures
    energies : nd.array
        Array of the energies for each tau and each iteration
    magnetisations : nd.array
        Array of the energies for each tau and each iteration
    
    """

    assert algorithm in ['metropolis', 'SW'], "Non-valid algorithm provided, please choose between metropolis and SW (swendsen-wang)"

    number_iterations = number_MCS * grid_size * grid_size
    tau = np.array(tau)
    tau_steps = len(tau)

    if algorithm == 'metropolis':
        energies = np.zeros([tau_steps, number_iterations + 1])
        magnetisations = np.zeros([tau_steps, number_iterations + 1])
    
    elif algorithm == 'SW':
        energies = np.zeros([tau_steps, number_MCS + 1])
        magnetisations = np.zeros([tau_steps, number_MCS + 1])

    if hot_initialize:
        tau = tau[::-1]
        initial_spin_grid = initialize(grid_size, hot_initialize = True)

    else: 
        initial_spin_grid = initialize(grid_size, hot_initialize = False)

    for i in range(tau_steps):
        beta = 1/(tau[i]*np.abs(j_coupling))
        
        if algorithm == 'metropolis':
            initial_spin_grid, energies[i,:], magnetisations[i,:] = metropolis(initial_spin_grid, 
                                                                               beta, 
                                                                               j_coupling, 
                                                                               h_field, 
                                                                               number_MCS, 
                                                                               plot_bool)

        elif algorithm == 'SW':
            initial_spin_grid, energies[i,:], magnetisations[i,:] = swendsen_wang(initial_spin_grid, 
                                                                                  beta, 
                                                                                  j_coupling, 
                                                                                  h_field, 
                                                                                  number_MCS, 
                                                                                  plot_bool)
        
        # Time tracking
        print(f"Finished tau {i+1} / {tau_steps}")

    return tau, energies, magnetisations


def save_data(filename, j_coupling, h_field, grid_size, tau, energies, magnetisations):
    """ 
    Save dataset to a file
        
    Parameters 
    ----------
    filename : string
        desired filename
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    grid_size : int
        Size of the grid in 1D
    tau : nd.array
        non-dimensional temperatures
    energies : nd.array
        Array of the energies for each tau and each iteration
    magnetisations : nd.array
        Array of the energies for each tau and each iteration

    """
    data = {
        'j_coupling'    : j_coupling,
        'h_field'       : h_field,
        'grid_size'     : grid_size,
        'tau'           : tau,
        'energies'      : energies,
        'magnetisations': magnetisations
    }
    
    # Predefined data folder
    folder = "./Data_files"
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    filepath = os.path.join(folder, filename)

    with open(filepath, 'wb') as file:
        pickle.dump(data, file)
    
    return


def save_observables(filename, j_coupling, h_field, grid_size, tau, spec_heat, magnet, suscep, error_suscep, error_spec_heat, error_m):
    """ 
    Save onbservables to a file
        
    Parameters 
    ----------
    filename : string
        desired filename
    [multiple] data/observales :
        data to be saved
        
    """
    data = {
        'j_coupling'        : j_coupling,
        'h_field'           : h_field,
        'grid_size'         : grid_size,
        'tau'               : tau,
        'spec_heat'         : spec_heat,
        'magnet'            : magnet, 
        'suscep'            : suscep, 
        'error_suscep'      : error_suscep, 
        'error_spec_heat'   : error_spec_heat,
        'error_m'           : error_m
    }

    # Predefined data folder    
    folder = "./Data_files"
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    filepath = os.path.join(folder, filename)

    with open(filepath, 'wb') as file:
        # Pickle the dictionary and save it to the file
        pickle.dump(data, file)
    
    return 


def load_data(filename):
    """ 
    load data from a file
        
    Parameters 
    ----------
    filename : string
        data filename
        
    """
    filepath = os.path.join("./Data_files", filename)

    with open(filepath, 'rb') as file:
        data = pickle.load(file)
    
    return data


def Error_calc_chi(observable_full, sample_rate, plot_bool = False):
    """ 
    Calculate the error using a curve fit of the chi function
        
    Parameters 
    ----------
    observable_full : nd.array
        observable for which the error should be calculated
    sample_rate : int
        sampling rate for the data
    plot_bool : bool
        boolean to indicate if plotting is desired
        
    Returns
    ----------
    sigma : float
        Error of the observable

    """
    observable = observable_full[::sample_rate]

    # Apply rescaling and calculate chi function
    mean = np.mean(observable)
    centered_observable = observable - mean
    n = len(centered_observable)
    autocovariance = np.correlate(centered_observable, centered_observable, mode='full') / n
    autocovariance = autocovariance[n-1:]

    chi = autocovariance / autocovariance[0]

    def f(x, tau):
        return np.exp(-x/tau)

    # Fit the exponential decay function to the autocorrelation function
    x_full = np.arange(len(chi))
    x = np.arange(int(len(chi)/4))
    tau, pcov = scp.curve_fit(f, x, chi[:int(len(chi)/4)], p0=1)
  
    N = len(observable)
    sigma = np.sqrt(2 * tau / N * np.var(observable))

    # Make a plot if desired
    if plot_bool:
        plt.plot(x,chi[:len(x)])
    
    return sigma