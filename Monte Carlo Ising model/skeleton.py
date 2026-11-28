"""
Functionality of the monte carlo method for the ising model
Implementations are provided for the metropolis and the Swendsen-Wang algorithm

Made by Kate McDonnell, Tijm Nagtegaal and Huib Baetsen
May 2024
"""

## Import libraries
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import scipy.optimize as scp

# General comments
# =============================================================================
# h is in terms of k_B
# T is in terms of k_B
# H & E are in terms of k_B
# =============================================================================


def metropolis(spin_grid,                
             beta,
             j_coupling, 
             h_field = 0,
             number_MCS = int(1e4),
             plot_bool = False
             ):
    """
    Metropolis Monte-Carlo simulation of the Ising model, improved with random number generation
    in initialisation and energy/exponent dictionaries.

    Parameters
    ----------
    spin_grid : nd.array
        Initial grid of spins.
    beta : float
        Corrected temperature [-]
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    number_MCS : int
        Amount of Monte Carlo Steps to take (1 step is grid_size x grid_size trials)
    plot_bool : bool
        Boolean to determine whether to plot or not

    Returns
    -------
    spin_grid : nd.array
        final state of the spin grid
    energies : nd.array
        Array of the energies for each iteration
    magnetisations : nd.array
        Array of the energies for each iteration
    
    """
    grid_size = spin_grid.shape[0]
    MCS = grid_size**2
    energy = energy_calc(spin_grid, j_coupling, h_field)
    all_energies = [energy]    
    all_magnetisations = [np.sum(spin_grid) / MCS]

    # Construct dictionaries for energies and exponents
    dE_dict, exp_dict = construct_dicts(j_coupling, h_field, beta)

    number_trials = int(MCS * number_MCS)

    # pre-allocate all random numbers for efficiency
    i_flip_array    = np.random.randint(0,grid_size, size = number_trials)
    j_flip_array    = np.random.randint(0,grid_size, size = number_trials)
    flip_criteria   = np.random.rand(number_trials)


    # Loop to perform the metropolis algorithm
    for i in range(number_trials):
        flipped = False

        i_flip = i_flip_array[i]
        j_flip = j_flip_array[i]

        # Calculate new grid energy
        spin_old = spin_grid[i_flip, j_flip]
        nbh_sum = neighbour_sum(spin_grid, i_flip, j_flip, grid_size)
        energy_change = dE_dict[(nbh_sum, spin_old)]
        
        # Flip spin if dictated by Metropolis algorithm
        if energy_change < 0:
            flipped = True
            
        else:

            # If energy is not reduced, flip with prescribed chance
            prob_flip = exp_dict[(nbh_sum, spin_old)]

            if prob_flip > flip_criteria[i]:
                flipped = True

        # Perform flip and calculate observables
        if flipped:
            energy += energy_change
            all_magnetisations += [all_magnetisations[i] - 2*spin_grid[i_flip,j_flip]/MCS]
            spin_grid[i_flip,j_flip] *= -1

        else:
            all_magnetisations += [all_magnetisations[i]]

        all_energies += [energy]

        # Plotting code
        if plot_bool and i % (MCS*1000) == 0:
            plt.figure()
            plt.imshow(spin_grid, cmap='binary',vmin=-1,vmax=1, interpolation='nearest')
            plt.title(f'Spin Grid (Iteration {i}) for tau is {1/(beta*j_coupling)}')
            plt.show(block=False)

    return spin_grid, all_energies, all_magnetisations


def initialize(grid_size, hot_initialize):
    """
    Initialzie a grid of NxN random spins

    Parameterss
    ----------
    grid_size : int
        Size of the grid in 1D
    hot_initialize: bool
        If set to true, random initialisation is chosen, if False uniform initialisation is applied.
    
    Returns
    -------
    spin_grid: nd.array
        NxN array of spins (-1 or 1)
    """
    if hot_initialize:
        spin_grid = (np.random.randint(0, 2, (grid_size, grid_size) ) - 0.5) * 2
    
    else:
        spin_grid = np.ones((grid_size,grid_size))
    
    return spin_grid


def energy_calc(spin_grid, j_coupling, h_field):
    """
    Calculates the total energy of the system for the Hamiltonian of the system.

    Parameters
    ----------
    spin_grid: nd.array
        NxN array of random spins (-1 or 1)
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    
    Returns
    -------
    tot_energy: nd.array
        Total energy of the system

    """
    # Calculate the external magnetic field part of Hamiltonian 
    ext_energy = -h_field*np.sum(spin_grid)

    # Calculate the internal magnetic field part of Hamiltonian
    left_shift = np.roll(spin_grid, 1, axis=1)
    down_shift = np.roll(spin_grid, 1, axis=0)
    multiplied_left = np.multiply(spin_grid, left_shift)
    multiplied_down = np.multiply(spin_grid, down_shift)

    # Sum for internal energy factor
    int_energy = -j_coupling*np.sum((multiplied_down + multiplied_left))

    tot_energy = ext_energy + int_energy

    return tot_energy


def neighbour_sum(spin_grid, i_flip, j_flip, grid_size):
    """
    Calculates the sum of the four neighbouring spins,
    taking into account the periodic boundary condition

    Parameters
    ----------
    spin_grid : nd.array
        NxN array of random spins (-1 or 1)
    i_flip, j_flip : int
        Spin indices
    grid_size : int
        1D size of the grid
    
    Returns
    -------
    nbh_sum: int
        Sum of the neighbouring spins

    """
    nbh_sum = spin_grid[i_flip, (j_flip+1) % grid_size] + spin_grid[i_flip, (j_flip-1) % grid_size] + \
        spin_grid[(i_flip+1) % grid_size, j_flip] + spin_grid[(i_flip-1) % grid_size, j_flip]
    
    return nbh_sum


def energy_change_calc_nbhs(nbh_sum, old_spin, j_coupling, h_field):
    """
    Calculates the change in energy for the sum of neighbours and the old center spin

    Parameters
    ----------
    nbh_sum : int
        Sum of the neighbouring spins
    old_spin : int
        Spin value before flipping
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    
    Returns
    -------
    energy_change : float
        change in energy due to spin flipping

    """
    energy_change = (old_spin * nbh_sum * 2) * j_coupling + 2 * h_field * old_spin

    return energy_change


def construct_dicts(j_coupling, h_field, beta):
    """
    Construct dictionaries of tuples relating all possible combinations of spins
    to energy changes and probabilities (exponentials)

    Parameters
    ----------
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    h_field : float
        external magnetic field
    beta : float
        Corrected temperature [-]
   
    Returns
    -------
    dE_dict : dict
        Dictionary that maps sum of neighbouring spins and center spin to energy change
    exp_dict : dict
        Dictionary that maps sum of neighbouring spins and center spin to probability of flipping

    """
    # Possible sums of neighbouring spins
    options_nbhs = np.array([4,2,0,-2,-4])
    options_self = np.array([1,-1])
    dE_dict = dict()
    exp_dict = dict()

    for nbh_sum in options_nbhs:
        for old_spin in options_self:
            dE = energy_change_calc_nbhs(nbh_sum,old_spin,j_coupling,h_field)
            dE_dict[(nbh_sum, old_spin)] = dE
            exp_dict[(nbh_sum, old_spin)] = np.exp(-dE*beta)

    return dE_dict, exp_dict


def swendsen_wang(spin_grid, beta, j_coupling, h_field, num_MCS = int(1e4), plot_cluster=False):

    grid_size = spin_grid.shape[0]
    energy = energy_calc(spin_grid, j_coupling, h_field)
    all_energies = [energy]
    magnetisations = [magnetisation(spin_grid, grid_size)[0]]

    # Spin coordinates
    spin_xs = np.arange(grid_size)
    spin_ys = np.arange(grid_size)

    # Calculate flip probability
    prob_flip = np.exp(-2*beta*j_coupling)

    for ti in range(num_MCS):
        visited = np.zeros((grid_size,grid_size))
        clusters = []
        hfrozen, vfrozen = construct_links(spin_grid, prob_flip)

        for xi in spin_xs:
            for yi in spin_ys:
                cluster = []
                flip_bool = int(np.random.rand() < 0.5)
                backtrack(spin_grid, xi,yi,visited,cluster,hfrozen,vfrozen,grid_size,flip_bool)

                if cluster:
                    clusters.append(cluster)

        # Update energy
        energy = energy_calc(spin_grid, j_coupling, h_field)
        all_energies.append(energy)
        magnetisations.append(magnetisation(spin_grid,grid_size)[0])

        if plot_cluster:
            if ti % 1000 == 0:
                plot_clusters(clusters, spin_grid, grid_size)
                

    return spin_grid, np.array(all_energies), np.array(magnetisations)


def construct_links(spin_grid, prob_flip):
    
    grid_size = len(spin_grid)
    
    hlinks = np.zeros((grid_size,grid_size), dtype = float)
    vlinks = np.zeros((grid_size,grid_size), dtype = float)

    hshift = np.roll(spin_grid, -1, axis=0)
    vshift = np.roll(spin_grid, -1, axis=1)

    # Adding the shifted to the original gives 0 where the spins are opposite
    hbonds = np.abs(hshift + spin_grid)
    vbonds = np.abs(vshift + spin_grid)

    # Find nonzero bonds, setting to 1 means infinite, zero means frozen
    xhor, yhor = np.nonzero(hbonds)
    xver, yver = np.nonzero(vbonds)

    for ind, val in enumerate(xhor):
        if prob_flip > np.random.rand():
            hlinks[val, yhor[ind]] = 0
        else:
            hlinks[val, yhor[ind]] = 1

    for ind, val in enumerate(xver):
        if prob_flip > np.random.rand():
            vlinks[val, yver[ind]] = 0
        else:
            vlinks[val, yver[ind]] = 1

    return hlinks,vlinks


def backtrack(spin_grid, x,y, visited, cluster, hfrozen, vfrozen, grid_size, spinflip):
    if not visited[x,y]:
        visited[x,y] = 1
        cluster.append([x,y])

        # Flip cluster if needed
        if spinflip:
            spin_grid[x,y] *= -1

        # Go over the frozen bonds
        if hfrozen[x,y]:
            xnew = (x+1) % grid_size
            backtrack(spin_grid, xnew, y, visited, cluster, hfrozen, vfrozen, grid_size,spinflip)

        if hfrozen[(x-1)%grid_size,y]:
            xnew = (x-1) % grid_size
            backtrack(spin_grid, xnew, y, visited, cluster, hfrozen, vfrozen, grid_size,spinflip)

        if vfrozen[x,y]:
            ynew = (y+1) % grid_size
            backtrack(spin_grid, x, ynew, visited, cluster, hfrozen, vfrozen, grid_size,spinflip)

        if vfrozen[x,(y-1)%grid_size]:
            ynew = (y-1) % grid_size
            backtrack(spin_grid,x, ynew, visited, cluster, hfrozen, vfrozen, grid_size,spinflip)


def plot_clusters(clusters, spin_grid, grid_size):
    grd = np.zeros((grid_size,grid_size))  
    num_clusters = len(clusters) 

    if num_clusters > 20:
        print(f"Python colormap only supports 20 colors. This plot contains {num_clusters} clusters, hence some might not be visible.")
    i = 1

    for index, cluster in enumerate(clusters):
        for pt in cluster:
            grd[pt[0],pt[1]] = i
        i += 1

    plt.figure(figsize=(12,8))
    plt.subplot(1,2,1)
    plt.title('Spins')
    plt.imshow(spin_grid, cmap='binary')
    plt.subplot(1,2,2)
    plt.title('Clusters')
    plt.imshow(grd, cmap='tab20')
    plt.show() 
    return


def magnetisation(spin_grid, grid_size):
    """
    Calculate magnetisation

    Parameters
    ----------
    spin_grid : nd.array
        NxN array of random spins (-1 or 1)
    grid_size : int
        1D size of the grid
    
    Returns
    -------
    mag : float
        magnetisation of the grid
    mag_avg : float
        Average magnetisation

    """
    mag = np.abs(np.sum(spin_grid)) / (grid_size*grid_size)
    mag_avg = np.average(mag)

    return mag, mag_avg


def specific_heat(all_energies, beta, grid_size, j_coupling):
    """
    Calculate specific heat

    Parameters
    ----------
    all_energies : nd.array
        array of energies
    beta : float
        Corrected temperature [-]
    grid_size : int
        1D size of the grid
    j_coupling : float
        coupling factor J, determing whether ferromagnetism or antiferromagnetism is favoured
    
    Returns
    -------
    c : float
        specific heat of the grid

    """
    c = beta**2/grid_size**2 * (np.average(np.square(all_energies)) - np.square(np.average(all_energies)))*np.abs(j_coupling)
    return c


def susceptibility(mag, beta, grid_size):
    """
    Calculate susceptibility

    Parameters
    ----------
    mag : float
        magnetisation of the grid
    beta : float
        Corrected temperature [-]
    grid_size : int
        1D size of the grid
    
    Returns
    -------
    chi : float
        susceptibility of the grid

    """
    chi = beta * grid_size**2 * np.var(mag)
    return chi