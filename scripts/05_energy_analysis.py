

import numpy as np
import h5py
import sys
import os
import warnings

def compute_Eij(FourierModes,i,j):
    # Delta E_ij  = int_Omega (u*_i dot (u_{i-j} dot nabla) u_j )
    # compute the gradient of mode j
    d_ux_j_x = np.gradient(FourierModes[j].ux,X_grid[:,0],axis=0)
    d_ux_j_y = np.gradient(FourierModes[j].ux,Y_grid[0,:],axis=1)
    d_uy_j_x = np.gradient(FourierModes[j].uy,X_grid[:,0],axis=0)
    d_uy_j_y = np.gradient(FourierModes[j].uy,Y_grid[0,:],axis=1)

    # where we have mode i, we use -i to get the conjugate
    e_ij_1 = (FourierModes[-i].ux)*(FourierModes[i-j].ux)*d_ux_j_x 
    e_ij_2 = (FourierModes[-i].ux)*(FourierModes[i-j].uy)*d_ux_j_y 
    e_ij_3 = (FourierModes[-i].uy)*(FourierModes[i-j].ux)*d_uy_j_x 
    e_ij_4 = (FourierModes[-i].uy)*(FourierModes[i-j].uy)*d_uy_j_y 

    e_ij = e_ij_1 + e_ij_2 + e_ij_3 + e_ij_4

    e_ij[cylinder_mask] = 0+0j

    t1r = np.trapz(np.real(e_ij),X_grid[:,0],axis=0)
    t1i = np.trapz(np.imag(e_ij),X_grid[:,0],axis=0)
    t2r = np.trapz(t1r,Y_grid[0,:],axis=0)
    t2i = np.trapz(t1i,Y_grid[0,:],axis=0)
    return t2r+t2i*1j, e_ij


def compute_EnergyExchanges(FourierModes):
    nM = (len(FourierModes)-1)//2
    # compute the valid energy exchanges
    mode_i = np.arange(-nM,nM+1)
    mode_j = np.arange(-nM,nM+1)
    
    delta_Eij = np.zeros([mode_i.shape[0],mode_j.shape[0]],np.complex128)
    for mi in mode_i:
        for mj in mode_j:
            # determine if the mode is out of range
            if ((mi-mj)>nM) or ((mi-mj)<-nM):
                delta_Eij[mi+nM,mj+nM]=np.NaN+1j*np.NaN
            else:
                # if not, compute it:
                delta_Eij[mi+nM,mj+nM] = compute_Eij(FourierModes,mi,mj)[0]

    return delta_Eij




# get the sparsity factor from the commandline argument
assert len(sys.argv)==2
supersample_factor = int(sys.argv[1])


# set the paths
base_dir = os.getcwd()+r"/"
data_dir = base_dir+r"Dataset/"
code_dir  = base_dir+r"FANS_Data_Assimilation/"
global savedir
savedir = data_dir # can adjust if you prefer to save elsewhere
# add the code to the path so it is findable
if os.path.exists(code_dir):
    # note that we have to add the directory above the code to the path for the module to be imported
    sys.path.append(base_dir)
else:
    raise ImportError("The FANS_Data_Assimilation library code is not in the specified top folder (by default the working directory), please adjust the path or change directory")

# import functions
from FANS_Data_Assimilation.lib.file_util import find_highest_numbered_file

# look for the PINN files
# first the mean field
mean_field_name = 'meanField_PINN_S{:d}'.format(supersample_factor)
file_path_mean,file_number_mean = find_highest_numbered_file(data_dir+mean_field_name+'_ep','[0-9]*','_pred.h5')

file_path_list_fourier = []
for ij in range(6):
    # for the first 6 harmonics, check if there is a output file
    fourier_mode_name = 'fourierMode_PINN_f{:d}_S{:d}'.format(ij,supersample_factor)
    fourier_file_path,fourier_file_number = find_highest_numbered_file(data_dir+fourier_mode_name+'_ep','[0-9]*','_pred.h5')
    if fourier_file_path is None:
        warnings.warn("Mode "+str(ij+1)+" not found. Modes not assimilated will be shown as NaN")    
    file_path_list_fourier.append(fourier_file_path)



# get the constants for all the modes
class UserFourierModes(object):
    pass

# load the reference data
meanVelocityFile = h5py.File(data_dir+'meanFields.h5','r')
configFile = h5py.File(data_dir+'configuration.h5','r')

x = np.array(configFile['X_vec'][0,:])
X_grid = np.array(configFile['X_grid'])
y = np.array(configFile['X_vec'][1,:])
Y_grid = np.array(configFile['Y_grid'])
d = np.array(configFile['cylinderDiameter'])
fs = 10.0 

X_grid_plot = X_grid
Y_grid_plot = Y_grid
X_plot = np.stack((X_grid_plot.flatten(),Y_grid_plot.flatten()),axis=1)

# we need to get the max values of these arrays to reconstruct the data
ux_bar = np.reshape(np.array(meanVelocityFile['ux_bar']),[X_grid.shape[0],X_grid.shape[1]])
uy_bar = np.reshape(np.array(meanVelocityFile['uy_bar']),[X_grid.shape[0],X_grid.shape[1]])
ux_bar = np.complex128(ux_bar)
uy_bar = np.complex128(uy_bar)

FourierModes = []
FourierModes.append(UserFourierModes())

FourierModes[0].mn = 0
FourierModes[0].fs = 10.0
FourierModes[0].MAX_x = 10.0
FourierModes[0].MAX_y = 10.0
FourierModes[0].MAX_ux_bar = np.max(ux_bar.flatten())
FourierModes[0].MAX_uy_bar = np.max(uy_bar.flatten())
FourierModes[0].MAX_p_bar = 1.0
FourierModes[0].nx = ux_bar.shape[0]
FourierModes[0].ux = ux_bar
FourierModes[0].uy = uy_bar


for mn in np.arange(12):
    # add the objects to the list so we can populate both + and - frequencies in one pass
    FourierModes.append(UserFourierModes())

mode_numbers = np.arange(6)
for mn in mode_numbers:    
    fourierModeFile = h5py.File(data_dir+'fourierModes.h5','r')
    ux_hat = np.reshape(np.array(fourierModeFile['ux_hat'][:,mn]),[X_grid.shape[0],X_grid.shape[1]])
    uy_hat = np.reshape(np.array(fourierModeFile['uy_hat'][:,mn]),[X_grid.shape[0],X_grid.shape[1]])
    ux_hat_conj = np.conj(ux_hat)
    uy_hat_conj = np.conj(uy_hat)

    omega_0 = np.array(fourierModeFile['frequencies'][0])*2*np.pi
    omega = np.array(fourierModeFile['frequencies'][mn])*2*np.pi

    for sgn in [1,-1]:
        tmp_mn = sgn*(mn+1)
        FourierModes[tmp_mn].mn = tmp_mn
        FourierModes[tmp_mn].MAX_x = 10.0
        FourierModes[tmp_mn].MAX_y = 10.0 
        FourierModes[tmp_mn].MAX_ux_hat_r = np.max(np.real(ux_hat.flatten()))
        FourierModes[tmp_mn].MAX_ux_hat_i = np.max(np.imag(ux_hat.flatten()))
        FourierModes[tmp_mn].MAX_uy_hat_r = np.max(np.real(uy_hat.flatten()))
        FourierModes[tmp_mn].MAX_uy_hat_i = np.max(np.imag(uy_hat.flatten()))
        FourierModes[tmp_mn].omega = omega
        FourierModes[tmp_mn].f = np.array(fourierModeFile['frequencies'][mn])
        FourierModes[tmp_mn].ux = (sgn==1)*ux_hat+(sgn==-1)*ux_hat_conj
        FourierModes[tmp_mn].uy = (sgn==1)*uy_hat+(sgn==-1)*uy_hat_conj

cylinder_mask = (np.power(np.power(X_grid,2)+np.power(Y_grid,2),0.5)<(0.5*d))

# load the assimilated mean field
pred_mean_file = h5py.File(file_path_mean,'r')   
ux_bar_pred = np.reshape(np.array(pred_mean_file['pred'][:,0])*FourierModes[0].MAX_ux_bar,[X_grid.shape[0],X_grid.shape[1]])
uy_bar_pred = np.reshape(np.array(pred_mean_file['pred'][:,1])*FourierModes[0].MAX_uy_bar,[X_grid.shape[0],X_grid.shape[1]])

# now load the assmilated modes

AssimilatedFourierModes = []
for mn in np.arange(13):
    # add the objects to the list so we can populate both + and - frequencies in one pass
    AssimilatedFourierModes.append(UserFourierModes())

AssimilatedFourierModes[0].ux = ux_bar_pred
AssimilatedFourierModes[0].uy = uy_bar_pred

mode_numbers = np.arange(6)
for mn in mode_numbers:
    if file_path_list_fourier[mn] is None:
        # if it is none, we append a NaN array so we can calculate, even though there is no data
        ux_hat_pred = np.zeros(FourierModes[0].ux.shape,np.complex128)*np.NaN
        uy_hat_pred = np.zeros(FourierModes[0].ux.shape,np.complex128)*np.NaN

    else:
        pred_f_file = h5py.File(file_path_list_fourier[mn],'r')
        ux_hat_pred = np.reshape(np.array(pred_f_file['pred'][:,0],dtype=np.complex128)*FourierModes[mn+1].MAX_ux_hat_r+1j*np.array(pred_f_file['pred'][:,1],dtype=np.complex128)*FourierModes[mn+1].MAX_ux_hat_i,[X_grid.shape[0],X_grid.shape[1]])
        uy_hat_pred = np.reshape(np.array(pred_f_file['pred'][:,2],dtype=np.complex128)*FourierModes[mn+1].MAX_uy_hat_r+1j*np.array(pred_f_file['pred'][:,3],dtype=np.complex128)*FourierModes[mn+1].MAX_uy_hat_i,[X_grid.shape[0],X_grid.shape[1]])
        ux_hat_pred_conj = np.conj(ux_hat_pred)
        uy_hat_pred_conj = np.conj(uy_hat_pred)

    for sgn in [1,-1]:
        tmp_mn = sgn*(mn+1)
        AssimilatedFourierModes[tmp_mn].ux = (sgn==1)*ux_hat_pred+(sgn==-1)*ux_hat_pred_conj
        AssimilatedFourierModes[tmp_mn].uy = (sgn==1)*uy_hat_pred+(sgn==-1)*uy_hat_pred_conj




reference_delta_Eij = compute_EnergyExchanges(FourierModes)
pinn_delta_Eij = compute_EnergyExchanges(AssimilatedFourierModes)


import matplotlib
import matplotlib.pyplot as plot

MAX_E_ij = np.nanmax(np.abs(reference_delta_Eij))



plot.figure(1)


temp_E_ij_real_pos = np.real(np.copy(reference_delta_Eij))
temp_E_ij_real_pos[temp_E_ij_real_pos<0]=np.NaN

temp_E_ij_real_neg = -1*np.real(np.copy(reference_delta_Eij))
temp_E_ij_real_neg[temp_E_ij_real_neg<0]=np.NaN


freq_indices = np.arange(-6,6+1)
freq_mesh_i,freq_mesh_j = np.meshgrid(freq_indices,freq_indices)

cmap1 = matplotlib.colormaps['Reds']
cmap1.set_bad('white',alpha=0.0)
cmap2 = matplotlib.colormaps['Blues']
cmap2.set_bad('white',alpha=0.0)

cbar_ticks = [1E-4,1E-3,1E-2,1E-1,1]
xy_ticks = [-6,-4,-2,0,2,4,6]
xy_minor_ticks = [-5,-3,-1,1,3,5]


p_plot = plot.pcolor(freq_mesh_i,freq_mesh_j,temp_E_ij_real_pos,cmap=cmap1,norm=matplotlib.colors.LogNorm(vmin=1E-6,vmax=1))
n_plot = plot.pcolor(freq_mesh_i,freq_mesh_j,temp_E_ij_real_neg,cmap=cmap2,norm=matplotlib.colors.LogNorm(vmin=1E-6,vmax=1))


plot.figure(2)

temp_E_ij_real_pos = np.real(np.copy(pinn_delta_Eij))
temp_E_ij_real_pos[temp_E_ij_real_pos<0]=np.NaN

temp_E_ij_real_neg = -1*np.real(np.copy(pinn_delta_Eij))
temp_E_ij_real_neg[temp_E_ij_real_neg<0]=np.NaN


freq_indices = np.arange(-6,6+1)
freq_mesh_i,freq_mesh_j = np.meshgrid(freq_indices,freq_indices)

cmap1 = matplotlib.colormaps['Reds']
cmap1.set_bad('white',alpha=0.0)
cmap2 = matplotlib.colormaps['Blues']
cmap2.set_bad('white',alpha=0.0)

cbar_ticks = [1E-4,1E-3,1E-2,1E-1,1]
xy_ticks = [-6,-4,-2,0,2,4,6]
xy_minor_ticks = [-5,-3,-1,1,3,5]


p_plot = plot.pcolor(freq_mesh_i,freq_mesh_j,temp_E_ij_real_pos,cmap=cmap1,norm=matplotlib.colors.LogNorm(vmin=1E-6,vmax=1))
n_plot = plot.pcolor(freq_mesh_i,freq_mesh_j,temp_E_ij_real_neg,cmap=cmap2,norm=matplotlib.colors.LogNorm(vmin=1E-6,vmax=1))


plot.show()