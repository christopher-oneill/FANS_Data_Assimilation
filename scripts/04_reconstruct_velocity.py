

import numpy as np
import h5py
import sys
import os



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
from FANS_Data_Assimilation.lib.dft import idft
from FANS_Data_Assimilation.lib.file_util import find_highest_numbered_file

# look for the PINN files
# first the mean field
mean_field_name = 'meanField_PINN_S{:d}'.format(supersample_factor)
file_path_mean,file_number_mean = find_highest_numbered_file(data_dir+mean_field_name+'_ep','[0-9]*','_pred.h5')



file_path_list_fourier = []
fourier_index_list = []
for ij in range(6):
    # for the first 6 harmonics, check if there is a output file
    fourier_mode_name = 'fourierMode_PINN_f{:d}_S{:d}'.format(ij,supersample_factor)
    fourier_file_path,fourier_file_number = find_highest_numbered_file(data_dir+fourier_mode_name+'_ep','[0-9]*','_pred.h5')
    if fourier_file_path is not None:
        file_path_list_fourier.append(fourier_file_path)
        fourier_index_list.append(ij)



# get the constants for all the modes
class UserScalingParameters(object):
    pass
ScalingParameters = UserScalingParameters()
ScalingParameters.mean = UserScalingParameters()
ScalingParameters.f =[]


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
ux = np.array(meanVelocityFile['ux_bar'])
uy = np.array(meanVelocityFile['uy_bar'])

ScalingParameters.mean.fs = 10.0
ScalingParameters.mean.MAX_x = 10.0
ScalingParameters.mean.MAX_y = 10.0
ScalingParameters.mean.MAX_ux_bar = np.max(ux.flatten())
ScalingParameters.mean.MAX_uy_bar = np.max(uy.flatten())
ScalingParameters.mean.MAX_p_bar = 1.0
ScalingParameters.mean.nx = ux.shape[0]

for mode_number in range(6):
    ScalingParameters.f.append(UserScalingParameters())
    fourierModeFile = h5py.File(data_dir+'fourierModes.h5','r')
    ux_hat_r = np.array(np.real(fourierModeFile['ux_hat'][:,mode_number,]))
    ux_hat_i = np.array(np.imag(fourierModeFile['ux_hat'][:,mode_number]))
    uy_hat_r = np.array(np.real(fourierModeFile['uy_hat'][:,mode_number]))
    uy_hat_i = np.array(np.imag(fourierModeFile['uy_hat'][:,mode_number]))

    
    omega_0 = np.array(fourierModeFile['frequencies'][0])*2*np.pi
    omega = np.array(fourierModeFile['frequencies'][mode_number])*2*np.pi

    ScalingParameters.f[mode_number].MAX_x = 10.0
    ScalingParameters.f[mode_number].MAX_y = 10.0 
    ScalingParameters.f[mode_number].MAX_ux_hat_r = np.max(ux_hat_r.flatten())
    ScalingParameters.f[mode_number].MAX_ux_hat_i = np.max(ux_hat_i.flatten())
    ScalingParameters.f[mode_number].MAX_uy_hat_r = np.max(uy_hat_r.flatten())
    ScalingParameters.f[mode_number].MAX_uy_hat_i = np.max(uy_hat_i.flatten())
    ScalingParameters.f[mode_number].MAX_p_hat= 0.2*np.power((omega_0/omega),2.0) # since this decays with frequency, we multiply by the inverse to prevent a scaling issue
    ScalingParameters.f[mode_number].omega = omega
    ScalingParameters.f[mode_number].f = np.array(fourierModeFile['frequencies'][mode_number])




L_dft=4082
t = np.reshape(np.linspace(0,(L_dft-1)/fs,L_dft),[L_dft])
cylinder_mask = (np.power(np.power(X_grid,2)+np.power(Y_grid,2),0.5)<(0.5*d))

# load the assimilated mean field
pred_mean_file = h5py.File(file_path_mean,'r')   
ux_bar_pred = np.array(pred_mean_file['pred'][:,0])*ScalingParameters.mean.MAX_ux_bar
uy_bar_pred = np.array(pred_mean_file['pred'][:,1])*ScalingParameters.mean.MAX_uy_bar
p_bar_pred = np.array(pred_mean_file['pred'][:,5])*ScalingParameters.mean.MAX_p_bar

# now load the assmilated modes
ux_hat_pred_list = []
uy_hat_pred_list = []
p_hat_pred_list = []
for s in range(len(file_path_list_fourier)):
    pred_f_file = h5py.File(file_path_list_fourier[s],'r')
    ux_hat_pred_list.append(np.array(pred_f_file['pred'][:,0],dtype=np.complex128)*ScalingParameters.f[fourier_index_list[s]].MAX_ux_hat_r+np.array(pred_f_file['pred'][:,1],dtype=np.complex128)*ScalingParameters.f[fourier_index_list[s]].MAX_ux_hat_i*1j)
    uy_hat_pred_list.append(np.array(pred_f_file['pred'][:,2],dtype=np.complex128)*ScalingParameters.f[fourier_index_list[s]].MAX_uy_hat_r+np.array(pred_f_file['pred'][:,3],dtype=np.complex128)*ScalingParameters.f[fourier_index_list[s]].MAX_uy_hat_i*1j)
    p_hat_pred_list.append(np.array(pred_f_file['pred'][:,10],dtype=np.complex128)*ScalingParameters.f[fourier_index_list[s]].MAX_p_hat+np.array(pred_f_file['pred'][:,11],dtype=np.complex128)*ScalingParameters.f[fourier_index_list[s]].MAX_p_hat*1j)


# allocate the memory for the reconstructed quantities
ux_rec = np.zeros([ScalingParameters.mean.nx,L_dft])
uy_rec = np.zeros([ScalingParameters.mean.nx,L_dft])
p_rec = np.zeros([ScalingParameters.mean.nx,L_dft])

# add the mean field
ux_rec = ux_rec + np.reshape(ux_bar_pred,[ScalingParameters.mean.nx,1])
uy_rec = uy_rec + np.reshape(uy_bar_pred,[ScalingParameters.mean.nx,1])
p_rec = p_rec + np.reshape(p_bar_pred,[ScalingParameters.mean.nx,1])


# perform the reconstruction
for s in range(len(file_path_list_fourier)):
    # we reconstruct using 2x the fourier mode because we use positive frequencies only, and the original data was purely real (the negative frequences are the conjugate)    
    ux_i,t_i = idft(np.reshape(ux_hat_pred_list[s],[ScalingParameters.mean.nx,1]),f=ScalingParameters.f[fourier_index_list[s]].f,t=np.reshape(t,[1,t.size]),fs=ScalingParameters.mean.fs)
    ux_rec = ux_rec+2.0*ux_i

    uy_i,t_i = idft(np.reshape(uy_hat_pred_list[s],[ScalingParameters.mean.nx,1]),f=ScalingParameters.f[fourier_index_list[s]].f,t=np.reshape(t,[1,t.size]),fs=ScalingParameters.mean.fs)
    uy_rec = uy_rec+2.0*uy_i

    p_i,t_i = idft(np.reshape(p_hat_pred_list[s],[ScalingParameters.mean.nx,1]),f=ScalingParameters.f[fourier_index_list[s]].f,t=np.reshape(t,[1,t.size]),fs=ScalingParameters.mean.fs)
    p_rec = p_rec+2.0*p_i

# save the reconstructed field
h5f = h5py.File(savedir+'reconstructedFields.h5','w')
h5f.create_dataset('ux_rec',data=ux_rec)
h5f.create_dataset('uy_rec',data=uy_rec)
h5f.create_dataset('p_rec',data=p_rec)
h5f.close()

