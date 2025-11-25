

# compute the mean and fourier modes to produce the training data for the data assimilation
import os
import h5py
import sys
import numpy as np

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

from FANS_Data_Assimilation.lib.dft import dft

# load the file
unsteadyFile = h5py.File(data_dir+'unsteadyFields.h5','r')

ux = np.array(unsteadyFile['ux'])
uy = np.array(unsteadyFile['uy'])
p = np.array(unsteadyFile['p']) # note that we load the pressure and compute the quantities but it's not used for assimilation, only to calculate the errors

# put into vector from grid
ux = np.reshape(ux,[ux.shape[0]*ux.shape[1],ux.shape[2]])
uy = np.reshape(uy,[uy.shape[0]*uy.shape[1],uy.shape[2]])
p = np.reshape(p,[p.shape[0]*p.shape[1],p.shape[2]])

# truncate to the first 4082 snapshots to reduce spectral leakage
L_dft = 4082

ux = ux[:,0:L_dft]
uy = uy[:,0:L_dft]
p = p[:,0:L_dft]

# compute time average 
ux_bar = np.mean(ux,axis=1)
uy_bar = np.mean(uy,axis=1)
p_bar = np.mean(p,axis=1)

# compute fluctuating part
ux = ux - np.reshape(ux_bar,[ux_bar.shape[0],1])
uy = uy - np.reshape(uy_bar,[uy_bar.shape[0],1])
p = p - np.reshape(p_bar,[p_bar.shape[0],1])

# compute reynolds stresses
rxx = np.multiply(ux,ux)
rxy = np.multiply(ux,uy)
ryy = np.multiply(uy,uy)
rxx_bar = np.mean(rxx,axis=1)
rxy_bar = np.mean(rxy,axis=1)
ryy_bar = np.mean(ryy,axis=1)

# save the mean field for the mean field PINN training
h5f = h5py.File(savedir+"meanFields.h5",'w')
h5f.create_dataset('ux_bar',data=ux_bar)
h5f.create_dataset('uy_bar',data=uy_bar)
h5f.create_dataset('p_bar',data=p_bar)
h5f.create_dataset('rxx',data=rxx_bar)
h5f.create_dataset('rxy',data=rxy_bar)
h5f.create_dataset('ryy',data=ryy_bar)
h5f.close()

# compute the fourier modes
ux_hat,f = dft(ux)
uy_hat = dft(uy)[0]
rxx_hat = dft(rxx)[0]
rxy_hat = dft(rxy)[0]
ryy_hat = dft(ryy)[0]
p_hat = dft(p)[0] # not used for assimilation, just computing errors

# note because the input data is real valued we can discard the negative freqeuencies
f = f[0:ux.shape[1]//2]
ux_hat = ux_hat[:,0:ux.shape[1]//2]/L_dft
uy_hat = uy_hat[:,0:ux.shape[1]//2]/L_dft
rxx_hat = rxx_hat[:,0:ux.shape[1]//2]/L_dft
rxy_hat = rxy_hat[:,0:ux.shape[1]//2]/L_dft
ryy_hat = ryy_hat[:,0:ux.shape[1]//2]/L_dft
p_hat = p_hat[:,0:ux.shape[1]//2]/L_dft

# figure out which modes contain high energy and take the first six
ux_hat_temp = np.mean(np.abs(ux_hat),axis=0)
inds_sort = np.argsort(ux_hat_temp)[::-1]
inds_trunc = inds_sort[0:6]

ux_hat = ux_hat[:,inds_trunc]
uy_hat = uy_hat[:,inds_trunc]
rxx_hat = rxx_hat[:,inds_trunc]
rxy_hat = rxy_hat[:,inds_trunc]
ryy_hat = ryy_hat[:,inds_trunc]
p_hat = p_hat[:,inds_trunc]

frequencies = 10.0*f[inds_trunc] # multiply by the sampling rate to go from normalized to actual frequencies

# save the fourier modes for the PINN training
h5f = h5py.File(savedir+"fourierModes.h5",'w')
h5f.create_dataset('frequencies',data=frequencies)
h5f.create_dataset('ux_hat',data=ux_hat)
h5f.create_dataset('uy_hat',data=uy_hat)
h5f.create_dataset('p_hat',data=p_hat)
h5f.create_dataset('rxx_hat',data=rxx_hat)
h5f.create_dataset('rxy_hat',data=rxy_hat)
h5f.create_dataset('ryy_hat',data=ryy_hat)
h5f.close()

