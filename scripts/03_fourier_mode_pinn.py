#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import scipy.io
from scipy import interpolate
from scipy.interpolate import griddata
import tensorflow as tf
import tensorflow.keras as keras
import h5py
import os
import glob
import re
import smt
import h5py
from smt.sampling_methods import LHS
from pyDOE import lhs
from datetime import datetime
from datetime import timedelta
import platform
import sys

import tensorflow_probability as tfp

# saving loading functions


def load_custom():
    # get the model from the model file
    model_file,model_training_steps = find_highest_numbered_file(data_dir+'/fourierMode_PINN_f'+str(mode_number)+'_S'+str(supersample_factor)+'_ep','[0-9]*','_model.h5')
    model_FANS = keras.models.load_model(model_file,custom_objects={'FourierEmbeddingLayer':FourierEmbeddingLayer,})
    
    # get the most recent set of weights
    
    checkpoint_filename,weights_training_steps = find_highest_numbered_file(data_dir+'/fourierMode_PINN_f'+str(mode_number)+'_S'+str(supersample_factor)+'_ep','[0-9]*','.weights.h5')

    if model_training_steps>=weights_training_steps:
        # just set the training steps
        training_steps = model_training_steps
    else:
        training_steps = weights_training_steps
        # load the weights
        model_FANS.load_weights(checkpoint_filename)
        # save the model because we didnt have a .model
        model_FANS.save(savedir+job_name+'_ep'+str(np.uint(training_steps))+'_model.h5')

                
    model_FANS.summary()
    print('Model Loaded. Epoch',str(training_steps))
    return model_FANS, training_steps

def save_pred():
    pred = model_FANS.predict(X_plot/ScalingParameters.MAX_x,batch_size=1024)
    h5f = h5py.File(savedir+job_name+'_ep'+str(np.uint(training_steps))+'_pred.h5','w')
    h5f.create_dataset('pred',data=pred)
    h5f.close()
    
    t_mxr,t_mxi,t_myr,t_myi,t_massr,t_massi = FANS_cartesian(model_FANS,X_plot/ScalingParameters.MAX_x,mean_grads_pred,ScalingParameters) # model_FANS,colloc_tensor, mean_grads,ScalingParameters
    h5f = h5py.File(savedir+job_name+'_ep'+str(np.uint(training_steps))+'_error.h5','w')
    h5f.create_dataset('mxr',data=t_mxr)
    h5f.create_dataset('mxi',data=t_mxi)
    h5f.create_dataset('myr',data=t_myr)
    h5f.create_dataset('myi',data=t_myi)
    h5f.create_dataset('massr',data=t_massr)
    h5f.create_dataset('massi',data=t_massi)
    h5f.close()


####### physics functions
# mean model functions
@tf.function
def RANS_cartesian(colloc_tensor):
    # dummy function to provide to the mean model
    return 0.0, 0.0, 0.0

# function wrapper, combine data and physics loss
def RANS_loss_wrapper(colloc_tensor_f,BC_ns,BC_p): # def custom_loss_wrapper(colloc_tensor_f,BCs,BCs_p,BCs_t):
    
    def mean_loss(y_true, y_pred):
        # we just need a dummy function here so that we can compile the original mean model                      
        return 0

    return mean_loss

@tf.function
def RANS_gradients(model_RANS,ScalingParameters,colloc_tensor):
    # the colloc tensor should be in FANS model scaling, so convert to 
    colloc_tensor =  colloc_tensor*(ScalingParameters.MAX_x/ScalingParameters.mean_MAX_x)
    # evaluate model and gradients:
    up = model_RANS(colloc_tensor)
    # knowns
    ux_bar= up[:,0]*ScalingParameters.MAX_ux_bar
    uy_bar = up[:,1]*ScalingParameters.MAX_uy_bar
    rxx = up[:,2]*ScalingParameters.MAX_rxx
    rxy = up[:,3]*ScalingParameters.MAX_rxy
    ryy = up[:,4]*ScalingParameters.MAX_ryy
    # unknowns
    p_bar = up[:,5]*ScalingParameters.MAX_p
    
    # compute the gradients of the quantities
    
    # first gradients
    dux_bar= tf.gradients((ux_bar,), (colloc_tensor))[0]
    duy_bar = tf.gradients((uy_bar,), (colloc_tensor))[0]
    drxx = tf.gradients((rxx,), (colloc_tensor))[0]
    drxy = tf.gradients((rxy,), (colloc_tensor))[0]
    dryy = tf.gradients((ryy,), (colloc_tensor))[0]
    dp_bar = tf.gradients((p_bar,), (colloc_tensor))[0]
    # ux grads

    ux_bar_x = dux_bar[:,0]/ScalingParameters.mean_MAX_x
    ux_bar_y = dux_bar[:,1]/ScalingParameters.mean_MAX_y
    
    # uy gradient
    uy_bar_x = duy_bar[:,0]/ScalingParameters.mean_MAX_x
    uy_bar_y = duy_bar[:,1]/ScalingParameters.mean_MAX_y


    # gradient unmodeled reynolds stresses
    rxx_x = drxx[:,0]/ScalingParameters.mean_MAX_x
    rxy_x = drxy[:,0]/ScalingParameters.mean_MAX_x
    rxy_y = drxy[:,1]/ScalingParameters.mean_MAX_y
    ryy_y = dryy[:,1]/ScalingParameters.mean_MAX_y

    # pressure gradients
    p_bar_x = dp_bar[:,0]/ScalingParameters.mean_MAX_x
    p_bar_y = dp_bar[:,1]/ScalingParameters.mean_MAX_y

    # second gradients
    (dux_bar_x) = tf.gradients((ux_bar_x,),(colloc_tensor,))[0]
    (dux_bar_y) = tf.gradients((ux_bar_y,),(colloc_tensor,))[0]
    (duy_bar_x) = tf.gradients((uy_bar_x,),(colloc_tensor,))[0]
    (duy_bar_y) = tf.gradients((uy_bar_y,),(colloc_tensor,))[0]
    # and second derivative
    ux_bar_xx = dux_bar_x[:,0]/ScalingParameters.mean_MAX_x
    ux_bar_yy = dux_bar_y[:,1]/ScalingParameters.mean_MAX_y
    uy_bar_xx = duy_bar_x[:,0]/ScalingParameters.mean_MAX_x
    uy_bar_yy = duy_bar_y[:,1]/ScalingParameters.mean_MAX_y

    # governing equations
    return tf.stack((ux_bar_x, ux_bar_y, uy_bar_x, uy_bar_y, rxx_x, rxy_x, rxy_y, ryy_y, p_bar_x, p_bar_y, ux_bar_xx, ux_bar_yy, uy_bar_xx, uy_bar_yy),axis=1)

@tf.function
def mean_grads_cartesian(model_mean,colloc_tensor,ScalingParameters):
    # here we actually calculate the velocity and gradients we need for the FANS equation from the mean model
    # the colloc tensor should be normalized by the FANS equation scale, so we convert to mean model scaling:
    colloc_tensor = colloc_tensor*(ScalingParameters.MAX_x/ScalingParameters.mean_MAX_x)
    # now predict and compute derivatives:
    u_mean = model_mean(colloc_tensor)
    ux = u_mean[:,0]*ScalingParameters.MAX_ux_bar
    uy = u_mean[:,1]*ScalingParameters.MAX_uy_bar

    dux = tf.gradients(ux, colloc_tensor)[0]
    ux_x = dux[:,0]/ScalingParameters.mean_MAX_x
    ux_y = dux[:,1]/ScalingParameters.mean_MAX_x

    duy = tf.gradients(uy, colloc_tensor)[0]
    uy_x = duy[:,0]/ScalingParameters.mean_MAX_x
    uy_y = duy[:,1]/ScalingParameters.mean_MAX_x

    return tf.stack([ux,uy,ux_x,ux_y,uy_x,uy_y],axis=1)

@tf.function
def FANS_BC_pressure(model_FANS,BC_points):
    up = model_FANS(BC_points)
    # unknowns, pressure fourier modes
    p_hat_r = up[:,10]#*ScalingParameters.MAX_p_hat
    p_hat_i = up[:,11]#*ScalingParameters.MAX_p_hat
    # the first two points must add to zero (domain outlet), the third point must be exactly zero (cylinder center)
    return tf.reduce_mean(tf.square(p_hat_r[0]+p_hat_r[1])+tf.square(p_hat_r[2]))+tf.reduce_mean(tf.square(p_hat_i[0]+p_hat_i[1])+tf.square(p_hat_i[2]))
    #return tf.reduce_mean(tf.square(p_hat_r[2]))+tf.reduce_mean(tf.square(p_hat_i[2]))

@tf.function
def FANS_BC_no_slip(model_FANS,BC_points):
    up = model_FANS(BC_points)
    # velocity fourier coefficients
    ux_hat_r = up[:,0]
    ux_hat_i = up[:,1]
    uy_hat_r = up[:,2]
    uy_hat_i = up[:,3]

    # fourier coefficients of the fluctuating field
    rxx_hat_r = up[:,4]
    rxx_hat_i = up[:,5]
    rxy_hat_r = up[:,6]
    rxy_hat_i = up[:,7]
    ryy_hat_r = up[:,8]
    ryy_hat_i = up[:,9]
    return tf.reduce_mean(tf.square(ux_hat_r))+tf.reduce_mean(tf.square(ux_hat_i))+tf.reduce_mean(tf.square(uy_hat_r))+tf.reduce_mean(tf.square(uy_hat_i))+tf.reduce_mean(tf.square(rxx_hat_r))+tf.reduce_mean(tf.square(rxx_hat_i))+tf.reduce_mean(tf.square(rxy_hat_r))+tf.reduce_mean(tf.square(rxy_hat_i))+tf.reduce_mean(tf.square(ryy_hat_r))+tf.reduce_mean(tf.square(ryy_hat_i))

@tf.function
def FANS_boundary_loss(model_FANS,boundary_tuple,ScalingParameters):
    pts_no_slip, pts_pressure = boundary_tuple
    loss_no_slip = FANS_BC_no_slip(model_FANS,pts_no_slip) # no no-slip, seems to increase pressure error
    loss_pressure = FANS_BC_pressure(model_FANS,pts_pressure)
    return loss_no_slip + loss_pressure

# fourier NN functions
@tf.function
def FANS_gradients(model_FANS,colloc_tensor,ScalingParameters):  
    up = model_FANS(colloc_tensor)
    # velocity fourier coefficients
    ux_hat_r = up[:,0]*ScalingParameters.MAX_ux_bar_hat_r
    ux_hat_i = up[:,1]*ScalingParameters.MAX_ux_bar_hat_i
    uy_hat_r = up[:,2]*ScalingParameters.MAX_uy_bar_hat_r
    uy_hat_i = up[:,3]*ScalingParameters.MAX_uy_bar_hat_i

    # fourier coefficients of the fluctuating field
    rxx_hat_r = up[:,4]*ScalingParameters.MAX_rxx_hat_r
    rxx_hat_i = up[:,5]*ScalingParameters.MAX_rxx_hat_i
    rxy_hat_r = up[:,6]*ScalingParameters.MAX_rxy_hat_r
    rxy_hat_i = up[:,7]*ScalingParameters.MAX_rxy_hat_i
    ryy_hat_r = up[:,8]*ScalingParameters.MAX_ryy_hat_r
    ryy_hat_i = up[:,9]*ScalingParameters.MAX_ryy_hat_i
    # unknowns, pressure fourier modes
    p_hat_r = up[:,10]*ScalingParameters.MAX_p_hat
    p_hat_i = up[:,11]*ScalingParameters.MAX_p_hat
       
    # ux_hat_r gradient
    dux_hat_r = tf.gradients(ux_hat_r, colloc_tensor)[0]
    ux_hat_r_x = dux_hat_r[:,0]/ScalingParameters.MAX_x
    ux_hat_r_y = dux_hat_r[:,1]/ScalingParameters.MAX_y
    # and second derivative
    ux_hat_r_xx = tf.gradients(ux_hat_r_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    ux_hat_r_yy = tf.gradients(ux_hat_r_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # ux_hat_i gradient
    dux_hat_i = tf.gradients(ux_hat_i, colloc_tensor)[0]
    ux_hat_i_x = dux_hat_i[:,0]/ScalingParameters.MAX_x
    ux_hat_i_y = dux_hat_i[:,1]/ScalingParameters.MAX_y
    # and second derivative
    ux_hat_i_xx = tf.gradients(ux_hat_i_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    ux_hat_i_yy = tf.gradients(ux_hat_i_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # uy_hat_r gradient
    duy_hat_r = tf.gradients(uy_hat_r, colloc_tensor)[0]
    uy_hat_r_x = duy_hat_r[:,0]/ScalingParameters.MAX_x
    uy_hat_r_y = duy_hat_r[:,1]/ScalingParameters.MAX_y
    # and second derivative
    uy_hat_r_xx = tf.gradients(uy_hat_r_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    uy_hat_r_yy = tf.gradients(uy_hat_r_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y
    
    # uy_hat_i gradient
    duy_hat_i = tf.gradients(uy_hat_i, colloc_tensor)[0]
    uy_hat_i_x = duy_hat_i[:,0]/ScalingParameters.MAX_x
    uy_hat_i_y = duy_hat_i[:,1]/ScalingParameters.MAX_y
    # and second derivative
    uy_hat_i_xx = tf.gradients(uy_hat_i_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    uy_hat_i_yy = tf.gradients(uy_hat_i_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # gradient reynolds stress fourier component, real
    rxx_hat_r_x = tf.gradients(rxx_hat_r, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    drxy_hat_r = tf.gradients(rxy_hat_r, colloc_tensor)[0]
    rxy_hat_r_x = drxy_hat_r[:,0]/ScalingParameters.MAX_x
    rxy_hat_r_y = drxy_hat_r[:,1]/ScalingParameters.MAX_y
    ryy_hat_r_y = tf.gradients(ryy_hat_r, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y
    # gradient reynolds stress fourier component, complex
    rxx_hat_i_x = tf.gradients(rxx_hat_i, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    drxy_hat_i = tf.gradients(rxy_hat_i, colloc_tensor)[0]
    rxy_hat_i_x = drxy_hat_i[:,0]/ScalingParameters.MAX_x
    rxy_hat_i_y = drxy_hat_i[:,1]/ScalingParameters.MAX_y
    ryy_hat_i_y = tf.gradients(ryy_hat_i, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # pressure gradients
    dp_hat_r = tf.gradients(p_hat_r, colloc_tensor)[0]
    p_hat_r_x = dp_hat_r[:,0]/ScalingParameters.MAX_x
    p_hat_r_y = dp_hat_r[:,1]/ScalingParameters.MAX_y
    dp_hat_i = tf.gradients(p_hat_i, colloc_tensor)[0]
    p_hat_i_x = dp_hat_i[:,0]/ScalingParameters.MAX_x
    p_hat_i_y = dp_hat_i[:,1]/ScalingParameters.MAX_y


    return tf.stack((ux_hat_r,ux_hat_i,uy_hat_r,uy_hat_i,ux_hat_r_x,ux_hat_r_y,ux_hat_i_x,ux_hat_i_y,uy_hat_r_x,uy_hat_r_y,uy_hat_i_x,uy_hat_i_y,rxx_hat_r_x,rxx_hat_i_x,rxy_hat_r_x,rxy_hat_r_y,rxy_hat_i_x,rxy_hat_i_y,ryy_hat_r_y,ryy_hat_i_y,p_hat_r_x,p_hat_r_y,p_hat_i_x,p_hat_i_y,ux_hat_r_xx,ux_hat_r_yy,ux_hat_i_xx,ux_hat_i_yy,uy_hat_r_xx,uy_hat_r_yy,uy_hat_i_xx,uy_hat_i_yy),axis=1)

@tf.function
def FANS_cartesian(model_FANS,colloc_tensor, mean_grads,ScalingParameters):
  
    up = model_FANS(colloc_tensor)
    # velocity fourier coefficients
    ux_hat_r = up[:,0]*ScalingParameters.MAX_ux_bar_hat_r
    ux_hat_i = up[:,1]*ScalingParameters.MAX_ux_bar_hat_i
    uy_hat_r = up[:,2]*ScalingParameters.MAX_uy_bar_hat_r
    uy_hat_i = up[:,3]*ScalingParameters.MAX_uy_bar_hat_i

    # fourier coefficients of the fluctuating field
    rxx_hat_r = up[:,4]*ScalingParameters.MAX_rxx_hat_r
    rxx_hat_i = up[:,5]*ScalingParameters.MAX_rxx_hat_i
    rxy_hat_r = up[:,6]*ScalingParameters.MAX_rxy_hat_r
    rxy_hat_i = up[:,7]*ScalingParameters.MAX_rxy_hat_i
    ryy_hat_r = up[:,8]*ScalingParameters.MAX_ryy_hat_r
    ryy_hat_i = up[:,9]*ScalingParameters.MAX_ryy_hat_i
    # unknowns, pressure fourier modes
    p_hat_r = up[:,10]*ScalingParameters.MAX_p_hat
    p_hat_i = up[:,11]*ScalingParameters.MAX_p_hat
    
    ux_bar = mean_grads[:,0]
    uy_bar = mean_grads[:,1]
    ux_bar_x = mean_grads[:,2]
    ux_bar_y = mean_grads[:,3]
    uy_bar_x = mean_grads[:,4]
    uy_bar_y = mean_grads[:,5]
    # compute the gradients of the quantities
    
    # ux_hat_r gradient
    dux_hat_r = tf.gradients(ux_hat_r, colloc_tensor)[0]
    ux_hat_r_x = dux_hat_r[:,0]/ScalingParameters.MAX_x
    ux_hat_r_y = dux_hat_r[:,1]/ScalingParameters.MAX_y
    # and second derivative
    ux_hat_r_xx = tf.gradients(ux_hat_r_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    ux_hat_r_yy = tf.gradients(ux_hat_r_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # ux_hat_i gradient
    dux_hat_i = tf.gradients(ux_hat_i, colloc_tensor)[0]
    ux_hat_i_x = dux_hat_i[:,0]/ScalingParameters.MAX_x
    ux_hat_i_y = dux_hat_i[:,1]/ScalingParameters.MAX_y
    # and second derivative
    ux_hat_i_xx = tf.gradients(ux_hat_i_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    ux_hat_i_yy = tf.gradients(ux_hat_i_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # uy_hat_r gradient
    duy_hat_r = tf.gradients(uy_hat_r, colloc_tensor)[0]
    uy_hat_r_x = duy_hat_r[:,0]/ScalingParameters.MAX_x
    uy_hat_r_y = duy_hat_r[:,1]/ScalingParameters.MAX_y
    # and second derivative
    uy_hat_r_xx = tf.gradients(uy_hat_r_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    uy_hat_r_yy = tf.gradients(uy_hat_r_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y
    
    # uy_hat_i gradient
    duy_hat_i = tf.gradients(uy_hat_i, colloc_tensor)[0]
    uy_hat_i_x = duy_hat_i[:,0]/ScalingParameters.MAX_x
    uy_hat_i_y = duy_hat_i[:,1]/ScalingParameters.MAX_y
    # and second derivative
    uy_hat_i_xx = tf.gradients(uy_hat_i_x, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    uy_hat_i_yy = tf.gradients(uy_hat_i_y, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # gradient reynolds stress fourier component, real
    rxx_hat_r_x = tf.gradients(rxx_hat_r, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    drxy_hat_r = tf.gradients(rxy_hat_r, colloc_tensor)[0]
    rxy_hat_r_x = drxy_hat_r[:,0]/ScalingParameters.MAX_x
    rxy_hat_r_y = drxy_hat_r[:,1]/ScalingParameters.MAX_y
    ryy_hat_r_y = tf.gradients(ryy_hat_r, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y
    # gradient reynolds stress fourier component, complex
    rxx_hat_i_x = tf.gradients(rxx_hat_i, colloc_tensor)[0][:,0]/ScalingParameters.MAX_x
    drxy_hat_i = tf.gradients(rxy_hat_i, colloc_tensor)[0]
    rxy_hat_i_x = drxy_hat_i[:,0]/ScalingParameters.MAX_x
    rxy_hat_i_y = drxy_hat_i[:,1]/ScalingParameters.MAX_y
    ryy_hat_i_y = tf.gradients(ryy_hat_i, colloc_tensor)[0][:,1]/ScalingParameters.MAX_y

    # pressure gradients
    dp_hat_r = tf.gradients(p_hat_r, colloc_tensor)[0]
    p_hat_r_x = dp_hat_r[:,0]/ScalingParameters.MAX_x
    p_hat_r_y = dp_hat_r[:,1]/ScalingParameters.MAX_y
    dp_hat_i = tf.gradients(p_hat_i, colloc_tensor)[0]
    p_hat_i_x = dp_hat_i[:,0]/ScalingParameters.MAX_x
    p_hat_i_y = dp_hat_i[:,1]/ScalingParameters.MAX_y

    # governing equations
    f_xr = -omega*ux_hat_i+(ux_hat_r*ux_bar_x + uy_hat_r*ux_bar_y+ ux_bar*ux_hat_r_x +uy_bar*ux_hat_r_y ) + (rxx_hat_r_x + rxy_hat_r_y) + p_hat_r_x - (ScalingParameters.nu_mol)*(ux_hat_r_xx+ux_hat_r_yy)  
    f_xi =  omega*ux_hat_r+(ux_hat_i*ux_bar_x + uy_hat_i*ux_bar_y+ ux_bar*ux_hat_i_x +uy_bar*ux_hat_i_y ) + (rxx_hat_i_x + rxy_hat_i_y) + p_hat_i_x - (ScalingParameters.nu_mol)*(ux_hat_i_xx+ux_hat_i_yy)  
    f_yr = -omega*uy_hat_i+(ux_hat_r*uy_bar_x + uy_hat_r*uy_bar_y+ ux_bar*uy_hat_r_x +uy_bar*uy_hat_r_y ) + (rxy_hat_r_x + ryy_hat_r_y) + p_hat_r_y - (ScalingParameters.nu_mol)*(uy_hat_r_xx+uy_hat_r_yy) 
    f_yi =  omega*uy_hat_r+(ux_hat_i*uy_bar_x + uy_hat_i*uy_bar_y+ ux_bar*uy_hat_i_x +uy_bar*uy_hat_i_y ) + (rxy_hat_i_x + ryy_hat_i_y) + p_hat_i_y - (ScalingParameters.nu_mol)*(uy_hat_i_xx+uy_hat_i_yy)  
    f_mr = ux_hat_r_x + uy_hat_r_y
    f_mi = ux_hat_i_x + uy_hat_i_y

    return f_xr, f_xi, f_yr, f_yi, f_mr, f_mi

def batch_FANS_cartesian(model_FANS,colloc_pts,mean_grads,ScalingParameters,batch_size=1000):
    # this version batches the physics computation for plotting
    n_batch = np.int64(np.ceil(colloc_pts.shape[0]/(1.0*batch_size)))
    f_xr_list = []
    f_xi_list = []
    f_yr_list = []
    f_yi_list = []
    f_mr_list = []
    f_mi_list = []
    progbar = keras.utils.Progbar(n_batch)
    for batch in range(0,n_batch):
        progbar.update(batch+1)
        batch_inds = np.arange(batch*batch_size,np.min([(batch+1)*batch_size,colloc_pts.shape[0]]))
        f_xr, f_xi, f_yr, f_yi, f_mr, f_mi = FANS_cartesian(model_FANS,tf.gather(colloc_pts,batch_inds,axis=0),tf.gather(mean_grads,batch_inds,axis=0),ScalingParameters)
        f_xr_list.append(f_xr)
        f_xi_list.append(f_xi)
        f_yr_list.append(f_yr)
        f_yi_list.append(f_yi)
        f_mr_list.append(f_mr)
        f_mi_list.append(f_mi)
    
    # combine the batches together
    f_xr = tf.concat(f_xr_list,axis=0)
    f_xi = tf.concat(f_xi_list,axis=0)
    f_yr = tf.concat(f_yr_list,axis=0)
    f_yi = tf.concat(f_yi_list,axis=0)
    f_mr = tf.concat(f_mr_list,axis=0)
    f_mi = tf.concat(f_mi_list,axis=0)

    return f_xr, f_xi, f_yr, f_yi, f_mr, f_mi

@ tf.function
def FANS_physics_loss(model_FANS,colloc_pts,mean_grads,ScalingParameters):
    f_xr, f_xi, f_yr, f_yi, f_mr, f_mi = FANS_cartesian(model_FANS,colloc_pts,mean_grads,ScalingParameters)
    return tf.reduce_mean(tf.square(f_xr))+tf.reduce_mean(tf.square(f_xi))+tf.reduce_mean(tf.square(f_yr))+tf.reduce_mean(tf.square(f_yi))+tf.reduce_mean(tf.square(f_mr))+tf.reduce_mean(tf.square(f_mi))

# function wrapper, combine data and physics loss
def colloc_points_function(npoints):

    colloc_limits2 = np.array([[-2.0,10.0],[-2.0,2.0]])
    colloc_sample_lhs2 = LHS(xlimits=colloc_limits2)
    colloc_lhs2 = colloc_sample_lhs2(npoints)

    colloc_merged = colloc_lhs2
    # remove points inside the cylinder
    c1_loc = np.array([0,0],dtype=np.float64)
    cylinder_inds = np.less(np.power(np.power(colloc_merged[:,0]-c1_loc[0],2)+np.power(colloc_merged[:,1]-c1_loc[1],2),0.5*d),0.5)
    print(cylinder_inds.shape)
    colloc_merged = np.delete(colloc_merged,np.nonzero(cylinder_inds[0,:]),axis=0)
    

    rand_colloc_train = colloc_merged*np.array([1/ScalingParameters.MAX_x,1/ScalingParameters.MAX_y])

    print('colloc.shape',rand_colloc_train.shape)
    return rand_colloc_train

# boundary condition points
def boundary_points_function(n_cyl):
    theta = np.reshape(np.linspace(0,2*np.pi,n_cyl),[n_cyl,])
    ns_BC_x = 0.5*d*np.cos(theta)/ScalingParameters.MAX_x # we beed to normalize the boundary conditions as well
    ns_BC_y = 0.5*d*np.sin(theta)/ScalingParameters.MAX_y
    ns_BC_vec = np.stack((ns_BC_x.flatten(),ns_BC_y.flatten()),axis=1)
    p_BC_x = np.array([10.0,10.0,0.0])/ScalingParameters.MAX_x
    p_BC_y = np.array([-2.0,2.0,0.0])/ScalingParameters.MAX_y
    p_BC_vec = np.stack((p_BC_x.flatten(),p_BC_y.flatten()),axis=1)
    return (ns_BC_vec,p_BC_vec)

## training functions

@tf.function
def compute_loss(x,y,colloc_x,mean_grads,boundary_tuple,ScalingParameters):
    y_pred = model_FANS(x,training=True)
    data_loss = tf.reduce_sum(tf.reduce_mean(tf.square(y_pred[:,0:(y.shape[1])]-y),axis=0),axis=0) 
    physics_loss = FANS_physics_loss(model_FANS,colloc_x,mean_grads,ScalingParameters) # tf.cast(0.0,tf_dtype) #
    boundary_loss = FANS_boundary_loss(model_FANS,boundary_tuple,ScalingParameters)

    total_loss = ScalingParameters.data_loss_coefficient*data_loss + ScalingParameters.physics_loss_coefficient*physics_loss + ScalingParameters.boundary_loss_coefficient*boundary_loss
    return total_loss, data_loss, physics_loss, boundary_loss

@tf.function
def train_step(x,y,colloc_x,mean_grads,boundary_tuple,ScalingParameters):
    with tf.GradientTape() as tape:
        total_loss ,data_loss, physics_loss, boundary_loss = compute_loss(x,y,colloc_x,mean_grads,boundary_tuple,ScalingParameters)

    grads = tape.gradient(total_loss,model_FANS.trainable_weights)
    optimizer.apply_gradients(zip(grads,model_FANS.trainable_weights))
    return total_loss, data_loss, physics_loss, boundary_loss

def fit_epoch(i_train,f_train,colloc_vector,mean_grads,boundary_tuple,ScalingParameters):
    global training_steps
    batches = np.int64(np.ceil(i_train.shape[0]/(1.0*ScalingParameters.batch_size)))
    # sort colloc_points by error
    #i_sampled,o_sampled = data_sample_by_err(i_train,o_train,i_train.shape[0])
    i_sampled = i_train
    f_sampled = f_train
    colloc_rand_indices = np.random.choice(np.arange(colloc_vector.shape[0]),batches*ScalingParameters.colloc_batch_size)
    colloc_rand = tf.gather(colloc_vector,colloc_rand_indices,axis=0)
    grads_rand = tf.gather(mean_grads,colloc_rand_indices,axis=0)

    (BC_wall_epoch,BC_p_epoch) = boundary_tuple
    BC_wall_rand = tf.gather(BC_wall_epoch,np.random.choice(np.arange(BC_wall_epoch.shape[0]),batches*ScalingParameters.boundary_batch_size),axis=0)
  

    progbar = keras.utils.Progbar(batches)
    loss_vec = np.zeros((batches,),np.float64)
    data_vec = np.zeros((batches,),np.float64)
    physics_vec = np.zeros((batches,),np.float64)
    boundary_vec = np.zeros((batches,),np.float64)

    for batch in range(batches):
        progbar.update(batch+1)
        
        i_batch = i_sampled[(batch*ScalingParameters.batch_size):np.min([(batch+1)*ScalingParameters.batch_size,i_train.shape[0]]),:]
        f_batch = f_sampled[(batch*ScalingParameters.batch_size):np.min([(batch+1)*ScalingParameters.batch_size,f_train.shape[0]]),:]

        colloc_batch = colloc_rand[(batch*ScalingParameters.colloc_batch_size):np.min([(batch+1)*ScalingParameters.colloc_batch_size,colloc_rand.shape[0]]),:]
        grads_batch = grads_rand[(batch*ScalingParameters.colloc_batch_size):np.min([(batch+1)*ScalingParameters.colloc_batch_size,colloc_rand.shape[0]]),:]
        BC_wall_batch = BC_wall_rand[(batch*ScalingParameters.boundary_batch_size):np.min([(batch+1)*ScalingParameters.boundary_batch_size,BC_wall_rand.shape[0]]),:]

        loss_value, data_loss, physics_loss, boundary_loss = train_step(tf.cast(i_batch,tf_dtype),tf.cast(f_batch,tf_dtype),tf.cast(colloc_batch,tf_dtype),tf.cast(grads_batch,tf_dtype),(BC_wall_batch,BC_p_epoch),ScalingParameters) #
        loss_vec[batch] = loss_value.numpy()
        data_vec[batch] = data_loss.numpy()
        physics_vec[batch] = physics_loss.numpy()
        boundary_vec[batch] = boundary_loss.numpy()

    training_steps = training_steps+1
    print('Epoch',str(training_steps),f" Loss: {np.mean(loss_vec):.6e}",f" Data loss: {np.mean(data_vec):.6e}")
    print(f" Physics loss: {np.mean(physics_vec):.6e}",f" Boundary loss: {np.mean(boundary_vec):.6e}",)



def train_LBFGS(model,x,y,colloc_x,mean_grads,boundary_tuple,ScalingParameters):
    """A factory to create a function required by tfp.optimizer.lbfgs_minimize.
    Args:
        model [in]: an instance of `tf.keras.Model` or its subclasses.
        loss [in]: a function with signature loss_value = loss(pred_y, true_y).
        train_x [in]: the input part of training data.
        train_y [in]: the output part of training data.
    Returns:
        A function that has a signature of:
            loss_value, gradients = f(model_parameters).
    """

    # obtain the shapes of all trainable parameters in the model
    shapes = tf.shape_n(model.trainable_variables)
    n_tensors = len(shapes)

    # we'll use tf.dynamic_stitch and tf.dynamic_partition later, so we need to
    # prepare required information first
    count = 0
    idx = [] # stitch indices
    part = [] # partition indices

    for i, shape in enumerate(shapes):
        n = np.product(shape)
        idx.append(tf.reshape(tf.range(count, count+n, dtype=tf.int32), shape))
        part.extend([i]*n)
        count += n

    part = tf.constant(part)

    @tf.function
    def assign_new_model_parameters(params_1d):
        """A function updating the model's parameters with a 1D tf.Tensor.
        Args:
            params_1d [in]: a 1D tf.Tensor representing the model's trainable parameters.
        """

        params = tf.dynamic_partition(params_1d, part, n_tensors)
        for i, (shape, param) in enumerate(zip(shapes, params)):
            model.trainable_variables[i].assign(tf.reshape(param, shape))

    # now create a function that will be returned by this factory
    @tf.function
    def f(params_1d):
        """A function that can be used by tfp.optimizer.lbfgs_minimize.
        This function is created by function_factory.
        Args:
           params_1d [in]: a 1D tf.Tensor.
        Returns:
            A scalar loss and the gradients w.r.t. the `params_1d`.
        """

        # use GradientTape so that we can calculate the gradient of loss w.r.t. parameters
        with tf.GradientTape() as tape:
            # update the parameters in the model
            assign_new_model_parameters(params_1d)
            # calculate the loss
            loss_value = compute_loss(x,y,colloc_x,mean_grads,boundary_tuple,ScalingParameters)[0]

        # calculate gradients and convert to 1D tf.Tensor
        grads = tape.gradient(loss_value, model.trainable_variables)
        grads = tf.dynamic_stitch(idx, grads)

        # print out iteration & loss
        f.iter.assign_add(1)
        tf.print("Iter:", f.iter, "loss:", loss_value,"time ",tf.timestamp()-f.last_time,'s')
        f.last_time.assign(tf.timestamp())

        # store loss value so we can retrieve later
        tf.py_function(f.history.append, inp=[loss_value], Tout=[])

        return loss_value, grads

    # store these information as members so we can use them outside the scope
    f.iter = tf.Variable(0)
    f.idx = idx
    f.part = part
    f.shapes = shapes
    f.last_time = tf.Variable(tf.timestamp())
    f.assign_new_model_parameters = assign_new_model_parameters
    f.history = []

    return f



# begin main script
if __name__=="__main__":
    keras.backend.set_floatx('float64')
    tf_dtype = tf.float64

    assert len(sys.argv)==3
    global mode_number
    global supersample_factor
    mode_number = int(sys.argv[1]) # the fourier mode index, from 0 to 5
    supersample_factor = int(sys.argv[2])

    job_name = 'fourierMode_PINN_f{:d}_S{:d}'.format(mode_number,supersample_factor)

    # set job length
    start_time = datetime.now()
    start_timestamp = datetime.strftime(start_time,'%Y%m%d%H%M%S')
    job_duration = timedelta(hours=24,minutes=0)
    end_time = start_time+job_duration  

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

    # import utility functions
    from FANS_Data_Assimilation.lib.downsample import compute_downsample_inds_center
    from FANS_Data_Assimilation.lib.file_util import find_highest_numbered_file

    # set if GPU is used or not: default not
    use_GPU = False
    if use_GPU:
        tf_device_string ='/GPU:0'
    else:
        tf_device_string = '/CPU:0'

    #load the data
    meanFieldFile = h5py.File(data_dir+'meanFields.h5','r')
    fourierModeFile = h5py.File(data_dir+'fourierModes.h5','r')
    configFile = h5py.File(data_dir+'configuration.h5','r')

    x = np.array(configFile['X_vec'][0,:])
    X_grid = np.array(configFile['X_grid'])
    y = np.array(configFile['X_vec'][1,:])
    Y_grid = np.array(configFile['Y_grid'])
    global d
    d = np.array(configFile['cylinderDiameter'])
    X = np.stack((x,y),axis=1)

    ux_bar = np.array(meanFieldFile['ux_bar'])
    uy_bar = np.array(meanFieldFile['uy_bar'])
    rxx = np.array(meanFieldFile['rxx'])
    rxy = np.array(meanFieldFile['rxy'])
    ryy = np.array(meanFieldFile['ryy'])

    ux_hat_r = np.array(np.real(fourierModeFile['ux_hat'][:,mode_number]))
    ux_hat_i = np.array(np.imag(fourierModeFile['ux_hat'][:,mode_number]))
    uy_hat_r = np.array(np.real(fourierModeFile['uy_hat'][:,mode_number]))
    uy_hat_i = np.array(np.imag(fourierModeFile['uy_hat'][:,mode_number]))

    rxx_hat_r = np.array(np.real(fourierModeFile['rxx_hat'][:,mode_number]))
    rxx_hat_i = np.array(np.imag(fourierModeFile['rxx_hat'][:,mode_number]))
    rxy_hat_r = np.array(np.real(fourierModeFile['rxy_hat'][:,mode_number]))
    rxy_hat_i = np.array(np.imag(fourierModeFile['rxy_hat'][:,mode_number]))
    ryy_hat_r = np.array(np.real(fourierModeFile['ryy_hat'][:,mode_number]))
    ryy_hat_i = np.array(np.imag(fourierModeFile['ryy_hat'][:,mode_number]))

    fs = 10.0
    omega_0 = np.array(fourierModeFile['frequencies'][0])*2*np.pi
    omega = np.array(fourierModeFile['frequencies'][mode_number])*2*np.pi
    print('Mode Frequency:',str(omega/(2*np.pi)))

    class UserScalingParameters(object):
        pass
    global ScalingParameters
    ScalingParameters = UserScalingParameters()

    ScalingParameters.fs = fs
    ScalingParameters.MAX_x = 10.0
    ScalingParameters.MAX_y = 10.0 
    ScalingParameters.mean_MAX_x = 10.0
    ScalingParameters.mean_MAX_y = 10.0 # if the scaling is different it should be specified here
    ScalingParameters.MAX_ux_bar = np.max(ux_bar.flatten())
    ScalingParameters.MAX_uy_bar = np.max(uy_bar.flatten())
    ScalingParameters.MIN_x = -2.0
    ScalingParameters.MIN_y = -2.0
    ScalingParameters.MIN_ux_bar = np.min(ux_bar.flatten())
    ScalingParameters.MIN_uy_bar = np.min(uy_bar.flatten())
    ScalingParameters.MAX_rxx = np.max(rxx.flatten())
    ScalingParameters.MAX_rxy = np.max(rxy.flatten())
    ScalingParameters.MAX_ryy = np.max(ryy.flatten())

    ScalingParameters.MAX_ux_bar_hat_r = np.max(ux_hat_r.flatten())
    ScalingParameters.MAX_ux_bar_hat_i = np.max(ux_hat_i.flatten())
    ScalingParameters.MAX_uy_bar_hat_r = np.max(uy_hat_r.flatten())
    ScalingParameters.MAX_uy_bar_hat_i = np.max(uy_hat_i.flatten())

    ScalingParameters.MAX_rxx_hat_r = np.max(rxx_hat_r.flatten())
    ScalingParameters.MAX_rxx_hat_i = np.max(rxx_hat_i.flatten())
    ScalingParameters.MAX_rxy_hat_r = np.max(rxy_hat_r.flatten())
    ScalingParameters.MAX_rxy_hat_i = np.max(rxy_hat_i.flatten())
    ScalingParameters.MAX_ryy_hat_r = np.max(ryy_hat_r.flatten())
    ScalingParameters.MAX_ryy_hat_i = np.max(ryy_hat_i.flatten())

    ScalingParameters.MAX_p_bar= 1 # estimated maximum pressure, we should 
    ScalingParameters.MAX_p_hat= 0.2*np.power((omega_0/omega),2.0) # since this decays with frequency, we multiply by the inverse to prevent a scaling issue
    ScalingParameters.nu_mol = 0.0066667
    ScalingParameters.batch_size = 32
    ScalingParameters.colloc_batch_size = 32
    ScalingParameters.boundary_batch_size = 16
    ScalingParameters.physics_loss_coefficient = tf.cast(1.0,tf_dtype)
    ScalingParameters.boundary_loss_coefficient = tf.cast(1.0,tf_dtype)
    ScalingParameters.data_loss_coefficient = tf.cast(1.0,tf_dtype)

    n_colloc = 5000

    # prepare the reference dataset for plotting

    global X_plot
    global Y_plot
    X_grid_plot = X_grid
    Y_grid_plot = Y_grid
    X_plot = np.stack((X_grid_plot.flatten(),Y_grid_plot.flatten()),axis=1)

    # compute mask for inside the cylinder, so make a mask
    cylinder_mask = np.reshape(np.power(x,2.0)+np.power(y,2.0)<=np.power(d/2.0,2.0),[x.shape[0],])

    # if we are downsampling and then upsampling, downsample the source data
    if supersample_factor>0:
        downsample_inds, ndx,ndy = compute_downsample_inds_center(supersample_factor,X_grid[:,0],Y_grid[0,:].transpose())
        x = x[downsample_inds]
        y = y[downsample_inds]
        ux_bar = ux_bar[downsample_inds]
        uy_bar = uy_bar[downsample_inds]
        rxx = rxx[downsample_inds]
        rxy = rxy[downsample_inds]
        ryy = ryy[downsample_inds]
        ux_hat_r = ux_hat_r[downsample_inds]
        ux_hat_i = ux_hat_i[downsample_inds]
        uy_hat_r = uy_hat_r[downsample_inds]
        uy_hat_i = uy_hat_i[downsample_inds]
        rxx_hat_r = rxx_hat_r[downsample_inds]
        rxx_hat_i = rxx_hat_i[downsample_inds]
        rxy_hat_r = rxy_hat_r[downsample_inds]
        rxy_hat_i = rxy_hat_i[downsample_inds]
        ryy_hat_r = ryy_hat_r[downsample_inds]
        ryy_hat_i = ryy_hat_i[downsample_inds]
        cylinder_mask = cylinder_mask[downsample_inds]

    print('max_x: ',ScalingParameters.MAX_x)
    print('min_x: ',ScalingParameters.MIN_x)
    print('max_y: ',ScalingParameters.MAX_y)
    print('min_y: ',ScalingParameters.MIN_y)

    # remove the inside quantities (from interpolation to grid)
    x = np.delete(x,np.nonzero(cylinder_mask),axis=0)
    y = np.delete(y,np.nonzero(cylinder_mask),axis=0)
    ux_bar = np.delete(ux_bar,np.nonzero(cylinder_mask),axis=0)
    uy_bar = np.delete(uy_bar,np.nonzero(cylinder_mask),axis=0)
    rxx = np.delete(rxx,np.nonzero(cylinder_mask),axis=0)
    rxy = np.delete(rxy,np.nonzero(cylinder_mask),axis=0)
    ryy = np.delete(ryy,np.nonzero(cylinder_mask),axis=0)

    ux_hat_r = np.delete(ux_hat_r,np.nonzero(cylinder_mask),axis=0)
    ux_hat_i = np.delete(ux_hat_i,np.nonzero(cylinder_mask),axis=0)
    uy_hat_r = np.delete(uy_hat_r,np.nonzero(cylinder_mask),axis=0)
    uy_hat_i = np.delete(uy_hat_i,np.nonzero(cylinder_mask),axis=0)
    rxx_hat_r = np.delete(rxx_hat_r,np.nonzero(cylinder_mask),axis=0)
    rxx_hat_i = np.delete(rxx_hat_i,np.nonzero(cylinder_mask),axis=0)
    rxy_hat_r = np.delete(rxy_hat_r,np.nonzero(cylinder_mask),axis=0)
    rxy_hat_i = np.delete(rxy_hat_i,np.nonzero(cylinder_mask),axis=0)
    ryy_hat_r = np.delete(ryy_hat_r,np.nonzero(cylinder_mask),axis=0)
    ryy_hat_i = np.delete(ryy_hat_i,np.nonzero(cylinder_mask),axis=0)   

    # normalize the training data:
    x_train = x/ScalingParameters.MAX_x
    y_train = y/ScalingParameters.MAX_y
    ux_bar_train = ux_bar/ScalingParameters.MAX_ux_bar
    uy_bar_train = uy_bar/ScalingParameters.MAX_uy_bar
    rxx_train = rxx/ScalingParameters.MAX_rxx
    rxy_train = rxy/ScalingParameters.MAX_rxy
    ryy_train = ryy/ScalingParameters.MAX_ryy
    ux_hat_r_train = ux_hat_r/ScalingParameters.MAX_ux_bar_hat_r
    ux_hat_i_train = ux_hat_i/ScalingParameters.MAX_ux_bar_hat_i
    uy_hat_r_train = uy_hat_r/ScalingParameters.MAX_uy_bar_hat_r
    uy_hat_i_train = uy_hat_i/ScalingParameters.MAX_uy_bar_hat_i

    rxx_hat_r_train = rxx_hat_r/ScalingParameters.MAX_rxx_hat_r
    rxx_hat_i_train = rxx_hat_i/ScalingParameters.MAX_rxx_hat_i
    rxy_hat_r_train = rxy_hat_r/ScalingParameters.MAX_rxy_hat_r
    rxy_hat_i_train = rxy_hat_i/ScalingParameters.MAX_rxy_hat_i
    ryy_hat_r_train = ryy_hat_r/ScalingParameters.MAX_ryy_hat_r
    ryy_hat_i_train = ryy_hat_i/ScalingParameters.MAX_ryy_hat_i

    print("MAX_ux_bar_hat_r:",ScalingParameters.MAX_ux_bar_hat_r)
    print("MAX_ux_bar_hat_i:",ScalingParameters.MAX_ux_bar_hat_i)
    print("MAX_uy_bar_hat_r:",ScalingParameters.MAX_uy_bar_hat_r)
    print("MAX_uy_bar_hat_i:",ScalingParameters.MAX_uy_bar_hat_i)
    print("MAX_rxx_hat_r:",ScalingParameters.MAX_rxx_hat_r)
    print("MAX_rxx_hat_i:",ScalingParameters.MAX_rxx_hat_i)
    print("MAX_rxy_hat_r:",ScalingParameters.MAX_rxy_hat_r)
    print("MAX_rxy_hat_i:",ScalingParameters.MAX_rxy_hat_i)
    print("MAX_ryy_hat_r:",ScalingParameters.MAX_ryy_hat_r)
    print("MAX_ryy_hat_i:",ScalingParameters.MAX_ryy_hat_i)

    

    # the order here must be identical to inside the cost functions
    # LBFGS, since we form a single matrix anyway, dont duplicate the data
    X_train = np.stack((x_train,y_train),axis=1)
    O_train = np.stack((ux_bar_train,uy_bar_train,rxx_train,rxy_train,ryy_train),axis=1) # training data
    F_train = np.stack((ux_hat_r_train,ux_hat_i_train,uy_hat_r_train,uy_hat_i_train,rxx_hat_r_train,rxx_hat_i_train,rxy_hat_r_train,rxy_hat_i_train,ryy_hat_r_train,ryy_hat_i_train),axis=1) # training data

    boundary_tuple  = boundary_points_function(360)
    X_colloc = colloc_points_function(n_colloc)


    
    # create the NNs    
    # load the saved mean model
    with tf.device('/CPU:0'):
        mean_model_filename,mean_training_steps = find_highest_numbered_file(data_dir+'meanField_PINN_S'+str(supersample_factor)+'_ep','[0-9]*','_model.h5')
        model_mean = keras.models.load_model(mean_model_filename,custom_objects={})
        model_mean.trainable=False

    # get the values for the mean_grads_train tensor
    mean_grads_train = mean_grads_cartesian(model_mean,X_colloc,ScalingParameters) # values at the collocation points
    mean_grads_pred = mean_grads_cartesian(model_mean,X_plot*(1.0/ScalingParameters.MAX_x),ScalingParameters) # at all points, for reconstruction
    from FANS_Data_Assimilation.lib.layers import FourierEmbeddingLayer
    # check if the model has been created before, if so load it

    optimizer = keras.optimizers.Adam(learning_rate=1E-4) # we dont use the batch wise optimization, but its here if needed
    embedding_wavenumber_vector = np.linspace(0,(mode_number+1)*2*np.pi*5,41) # in normalized domain! in this case the wavenumber of the 3rd harmonic is roughly pi rad/s so we double that
    # we need to check if there are already checkpoints for this job
    model_file,temp_trainingsteps = find_highest_numbered_file(data_dir+job_name+'_ep','[0-9]*','_model.h5')
    # check if the model has been created, if so check if weights exist
    if model_file is not None:
        with tf.device(tf_device_string):
            model_FANS,training_steps = load_custom()
    else:
        # create a new model
        training_steps = 0
        with tf.device(tf_device_string):        
            inputs = keras.Input(shape=(2,),name='coordinates')
            lo = FourierEmbeddingLayer(embedding_wavenumber_vector)(inputs)
            lo = keras.layers.Dense(141,activation='tanh')(lo)
            for _ in range(9):
                lo = keras.layers.Dense(141,activation='tanh')(lo)
            outputs = keras.layers.Dense(12,activation='linear',name='dynamical_quantities')(lo)
            model_FANS = keras.Model(inputs=inputs,outputs=outputs)
            model_FANS.summary()
            # save the model only on startup
            model_FANS.save(savedir+job_name+'_ep0_model.h5')


    # setup the training data
    # this time we randomly shuffle the order of X and O
    rng = np.random.default_rng()

    # train the network
    last_epoch_time = datetime.now()
    average_epoch_time=timedelta(minutes=10)
    LBFGS_steps = 333
    LBFGS_epochs = 3*LBFGS_steps

    L_iter = 0
    boundary_tuple = boundary_points_function(360)
    X_colloc = colloc_points_function(n_colloc) # one A100 max = 60k?
    mean_grads_train = mean_grads_cartesian(model_mean,X_colloc,ScalingParameters) # compute gradients at training data locations
    func = train_LBFGS(model_FANS,tf.cast(X_train,tf_dtype),tf.cast(F_train,tf_dtype),X_colloc,mean_grads_train,boundary_tuple,ScalingParameters)
    init_params = tf.dynamic_stitch(func.idx, model_FANS.trainable_variables)
                
    while True:
            
        last_epoch_time = datetime.now()
        # train the model with L-BFGS solver
        results = tfp.optimizer.lbfgs_minimize(value_and_gradients_function=func, initial_position=init_params, max_iterations=LBFGS_steps,f_relative_tolerance=1E-16,stopping_condition=tfp.optimizer.converged_all)
        func.assign_new_model_parameters(results.position)
        init_params = tf.dynamic_stitch(func.idx, model_FANS.trainable_variables) # we need to reasign the parameters otherwise we start from the beginning each time
        training_steps = training_steps + LBFGS_epochs
        L_iter = L_iter+1
                
        # after training, the final optimized parameters are still in results.position
        # so we have to manually put them back to the model
    
        # check if we are out of time
        average_epoch_time = (average_epoch_time+(datetime.now()-last_epoch_time))/2
        if (datetime.now()+average_epoch_time)>end_time:
            model_FANS.save_weights(savedir+job_name+'_ep'+str(np.uint(training_steps))+'.weights.h5')
            model_FANS.save(savedir+job_name+'_ep'+str(np.uint(training_steps))+'_model.h5')
            save_pred() # save predicted modes for reconstruction
            exit()

        if np.mod(L_iter,10)==0:
            # save every 10 LBFGS iterations and rerandomize collocation points
            save_pred()
            model_FANS.save_weights(savedir+job_name+'_ep'+str(np.uint(training_steps))+'.weights.h5')
            boundary_tuple = boundary_points_function(360)
            X_colloc = colloc_points_function(n_colloc)
            mean_grads_train = mean_grads_cartesian(model_mean,X_colloc,ScalingParameters)
            func = train_LBFGS(model_FANS,tf.cast(X_train,tf_dtype),tf.cast(F_train,tf_dtype),X_colloc,mean_grads_train,boundary_tuple,ScalingParameters)
            init_params = tf.dynamic_stitch(func.idx, model_FANS.trainable_variables)


