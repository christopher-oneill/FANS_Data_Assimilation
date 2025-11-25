


import tensorflow as tf

import tensorflow.keras as keras
import h5py
#import tensorflow_probability as tfp
from smt.sampling_methods import LHS

keras.backend.set_floatx('float64')
tf_dtype=tf.float64
import numpy as np

from datetime import datetime
from datetime import timedelta

import sys
import os
import platform


# save and load functions

def save_pred():
    global i_test
    global savedir
    global ScalingParameters
    global training_steps
    pred = model_RANS(tf.cast(i_test,tf_dtype),training=False)
    h5f = h5py.File(savedir+job_name+'_ep'+str(np.uint(training_steps))+'_pred.h5','w')
    h5f.create_dataset('pred',data=pred)
    h5f.close()
    if ScalingParameters.physics_loss_coefficient!=0:
        t_mx,t_my,t_mass,t_cr = RANS_reynolds_stress_cartesian(model_RANS,ScalingParameters,tf.cast(i_test,tf_dtype))
        h5f = h5py.File(savedir+job_name+'_ep'+str(np.uint(training_steps))+'_error.h5','w')
        h5f.create_dataset('mxr',data=t_mx)
        h5f.create_dataset('myr',data=t_my)
        h5f.create_dataset('massr',data=t_mass)
        h5f.close()

def load_custom():
    model_filename,model_training_steps = find_highest_numbered_file(savedir+job_name+'_ep','[0-9]*','_model.h5')
    model_RANS = keras.models.load_model(model_filename,custom_objects={})
    # check if the weights are newer
    checkpoint_filename,weights_training_steps = find_highest_numbered_file(savedir+job_name+'_ep','[0-9]*','.weights.h5')

    if checkpoint_filename is not None:
        if weights_training_steps>model_training_steps:
            model_RANS.load_weights(checkpoint_filename)
            training_steps = weights_training_steps
            # if we load from weights, save the model in h5 so we have it
            model_RANS.save(savedir+job_name+'_ep'+str(training_steps)+'_model.h5')
        else:
            training_steps = model_training_steps
    
    model_RANS.summary()
    print('Model Loaded. Epoch',str(training_steps))
    #optimizer.build(model_RANS.trainable_variables)
    return model_RANS, training_steps

# import the physics
@tf.function
def BC_RANS_reynolds_stress_pressure(model_RANS,BC_points):
    up = model_RANS(BC_points)
    # knowns
    # unknowns
    p = up[:,5]
    return tf.reduce_mean(tf.square(p))

@tf.function
def BC_RANS_wall(model_RANS,ScalingParameters,BC_points):
    wall_coord = BC_points[:,0:2]
    up = model_RANS(wall_coord)
    # knowns
    ux_bar = up[:,0]
    uy_bar = up[:,1]
    rxx = up[:,2]
    rxy = up[:,3]
    ryy = up[:,4]


    return tf.reduce_mean(tf.square(ux_bar))+tf.reduce_mean(tf.square(uy_bar))+tf.reduce_mean(tf.square(rxx))+tf.reduce_mean(tf.square(rxy))+tf.reduce_mean(tf.square(ryy)) #+tf.square(grad_p_norm)


@tf.function
def RANS_gradients(model_RANS,ScalingParameters,colloc_tensor):
    up = model_RANS(colloc_tensor)
    # knowns
    ux_bar = up[:,0]*ScalingParameters.MAX_ux_bar
    uy_bar = up[:,1]*ScalingParameters.MAX_uy_bar
    rxx = up[:,2]*ScalingParameters.MAX_rxx
    rxy = up[:,3]*ScalingParameters.MAX_rxy
    ryy = up[:,4]*ScalingParameters.MAX_ryy
    # unknowns
    p_bar = up[:,5]*ScalingParameters.MAX_p_bar
    
    # compute the gradients of the quantities
    
    # first gradients
    dux_bar = tf.gradients((ux_bar,), (colloc_tensor))[0]
    duy_bar = tf.gradients((uy_bar,), (colloc_tensor))[0]
    drxx = tf.gradients((rxx,), (colloc_tensor))[0]
    drxy = tf.gradients((rxy,), (colloc_tensor))[0]
    dryy = tf.gradients((ryy,), (colloc_tensor))[0]
    dp_bar = tf.gradients((p_bar,), (colloc_tensor))[0]
    # ux_bar grads

    ux_bar_x = dux_bar[:,0]/ScalingParameters.MAX_x
    ux_bar_y = dux_bar[:,1]/ScalingParameters.MAX_y
    
    # uy_bar gradient
    uy_bar_x = duy_bar[:,0]/ScalingParameters.MAX_x
    uy_bar_y = duy_bar[:,1]/ScalingParameters.MAX_y


    # gradient unmodeled reynolds stresses
    rxx_x = drxx[:,0]/ScalingParameters.MAX_x
    rxy_x = drxy[:,0]/ScalingParameters.MAX_x
    rxy_y = drxy[:,1]/ScalingParameters.MAX_y
    ryy_y = dryy[:,1]/ScalingParameters.MAX_y

    # pressure gradients
    p_bar_x = dp_bar[:,0]/ScalingParameters.MAX_x
    p_bar_y = dp_bar[:,1]/ScalingParameters.MAX_y

    # second gradients
    (dux_bar_x) = tf.gradients((ux_bar_x,),(colloc_tensor,))[0]
    (dux_bar_y) = tf.gradients((ux_bar_y,),(colloc_tensor,))[0]
    (duy_bar_x) = tf.gradients((uy_bar_x,),(colloc_tensor,))[0]
    (duy_bar_y) = tf.gradients((uy_bar_y,),(colloc_tensor,))[0]
    # and second derivative
    ux_bar_xx = dux_bar_x[:,0]/ScalingParameters.MAX_x
    ux_bar_yy = dux_bar_y[:,1]/ScalingParameters.MAX_y
    uy_bar_xx = duy_bar_x[:,0]/ScalingParameters.MAX_x
    uy_bar_yy = duy_bar_y[:,1]/ScalingParameters.MAX_y

    # governing equations
    return tf.stack((ux_bar_x, ux_bar_y, uy_bar_x, uy_bar_y, rxx_x, rxy_x, rxy_y, ryy_y, p_bar_x, p_bar_y, ux_bar_xx, ux_bar_yy, uy_bar_xx, uy_bar_yy),axis=1)

@tf.function
def RANS_reynolds_stress_cartesian(model_RANS,ScalingParameters,colloc_tensor):
    # in this version we try to trace the graph only twice (first gradient, second gradient)
    up = model_RANS(colloc_tensor)
    # knowns
    ux_bar = up[:,0]*ScalingParameters.MAX_ux_bar
    uy_bar = up[:,1]*ScalingParameters.MAX_uy_bar
    rxx = up[:,2]*ScalingParameters.MAX_rxx
    rxy = up[:,3]*ScalingParameters.MAX_rxy
    ryy = up[:,4]*ScalingParameters.MAX_ryy
    # unknowns
    p_bar = up[:,5]*ScalingParameters.MAX_p_bar
    
    # compute the gradients of the quantities
    
    # first gradients
    dux_bar = tf.gradients((ux_bar,), (colloc_tensor))[0]
    duy_bar = tf.gradients((uy_bar,), (colloc_tensor))[0]
    drxx = tf.gradients((rxx,), (colloc_tensor))[0]
    drxy = tf.gradients((rxy,), (colloc_tensor))[0]
    dryy = tf.gradients((ryy,), (colloc_tensor))[0]
    dp_bar = tf.gradients((p_bar,), (colloc_tensor))[0]
    # ux_bar grads

    ux_bar_x = dux_bar[:,0]/ScalingParameters.MAX_x
    ux_bar_y = dux_bar[:,1]/ScalingParameters.MAX_y
    
    # uy_bar gradient
    uy_bar_x = duy_bar[:,0]/ScalingParameters.MAX_x
    uy_bar_y = duy_bar[:,1]/ScalingParameters.MAX_y


    # gradient unmodeled reynolds stresses
    rxx_x = drxx[:,0]/ScalingParameters.MAX_x
    rxy_x = drxy[:,0]/ScalingParameters.MAX_x
    rxy_y = drxy[:,1]/ScalingParameters.MAX_y
    ryy_y = dryy[:,1]/ScalingParameters.MAX_y

    # pressure gradients
    p_bar_x = dp_bar[:,0]/ScalingParameters.MAX_x
    p_bar_y = dp_bar[:,1]/ScalingParameters.MAX_y

    # second gradients
    (dux_bar_x) = tf.gradients((ux_bar_x,),(colloc_tensor,))[0]
    (dux_bar_y) = tf.gradients((ux_bar_y,),(colloc_tensor,))[0]
    (duy_bar_x) = tf.gradients((uy_bar_x,),(colloc_tensor,))[0]
    (duy_bar_y) = tf.gradients((uy_bar_y,),(colloc_tensor,))[0]
    # and second derivative
    ux_bar_xx = dux_bar_x[:,0]/ScalingParameters.MAX_x
    ux_bar_yy = dux_bar_y[:,1]/ScalingParameters.MAX_y
    uy_bar_xx = duy_bar_x[:,0]/ScalingParameters.MAX_x
    uy_bar_yy = duy_bar_y[:,1]/ScalingParameters.MAX_y

    # governing equations
    f_x = (ux_bar*ux_bar_x + uy_bar*ux_bar_y) + (rxx_x + rxy_y) + p_bar_x - (ScalingParameters.nu_mol)*(ux_bar_xx+ux_bar_yy)  #+ rxx_x + rxy_y    #- nu*(ur_rr+ux_bar_rx + ur_r/r - ur/pow(r,2))
    f_y = (ux_bar*uy_bar_x + uy_bar*uy_bar_y) + (rxy_x + ryy_y) + p_bar_y - (ScalingParameters.nu_mol)*(uy_bar_xx+uy_bar_yy)#+ rxy_x + ryy_y    #- nu*(ux_bar_xx+ur_xr+ur_x/r)
    f_mass = ux_bar_x + uy_bar_y
    f_cr = tf.multiply(tf.cast(tf.math.less(rxx,tf.cast(0.0,tf_dtype)),tf_dtype),tf.abs(rxx))+tf.multiply(tf.cast(tf.math.less(ryy,tf.cast(0.0,tf_dtype)),tf_dtype),tf.abs(ryy)) # tr(ReStress)>0 by defn
    
    return f_x, f_y, f_mass, f_cr

def batch_RANS_reynolds_stress_cartesian(model_RANS,ScalingParameters,colloc_tensor,batch_size=1000):
    n_batch = np.int64(np.ceil(colloc_tensor.shape[0]/(1.0*batch_size)))
    f_x_list = []
    f_y_list = []
    f_m_list = []
    progbar = keras.utils.Progbar(n_batch)
    for batch in range(0,n_batch):
        progbar.update(batch+1)
        batch_inds = np.arange(batch*batch_size,np.min([(batch+1)*batch_size,colloc_tensor.shape[0]]))
        f_x, f_y, f_m, c_r = RANS_reynolds_stress_cartesian(model_RANS,ScalingParameters,tf.gather(colloc_tensor,batch_inds))
        f_x_list.append(f_x)
        f_y_list.append(f_y)
        f_m_list.append(f_m)
    
    # combine the batches together
    f_x = tf.concat(f_x_list,axis=0)
    f_y = tf.concat(f_y_list,axis=0)
    f_m = tf.concat(f_m_list,axis=0)

    return f_x, f_y, f_m

@tf.function
def RANS_physics_loss(model_RANS,ScalingParameters,colloc_points,): # def custom_loss_wrapper(colloc_tensor_f,BCs,BCs_p,BCs_t):
    mx,my,mass,cr = RANS_reynolds_stress_cartesian(model_RANS,ScalingParameters,colloc_points)
    physical_loss1 = tf.reduce_mean(tf.square(mx))
    physical_loss2 = tf.reduce_mean(tf.square(my))
    physical_loss3 = tf.reduce_mean(tf.square(mass))
    constraint_loss = tf.reduce_mean(tf.square(cr)) # non-negative reynolds stresses
    physics_loss = physical_loss1 + physical_loss2 + physical_loss3 + constraint_loss
    return physics_loss


@tf.function
def RANS_boundary_loss(model_RANS,ScalingParameters,boundary_tuple):
    (BC_p,BC_wall) = boundary_tuple
    BC_pressure_loss = BC_RANS_reynolds_stress_pressure(model_RANS,BC_p) 
    BC_wall_loss = BC_RANS_wall(model_RANS,ScalingParameters,BC_wall)
                       
    boundary_loss = (BC_wall_loss + BC_pressure_loss) #  + BC_wall2 +   + BC_cylinder_inside_loss + BC_inlet_loss2
    return boundary_loss


# collloc and boundary functions

# define the collocation points

def colloc_points_function(b):
    colloc_limits3 = np.array([[-2.0,10.0],[-2.0,2.0]])
    colloc_sample_lhs3 = LHS(xlimits=colloc_limits3)
    colloc_lhs3 = colloc_sample_lhs3(b)

    colloc_merged = colloc_lhs3

    # remove points inside the cylinder
    c1_loc = np.array([0,0],dtype=np.float64)
    cylinder_inds = np.less(np.power(np.power(colloc_merged[:,0]-c1_loc[0],2)+np.power(colloc_merged[:,1]-c1_loc[1],2),0.5*d),0.5)
    print('points inside_cylinder: ',np.sum(cylinder_inds))
    colloc_merged = np.delete(colloc_merged,cylinder_inds[0,:],axis=0)
    print('colloc_merged.shape',colloc_merged.shape)

    f_colloc_train = colloc_merged*np.array([1/ScalingParameters.MAX_x,1/ScalingParameters.MAX_y])
    np.random.shuffle(f_colloc_train)
    return tf.cast(f_colloc_train,tf_dtype)


def boundary_points_function(cyl):
    # define boundary condition points
    theta = np.linspace(0,2*np.pi,cyl)
    ns_BC_x = 0.5*d*np.cos(theta)/ScalingParameters.MAX_x # we beed to normalize the boundary conditions as well
    ns_BC_y = 0.5*d*np.sin(theta)/ScalingParameters.MAX_y
    cyl_BC_vec = np.hstack((ns_BC_x.reshape(-1,1),ns_BC_y.reshape(-1,1),theta.reshape(-1,1)))

    p_BC_x = np.array([10.0,10.0,0.0])/ScalingParameters.MAX_x
    p_BC_y = np.array([-2.0,2.0,0.0])/ScalingParameters.MAX_y
    p_BC_vec = np.hstack((p_BC_x.reshape(-1,1),p_BC_y.reshape(-1,1)))

    # random points outside the domain for no reynolds stress condition
    return tf.cast(p_BC_vec,tf_dtype),tf.cast(cyl_BC_vec,tf_dtype)

# training functions

@tf.function
def compute_loss(x,y,colloc_x,boundary_tuple,ScalingParameters):
    y_pred = model_RANS(x,training=True)
    data_loss = tf.reduce_sum(tf.reduce_mean(tf.square(y_pred[:,0:5]-y),axis=0),axis=0) 
    physics_loss = RANS_physics_loss(model_RANS,ScalingParameters,colloc_x) #tf.cast(0.0,tf_dtype)#
    boundary_loss = RANS_boundary_loss(model_RANS,ScalingParameters,boundary_tuple)

    total_loss = ScalingParameters.physics_loss_coefficient*data_loss + ScalingParameters.physics_loss_coefficient*physics_loss + ScalingParameters.boundary_loss_coefficient*boundary_loss
    return total_loss, data_loss, physics_loss, boundary_loss

# define the training functions
@tf.function
def train_step(x,y,colloc_x,boundary_tuple,ScalingParameters):
    with tf.GradientTape() as tape:
        total_loss ,data_loss, physics_loss, boundary_loss = compute_loss(x,y,colloc_x,boundary_tuple,ScalingParameters)

    grads = tape.gradient(total_loss,model_RANS.trainable_weights)
    optimizer.apply_gradients(zip(grads,model_RANS.trainable_weights))
    return total_loss, data_loss, physics_loss, boundary_loss

def fit_epoch(i_train,o_train,colloc_vector,boundary_tuple,ScalingParameters):
    global training_steps
    batches = np.int64(np.ceil(i_train.shape[0]/(1.0*ScalingParameters.batch_size)))
    # sort colloc_points by error
    #i_sampled,o_sampled = data_sample_by_err(i_train,o_train,i_train.shape[0])
    i_sampled = i_train
    o_sampled = o_train

    colloc_rand_indices = np.random.choice(np.arange(colloc_vector.shape[0]),batches*ScalingParameters.colloc_batch_size)
    colloc_rand = tf.gather(colloc_vector,colloc_rand_indices,axis=0)

    (BC_p_epoch,BC_wall_epoch) = boundary_tuple
    BC_wall_rand = tf.gather(BC_wall_epoch,np.random.choice(np.arange(BC_wall_epoch.shape[0]),batches*ScalingParameters.boundary_batch_size),axis=0)
  
    
    progbar = keras.utils.Progbar(batches)
    loss_vec = np.zeros((batches,),np.float64)
    data_vec = np.zeros((batches,),np.float64)
    physics_vec = np.zeros((batches,),np.float64)
    boundary_vec = np.zeros((batches,),np.float64)

    for batch in range(batches):
        progbar.update(batch+1)
        
        i_batch = i_sampled[(batch*ScalingParameters.batch_size):np.min([(batch+1)*ScalingParameters.batch_size,i_train.shape[0]]),:]
        o_batch = o_sampled[(batch*ScalingParameters.batch_size):np.min([(batch+1)*ScalingParameters.batch_size,o_train.shape[0]]),:]

        colloc_batch = colloc_rand[(batch*ScalingParameters.colloc_batch_size):np.min([(batch+1)*ScalingParameters.colloc_batch_size,colloc_rand.shape[0]]),:]
        BC_wall_batch = BC_wall_rand[(batch*ScalingParameters.boundary_batch_size):np.min([(batch+1)*ScalingParameters.boundary_batch_size,BC_wall_rand.shape[0]]),:]

        loss_value, data_loss, physics_loss, boundary_loss = train_step(tf.cast(i_batch,tf_dtype),tf.cast(o_batch,tf_dtype),tf.cast(colloc_batch,tf_dtype),(BC_p_epoch,BC_wall_batch),ScalingParameters) #
        loss_vec[batch] = loss_value.numpy()
        data_vec[batch] = data_loss.numpy()
        physics_vec[batch] = physics_loss.numpy()
        boundary_vec[batch] = boundary_loss.numpy()

    training_steps = training_steps+1
    print('Epoch',str(training_steps),f" Loss: {np.mean(loss_vec):.6e}",f" Data loss: {np.mean(data_vec):.6e}")
    print(f" Physics loss: {np.mean(physics_vec):.6e}",f" Boundary loss: {np.mean(boundary_vec):.6e}",)



def train_LBFGS(model,x,y,colloc_x,boundary_tuple,ScalingParameters):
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
            #loss_value = loss(model(train_x, training=True), train_y) # jvs
            loss_value = compute_loss(x,y,colloc_x,boundary_tuple,ScalingParameters)[0]

        # calculate gradients and convert to 1D tf.Tensor
        grads = tape.gradient(loss_value, model.trainable_variables)
        grads = tf.dynamic_stitch(idx, grads)

        # print out iteration & loss
        f.iter.assign_add(1)
        tf.print("Iter:", f.iter, "loss:", loss_value,"time:",tf.timestamp()-f.last_time,"s")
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





assert len(sys.argv)==2 # get the sparsity argument from the commandline
supersample_factor = int(sys.argv[1]) # the sparsity factor


global job_name 
job_name = 'meanField_PINN_S{:d}'.format(supersample_factor)

# set the length of the job
start_time = datetime.now()
start_timestamp = datetime.strftime(start_time,'%Y%m%d%H%M%S')
job_duration = timedelta(hours=24,minutes=0)
end_time = start_time+job_duration

# set if we use the GPU; by default we don't
use_GPU = False 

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
from FANS_Data_Assimilation.lib.file_util import find_highest_numbered_file
from FANS_Data_Assimilation.lib.downsample import compute_downsample_inds_center



# read the data
meanFieldFile = h5py.File(data_dir+'meanFields.h5','r')
configFile = h5py.File(data_dir+'configuration.h5','r')


global colloc_sampled

global X_grid
global Y_grid

x = np.array(configFile['X_vec'][0,:])
X_grid = np.array(configFile['X_grid'])
y = np.array(configFile['X_vec'][1,:])
Y_grid = np.array(configFile['Y_grid'])
global d
d = np.array(configFile['cylinderDiameter'])
fs =  np.array(configFile['fs'])


ux_bar = np.array(meanFieldFile['ux_bar'])
uy_bar= np.array(meanFieldFile['uy_bar'])
rxx = np.array(meanFieldFile['rxx'])
rxy = np.array(meanFieldFile['rxy'])
ryy = np.array(meanFieldFile['ryy'])

MAX_ux_bar = np.max(ux_bar.ravel())
MAX_uy_bar = np.max(uy_bar.ravel())
MAX_rxx = np.max(rxx.ravel())
MAX_rxy = np.max(rxy.ravel())
MAX_ryy = np.max(ryy.ravel())
MAX_p_bar = 1.0

# compute mask for points inside the cylinder
cylinder_mask = np.reshape(np.power(x,2.0)+np.power(y,2.0)<=np.power(d/2.0,2.0),[x.shape[0],])

# actually we need to solve the pressure inside the cylinder, which means we should supply that the inside quantities are zero
ux_bar[cylinder_mask] = 0.0
uy_bar[cylinder_mask] = 0.0
rxx[cylinder_mask] = 0.0
rxy[cylinder_mask] = 0.0
ryy[cylinder_mask] = 0.0

MAX_x = np.max(X_grid)
MIN_x = np.min(X_grid)
MAX_y = np.max(Y_grid)
MIN_y = np.min(Y_grid)

x_test = 1.0*x/MAX_x
y_test = 1.0*y/MAX_x
global i_test
i_test = np.stack((x_test,y_test),axis=1)


# create a dummy object to contain all the scaling parameters
class UserScalingParameters(object):
    pass
global ScalingParameters
ScalingParameters = UserScalingParameters()
ScalingParameters.fs = fs
ScalingParameters.MAX_x = np.max(x.flatten())
ScalingParameters.MAX_y = ScalingParameters.MAX_x # we scale based on the largest spatial dimension
ScalingParameters.MAX_ux_bar = MAX_ux_bar # we scale based on the max of the whole output array
ScalingParameters.MAX_uy_bar = MAX_uy_bar
ScalingParameters.MIN_x = np.min(x.flatten())
ScalingParameters.MIN_y = np.min(y.flatten())
ScalingParameters.MIN_ux_bar = np.min(ux_bar.flatten())
ScalingParameters.MIN_uy_bar = np.min(uy_bar.flatten())
ScalingParameters.MAX_rxx = MAX_rxx
ScalingParameters.MAX_rxy = MAX_rxy
ScalingParameters.MAX_ryy = MAX_ryy
ScalingParameters.nu_mol = tf.cast(0.0066667,tf_dtype)
ScalingParameters.MAX_p_bar= MAX_p_bar # estimated maximum pressure, we should
ScalingParameters.batch_size = 32
ScalingParameters.colloc_batch_size = 32
ScalingParameters.boundary_batch_size = 16
ScalingParameters.physics_loss_coefficient = tf.cast(1.0,tf_dtype)
ScalingParameters.boundary_loss_coefficient = tf.cast(1.0,tf_dtype)
ScalingParameters.data_loss_coefficient = tf.cast(1.0,tf_dtype)

print('MAX_x: ',ScalingParameters.MAX_x)
print('MIN_x: ',ScalingParameters.MIN_x)
print('MAX_y: ',ScalingParameters.MAX_y)
print('MAX_x: ',ScalingParameters.MIN_y)


# if we are downsampling and then upsampling, downsample the source data
if supersample_factor>1:
    n_x = np.array(configFile['X_grid']).size
    n_y = np.array(configFile['X_grid']).size

    downsample_inds, ndx,ndy = compute_downsample_inds_center(supersample_factor,X_grid[:,0],Y_grid[0,:].transpose())

    print(ndx)
    print(ndy)

    x = x[downsample_inds]
    y = y[downsample_inds]
    ux_bar = ux_bar[downsample_inds]
    uy_bar = uy_bar[downsample_inds]
    rxx = rxx[downsample_inds]
    rxy = rxy[downsample_inds]
    ryy = ryy[downsample_inds]

    cylinder_mask = cylinder_mask[downsample_inds]
else:
    n_x = np.array(configFile['X_grid']).size
    n_y = np.array(configFile['X_grid']).size
    print(n_x)
    print(n_y)   

# remove the inside quantities
x = np.delete(x,np.nonzero(cylinder_mask),axis=0)
y = np.delete(y,np.nonzero(cylinder_mask),axis=0)
ux_bar = np.delete(ux_bar,np.nonzero(cylinder_mask),axis=0)
uy_bar = np.delete(uy_bar,np.nonzero(cylinder_mask),axis=0)
rxx = np.delete(rxx,np.nonzero(cylinder_mask),axis=0)
rxy = np.delete(rxy,np.nonzero(cylinder_mask),axis=0)
ryy = np.delete(ryy,np.nonzero(cylinder_mask),axis=0)

print(x.shape)

# for LBFGS we don't need to duplicate since all points and collocs are evaluated in a single step
o_train_LBFGS = np.stack((ux_bar/MAX_ux_bar,uy_bar/MAX_uy_bar,rxx/MAX_rxx,rxy/MAX_rxy,ryy/MAX_ryy),axis=1)
i_train_LBFGS = np.stack((x/MAX_x,y/MAX_x),axis=1)

# copy the arrays if supersample factor is >1 so that the data size is approximately consistent
if supersample_factor>0:
    o_train_backprop = np.stack((np.concatenate([ux_bar for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_ux_bar,np.concatenate([uy_bar for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_uy_bar,np.concatenate([rxx for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_rxx,np.concatenate([rxy for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_rxy,np.concatenate([ryy for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_ryy),axis=1)
    i_train_backprop = np.stack((np.concatenate([x for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_x, np.concatenate([y for i in range(supersample_factor*supersample_factor)],axis=0)/MAX_x),axis=1)
else:
    o_train_backprop = 1.0*o_train_LBFGS
    i_train_backprop = 1.0*i_train_LBFGS

global colloc_vector
boundary_tuple = boundary_points_function(360)
colloc_vector = colloc_points_function(5000)

global training_steps
global model_RANS

if use_GPU:
    tf_device_string ='/GPU:0'
else:
    tf_device_string ='/CPU:0'

# create the optimizer in case we want to do batch training, but we don't use it 
optimizer = keras.optimizers.Adam(learning_rate=1E-4)

# load if exists
model_filename,model_training_steps = find_highest_numbered_file(savedir+job_name+'_ep','[0-9]*','_model.h5')
if model_filename is not None:
    with tf.device(tf_device_string):
        model_RANS,training_steps = load_custom()
else: 
    # model creation
    training_steps = 0
    with tf.device(tf_device_string):        
        inputs = keras.Input(shape=(2,),name='coordinates')
        lo = keras.layers.Dense(100,'tanh')(inputs)
        for i in range(9):
            lo=keras.layers.Dense(100,'tanh')(lo)
        outputs = keras.layers.Dense(6,activation='linear',name='dynamical_quantities')(lo)
        model_RANS = keras.Model(inputs=inputs,outputs=outputs)
        # save the model architecture only once on setup
        model_RANS.save(savedir+job_name+'_ep'+str(training_steps)+'_model.h5')
        model_RANS.summary()


LBFGS_steps = 333
LBFGS_epochs = 3*LBFGS_steps

# training
history_list = []

last_epoch_time = datetime.now()
average_epoch_time=timedelta(minutes=10)

if True:
    # LBFGS
    import tensorflow_probability as tfp
    L_iter = 0
    boundary_tuple = boundary_points_function(360)
    colloc_vector = colloc_points_function(5000) # one A100 max = 60k?
    func = train_LBFGS(model_RANS,tf.cast(i_train_LBFGS,tf_dtype),tf.cast(o_train_LBFGS,tf_dtype),colloc_vector,boundary_tuple,ScalingParameters)
    init_params = tf.dynamic_stitch(func.idx, model_RANS.trainable_variables)
            
    while True:
        
        last_epoch_time = datetime.now()
        # train the model with L-BFGS solver
        results = tfp.optimizer.lbfgs_minimize(value_and_gradients_function=func, initial_position=init_params, max_iterations=LBFGS_steps,f_relative_tolerance=1E-16,stopping_condition=tfp.optimizer.converged_all)
        func.assign_new_model_parameters(results.position)
        init_params = tf.dynamic_stitch(func.idx, model_RANS.trainable_variables) # we need to reasign the parameters otherwise we start from the beginning each time
        training_steps = training_steps + LBFGS_epochs
        L_iter = L_iter+1
            
        # after training, the final optimized parameters are still in results.position
        # so we have to manually put them back to the model
 
        # check if we are out of time
        average_epoch_time = (average_epoch_time+(datetime.now()-last_epoch_time))/2
        if (datetime.now()+average_epoch_time)>end_time:
            save_pred() # save the predictions for us to use in reconstruction
            model_RANS.save_weights(savedir+job_name+'_ep'+str(training_steps)+'.weights.h5')
            # note we only save the model on completion, because this compiles the model which slows down the execution of training if done repeatedly
            # if we have a failed run, we can recover the weights into the model by restarting it on the same (linux_bar/windows_cpu/windows_gpu) that it was previously trained on
            model_RANS.save(savedir+job_name+'_ep'+str(training_steps)+'_model.h5')
            exit()

        if np.mod(L_iter,10)==0:
            # every 10 LBFGS steps, save and rerandomize the collocation points
             
            model_RANS.save_weights(savedir+job_name+'_ep'+str(training_steps)+'.weights.h5')
            boundary_tuple = boundary_points_function(360)
            colloc_vector = colloc_points_function(5000)
            func = train_LBFGS(model_RANS,tf.cast(i_train_LBFGS,tf_dtype),tf.cast(o_train_LBFGS,tf_dtype),colloc_vector,boundary_tuple,ScalingParameters)
            init_params = tf.dynamic_stitch(func.idx, model_RANS.trainable_variables)

