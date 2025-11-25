
import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
import math

# a more classical fourier embedding layer, passes through the input
class FourierEmbeddingLayer(keras.layers.Layer):
    # Chris O'Neill, University of Calgary 2023
    
    def __init__(self,frequency_vector,**kwargs):
        super(FourierEmbeddingLayer,self).__init__()
        self.frequency_vector = tf.reshape(tf.convert_to_tensor(tf.cast(frequency_vector,tf.float64)),(1,1,tf.size(frequency_vector)))

    def get_config(self):
        config = super().get_config()
        config.update({
            "frequency_vector":self.frequency_vector.numpy(),
        })
        return config
          
    def call(self,inputs):
        inp_shape = tf.shape(inputs)
        inp_prod = tf.reshape(tf.multiply(tf.reshape(inputs,(inp_shape[0],inp_shape[-1],1)),self.frequency_vector),(inp_shape[0],inp_shape[-1]*tf.shape(self.frequency_vector)[2]))
        return tf.concat((inputs,tf.cos(inp_prod),tf.sin(inp_prod)),axis=1)
