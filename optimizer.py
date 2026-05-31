from copy import copy
import logging
import numpy as np
import time
import operator
from collections import OrderedDict
import hashlib 


import torch
import torch.nn as nn
from opt_einsum import contract
from fedlearning import quantizer


from fedlearning.quantizer import *
from fedlearning.evolve import jacobian, empirical_kernel
from fedlearning.evolve import WeightMod


def _generate_projection_matrix(input_dim, proj_dim, seed, device):




    rng_state = torch.get_rng_state()
    cuda_rng_state = None
    if torch.cuda.is_available():
        cuda_rng_state = torch.cuda.get_rng_state()

    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)

    P = torch.randn(input_dim, proj_dim, device=device) / (proj_dim ** 0.5)
    
    torch.set_rng_state(rng_state)
    if torch.cuda.is_available() and cuda_rng_state is not None:
        torch.cuda.set_rng_state(cuda_rng_state)
    return P


def _get_layer_seed(base_seed, layer_name):

    combined_str = f"{base_seed}_{layer_name}"
    hash_val = int(hashlib.sha256(combined_str.encode('utf-8')).hexdigest(), 16)
    return hash_val % (2**32)


def apply_momentum_update(original_weight_dict, target_weight_dict, velocity_dict, momentum, use_nesterov):


    update_step = WeightMod(target_weight_dict)
    w_old_neg = WeightMod(original_weight_dict)
    w_old_neg.mul(-1.0) 
    
    update_step.add(w_old_neg)
    

    if velocity_dict is None:
        velocity = WeightMod(original_weight_dict, mode="zeros")
    else:
        velocity = WeightMod(velocity_dict)

    velocity.mul(momentum)
    velocity.add(update_step)
    final_update = WeightMod(velocity.state_dict())
    
    if use_nesterov:

        final_update.mul(momentum)
        final_update.add(update_step)
        

    w_final = WeightMod(original_weight_dict)
    w_final.add(final_update)
    
    return w_final.state_dict(), velocity.state_dict()


class LocalUpdater(object):
    def __init__(self, config, user_resource):
        try:
            self.device = config.device
            self.lr = user_resource["lr"]
            self.batch_size = user_resource["batch_size"]

            self.xs = torch.from_numpy(user_resource["images"]).to(config.device)
            self.ys = torch.from_numpy(user_resource["labels"]).to(config.device)
            self.label_size = user_resource["labels"].shape[-1]
            self.config = config
        except KeyError:
            logging.error("LocalUpdater initialization failure!")

        if config.loss == "ce":
            self.loss = lambda fx, y: -config.label_size * torch.mean(torch.log(torch.softmax(fx, dim=1)) * y)
        elif config.loss == "mse":
            self.loss = lambda yhat, y: 0.5 * torch.mean((yhat - y) ** 2)
        else:
            raise NotImplementedError

        self.taus = config.taus
        self.loss_type = config.loss
        self.debug = config.debug

    def local_step(self, model, tau=None, device=None):
        if device is None:
            device = self.device
        self.jac_mats = jacobian(model, self.xs, device=device,
                                 jac_batch_size=self.config.jac_batch_size if hasattr(self.config,
                                                                                      "jac_batch_size") else None)

    def uplink_transmit(self):
        return self.jac_mats

    def uplink_transmit_distilled(self, model_state_dict, config):



        if not hasattr(config, 'use_distillation') or not config.use_distillation:
            local_package = self.uplink_transmit()
            num_samples = next(iter(local_package.values())).shape[0]
            return local_package, torch.arange(num_samples)

        local_package = self.jac_mats
        compressed_package = OrderedDict()
        
        proj_dim = getattr(config, 'projection_dim', 200)
        base_seed = getattr(config, 'random_seed', 42)


        for name, jac in local_package.items():
            In_dim = jac.shape[-1]

            if In_dim > proj_dim:
                layer_seed = _get_layer_seed(base_seed, name)
                P = _generate_projection_matrix(In_dim, proj_dim, layer_seed, jac.device)
                

                compressed_jac = torch.matmul(jac, P)
            else:
                compressed_jac = jac

            compressed_package[name] = compressed_jac
        

        num_samples = next(iter(local_package.values())).shape[0]
        return compressed_package, torch.arange(num_samples)


class GlobalUpdater(object):
    def __init__(self, config, **kwargs):
        self.num_users = int(config.users * config.part_rate)
        self.device = config.device

    def init_aggregator(self, model):
        self.global_weight = WeightMod(model.state_dict())
        self.omegas_agg = WeightMod(model.state_dict(), mode="zeros")

    def receive(self, local_package):
        local_package.to(self.device)
        self.omegas_agg.add(local_package)

    def global_step(self):
        self.omegas_agg.div(self.num_users)
        self.global_weight.add(self.omegas_agg)

    def agg_weight(self):
        return self.global_weight.state_dict()


def get_omegas(t, lr, jac_mats,
               ys, fx_t,
               loss_type, state_dict, seed=42): 



    BASE_SEED = seed 

    def jac_col(jac_mats, col_idx, device="cpu"):
        jac = OrderedDict()
        for w_name, jac_mat in jac_mats.items():
            if jac_mat.dim() == 2:
                jac[w_name] = jac_mat.to(device)
            else:
                jac[w_name] = jac_mat[:, col_idx, ...].to(device)
        return jac

    if t[-1] == 0:
        return WeightMod(state_dict, "zeros")


    if loss_type == "ce":
        preds_sum = torch.sum(torch.softmax(fx_t[:-1], dim=-1), dim=0) 
        residuals = preds_sum - (t[-1]) * ys 
        
    elif loss_type == "mse":
        residuals = torch.sum(fx_t[1:], dim=0) - (t[-1]) * ys

    acc_omega = WeightMod(jac_col(jac_mats, 0, "cuda"))
    acc_omega.mat_mul(residuals[:, 0].cuda(), "ij...,i->j...")
    for col in range(1, ys.shape[-1]):
        omega = WeightMod(jac_col(jac_mats, col, "cuda"))
        omega.mat_mul(residuals[:, col].cuda(), "ij...,i->j...")
        acc_omega.add(omega)
    

    for w_name, w_val in acc_omega._weight_dict.items():
        grad_tensor = w_val.data
        
        orig_param = state_dict[w_name]
        orig_shape = orig_param.shape 
        orig_in_dim = orig_shape[-1]
        
        if grad_tensor.shape[-1] != orig_in_dim:

            proj_dim = grad_tensor.shape[-1]
            
            layer_seed = _get_layer_seed(BASE_SEED, w_name)
            P = _generate_projection_matrix(orig_in_dim, proj_dim, layer_seed, grad_tensor.device)
            
            if grad_tensor.dim() == 1:
                recovered = torch.mv(P, grad_tensor) 
            else:
                recovered = torch.matmul(grad_tensor, P.T)
            
            w_val.data = recovered.view(orig_shape)

    if loss_type == "ce":
        acc_omega.mul(-lr * 1 / ys.shape[0])
    elif loss_type == "mse":
        acc_omega.mul(-lr * 1 / ys.shape[0] ** 1 / ys.shape[1])

    return acc_omega
