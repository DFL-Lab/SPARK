import sys

directory_path = "../"
if directory_path not in sys.path:
    sys.path.append(directory_path)

import copy
import time
import numpy as np
import argparse
import yaml
import random
import os
import math

from torch.utils import data

from utils.utils import *
from fedlearning.topology import *
from utils import load_config
from utils.validate import *
from fedlearning.model import *
from fedlearning.dataset import *
from fedlearning.evolve import *

from fedlearning.optimizer import GlobalUpdater, LocalUpdater, get_omegas, apply_momentum_update


def set_random_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def train(config, logger, record, loaded_record):
    user_ids = np.arange(0, config.users)
    dataset = assign_user_data(config, logger)
    test_images = torch.from_numpy(dataset["test_data"]["images"]).to(config.device)
    test_labels = torch.from_numpy(dataset["test_data"]["labels"]).to(config.device)
    taus = np.array(config.taus)


    global_momentum = getattr(config, 'global_momentum', 0.0)
    use_nesterov = getattr(config, 'use_nesterov', False)
    
    if global_momentum > 0:
        logger.info(f"🚀 Momentum Enabled: {global_momentum}, Nesterov: {use_nesterov}")
    

    client_velocities = {} 

    if loaded_record:
        model_dict = record["models"]
    else:
        if config.same_init:
            model = init_model(config, logger)
            model_dict = {model_id: copy.deepcopy(model) for model_id in user_ids}
        else:
            model_dict = {model_id: init_model(config, logger) for model_id in user_ids}


    def train_client(client_id, neighbors, model_dict, velocities_dict, record, config, dataset, verbose=False):
        global_kernel = None
        global_xs = None
        global_ys = None 
        target_ys = None 
        local_packages = []
        global_jac = None
        neighbor_logits_list = []


        original_client_weight = copy.deepcopy(model_dict[client_id].state_dict())
        old_neighbor_weights = load_and_deload_neighbor_weights(neighbors, model_dict, original_client_weight)


        base_lr = config.lr * np.exp(-config.lr_decay * record["epoch"])
        use_cyclic = getattr(config, 'use_cyclic_boost', False)

        if use_cyclic:

            if record["epoch"] == 20 or record["epoch"] == 25:
                lr = base_lr * 1.5
                if verbose: 
                    logger.info(f"⚡ Cyclic Boost Triggered (Round {record['epoch']}): LR {base_lr:.5f} -> {lr:.5f}")
            else:
                lr = base_lr
        else:
            lr = base_lr

        if config.verbose: logger.info("lr: {:.4f}".format(lr))


        for user_id in neighbors + [client_id]:
            model = model_dict[user_id]
            user_resource = assign_user_resource(config, user_id,
                                                 dataset["train_data"], dataset["user_with_data"])
            local_updater = LocalUpdater(config, user_resource)


            if config.gpu_intensive or config.jac_calc_intensive:
                local_updater.local_step(model)
            else:
                local_updater.local_step(model, device="cpu")


            with torch.no_grad():
                model.eval()
                logits = model(local_updater.xs)
                neighbor_logits_list.append(logits)


            if hasattr(config, 'use_distillation') and config.use_distillation:
                local_package, sample_indices = local_updater.uplink_transmit_distilled(
                    model.state_dict(), config
                )
            else:
                local_package = local_updater.uplink_transmit()
                sample_indices = torch.arange(local_updater.xs.shape[0])

            local_packages.append(local_package)

            sample_indices = sample_indices.to(local_updater.xs.device)
            sampled_xs = local_updater.xs[sample_indices]
            sampled_ys = local_updater.ys[sample_indices]

            if global_xs is None:
                global_xs = sampled_xs
                global_ys = sampled_ys
            else:
                global_xs = torch.vstack((global_xs, sampled_xs))
                global_ys = torch.vstack((global_ys, sampled_ys))

            torch.cuda.empty_cache()

        reload_neighbor_weights(neighbors, model_dict, old_neighbor_weights)
        model = model_dict[client_id]


        start_time = time.time()
        if config.gpu_intensive or config.ntk_intensive:
            global_jac = combine_local_jacobians(local_packages, device=config.device)
        else:
            global_jac = combine_local_jacobians(local_packages, device="cpu")

        del local_packages, local_package, local_updater
        global_kernel = empirical_kernel(global_jac)
        if verbose: logger.info("kernel computation time {:3f}".format(time.time() - start_time))


        if hasattr(config, 'use_distillation') and config.use_distillation:
            all_soft_logits = torch.vstack(neighbor_logits_list)
            
            epoch = record["epoch"]
            total_rounds = config.rounds
            warmup_rounds = getattr(config, 'warmup_rounds', 18) 
            

            if epoch <= warmup_rounds:
                current_alpha = 1.0 
            else:
                progress = (epoch - warmup_rounds) / (total_rounds - warmup_rounds)
                start_alpha = getattr(config, 'initial_alpha', 1.0)
                end_alpha = getattr(config, 'final_alpha', 0.75)
                current_alpha = end_alpha + 0.5 * (start_alpha - end_alpha) * (1 + math.cos(math.pi * progress))
            

            if epoch <= warmup_rounds:
                current_temp = 1.0
            else:
                start_temp = getattr(config, 'initial_temp', 1.0) 
                end_temp = getattr(config, 'final_temp', 1.5)
                
                temp_progress = (epoch - warmup_rounds) / (total_rounds - warmup_rounds)
                current_temp = start_temp + (end_temp - start_temp) * temp_progress
            
            current_temp = max(current_temp, 0.1)
            
            all_soft_probs = torch.softmax(all_soft_logits / current_temp, dim=1)
            target_ys = current_alpha * global_ys + (1 - current_alpha) * all_soft_probs
            
        else:
            target_ys = global_ys


        if config.gpu_intensive or config.deq_intensive:
            predictor = gradient_descent_ce(global_kernel, target_ys, lr)
            t = torch.arange(config.taus[-1] + 1, device=config.device)
        else:
            predictor = gradient_descent_ce(global_kernel.to("cpu"), target_ys.to("cpu"), lr)
            t = torch.arange(config.taus[-1] + 1, device="cpu")

        with torch.no_grad():
            fx_0 = model(global_xs)

        if config.gpu_intensive or config.deq_intensive:
            fx_train = predictor(t, fx_0)
        else:
            fx_train = predictor(t, fx_0.to("cpu"))

        init_state_dict = original_client_weight
        losses = np.zeros_like(taus, dtype=float)
        acc = np.zeros_like(taus, dtype=float)
        
        params_list = []
        current_seed = getattr(config, 'random_seed', 42)

        if verbose: logger.info("loss \tacc")
        for i, tau in enumerate(config.taus):
            weight_aggregator = WeightMod(init_state_dict)

            if config.gpu_intensive or config.deq_intensive:
                global_omegas = get_omegas(t[:tau + 1], lr, global_jac,
                                           target_ys, fx_train[:tau + 1], config.loss,
                                           model.state_dict(), seed=current_seed)
            else:
                global_omegas = get_omegas(t[:tau + 1], lr, global_jac,
                                           target_ys.to("cpu"), fx_train[:tau + 1], config.loss,
                                           model.state_dict(), seed=current_seed)

            weight_aggregator.add(global_omegas)
            aggregated_weight = weight_aggregator.state_dict()
            model.load_state_dict(aggregated_weight)
            
            output = model(global_xs)
            
            loss = loss_with_output(output, global_ys, config.loss)
            losses[i] = loss
            output = model(test_images)
            test_acc = accuracy_with_output(output, test_labels)
            acc[i] = test_acc
            if verbose: logger.info("{:.3f}\t{:.3f}".format(loss, test_acc))
            params_list.append(copy.deepcopy(aggregated_weight))


        idx = np.argmin(losses)
        best_candidate_params = params_list[idx]
        current_tau = taus[idx]
        current_acc = acc[idx]
        current_loss = losses[idx]

        if verbose: logger.info("current tau {:d}".format(current_tau))
        if verbose: logger.info("acc {:4f}".format(current_acc))
        if verbose: logger.info("loss {:.4f}".format(current_loss))



        final_params = best_candidate_params
        
        if global_momentum > 0:
            client_velocity = velocities_dict.get(client_id, None)
            


            final_params, new_velocity = apply_momentum_update(
                original_client_weight,
                best_candidate_params,
                client_velocity,
                global_momentum,
                use_nesterov
            )
            

            velocities_dict[client_id] = new_velocity

        model_dict[client_id].load_state_dict(original_client_weight)
        torch.cuda.empty_cache()
        

        return ((current_loss, current_acc, current_tau), final_params)

    def complete_train(user_ids, comm_rounds, model_dict, record, config, dataset, verbose=False):
        if record["epoch"] == 0:
            logger.info("\nLogging initial loss and acc")
            client_losses, client_accs, client_taus = [], [], []

            for client_id in user_ids:
                user_images = torch.from_numpy(
                    dataset["train_data"]["images"][dataset["user_with_data"][client_id]]).to(config.device)
                user_labels = torch.from_numpy(
                    dataset["train_data"]["labels"][dataset["user_with_data"][client_id]]).to(config.device)
                output_on_own_data = model_dict[client_id](user_images)
                output_on_test_set = model_dict[client_id](test_images)
                loss = loss_with_output(output_on_own_data, user_labels, config.loss)
                acc = accuracy_with_output(output_on_test_set, test_labels)
                client_losses.append(loss)
                client_accs.append(acc)
                client_taus.append(-1)
                if verbose: logger.info("client {:d} loss {:.4f} acc {:.4f} tau {:d}".format(client_id, loss, acc, -1))

            del user_images, user_labels, output_on_own_data, output_on_test_set
            record["loss"].append(client_losses)
            record["testing_accuracy"].append(client_accs)
            record["taus"].append(client_taus)

        for i in range(record["epoch"], comm_rounds):
            logger.info(f"Comm Round: {i}")
            client_losses, client_accs, client_taus = [], [], []

            if config.topology == "random":
                G = create_random_graph(config.users, config.p, config.graph_name)
            elif config.topology == "ring":
                G = create_random_ring_graph(config.users, config.graph_name)
            elif config.topology == "regular":
                G = create_regular_graph(config.users, config.d, config.graph_name)
                if config.verbose: logger.info(f"Creating regular graph with d={config.d}")
            else:
                raise ValueError("Invalid topology: {}".format(config.topology))

            new_avged_weights = {}
            for client_id in user_ids:
                neighbors = list(G.neighbors(client_id))
                new_avged_weights[client_id] = average_neighbor_weights(client_id, neighbors, model_dict)
            for client_id in user_ids:
                if verbose: logger.info(f"Loading new averaged weights for client {client_id}")
                model_dict[client_id].load_state_dict(new_avged_weights[client_id])
            del new_avged_weights

            new_evolved_weights = {}
            clients_trained = 0
            for client_id in user_ids:
                neighbors = list(G.neighbors(client_id))
                if verbose: logger.info(f"Num neighbors: {len(neighbors)}")
                

                (loss, acc, tau), best_params = train_client(client_id, neighbors, model_dict, client_velocities, record, config, dataset,
                                                             verbose=verbose)
                new_evolved_weights[client_id] = best_params
                client_losses.append(loss)
                client_accs.append(acc)
                client_taus.append(tau)
                if verbose: logger.info("client {:d} loss {:.4f} acc {:.4f} tau {:d}".format(client_id, loss, acc, tau))
                clients_trained += 1
                if clients_trained % 20 == 0 and verbose:
                    logger.info(f"Clients trained: {clients_trained}")

            for client_id in user_ids:
                if verbose: logger.info(f"Loading new evolved weights for client {client_id}")
                model_dict[client_id].load_state_dict(new_evolved_weights[client_id])
            del new_evolved_weights

            temp_global_model = init_model(config, logger)
            temp_global_model.load_state_dict(average_neighbor_weights(0, user_ids[1:], model_dict))
            global_output = temp_global_model(test_images)
            global_acc = accuracy_with_output(global_output, test_labels)

            logger.info(f"Avg client loss: {np.mean(client_losses)}")
            logger.info(f"Avg client acc: {np.mean(client_accs)}")
            logger.info(f"Aggregated model acc: {global_acc}")
            record["loss"].append(client_losses)
            record["testing_accuracy"].append(client_accs)
            record["taus"].append(client_taus)

            if 'aggregated_accs' in record:
                record['aggregated_accs'].append(global_acc)
            else:
                record['aggregated_accs'] = [global_acc]

            record["models"] = model_dict
            record["epoch"] += 1
            save_record(config, record)

    complete_train(user_ids, config.rounds, model_dict, record, config, dataset, verbose=config.verbose)


def main(config_file):
    config = load_config(config_file)
    seed = getattr(config, 'random_seed', 42)
    set_random_seed(seed)

    logger = init_logger(config)
    logger.info("Dataset path: {}".format(config.train_data_dir))
    logger.info(f"🌱 Random seed: {seed}")

    if hasattr(config, 'use_distillation') and config.use_distillation:
        logger.info("=" * 80)
        logger.info("SR-KD ENABLED (SP-NAD v6): Golden Middle")
        logger.info(f"Projection Dim: {getattr(config, 'projection_dim', 'Full')}")
        
        w_rds = getattr(config, 'warmup_rounds', 18)
        f_alpha = getattr(config, 'final_alpha', 0.75)
        f_temp = getattr(config, 'final_temp', 1.5)
        logger.info(f"Strategy: Warmup({w_rds} Rds) -> Alpha({f_alpha}) + Temp({f_temp})")
        logger.info("=" * 80)
        

    mom = getattr(config, 'global_momentum', 0.0)
    nest = getattr(config, 'use_nesterov', False)
    cyc = getattr(config, 'use_cyclic_boost', False)
    if mom > 0:
        logger.info(f"⚡ Momentum Active: {mom} | Nesterov: {nest} | Cyclic Boost: {cyc}")

    if config.record_path is not None:
        record = load_record(config.record_path)
        logger.info("Loaded record from {}".format(config.record_path))
        loaded_record = True
    else:
        model = init_model(config, logger)
        record = init_record(config, model)
        loaded_record = False

    if config.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    record["topology"] = config.topology

    start = time.time()
    train(config, logger, record, loaded_record=loaded_record)
    end = time.time()
    logger.info("{:.3f} mins has elapsed.".format((end - start) / 60))


if __name__ == "__main__":
    print("Activating")
    parser = argparse.ArgumentParser(description="Parse particular config file for federated learning trial")
    parser.add_argument('config_file', type=str, help="The path to the configuration file.")
    args = parser.parse_args()
    main(args.config_file)
