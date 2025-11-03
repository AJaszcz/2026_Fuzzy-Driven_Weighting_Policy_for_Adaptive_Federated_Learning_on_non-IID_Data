import os
import torch
from run_experiment import run_experiment
from utils.logging import log_to_file
from utils.config import Config

def experiment_worker(exp_id, config:Config, gpu_id, log_dir, model_dir):
    # ---- bind GPU ----
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    #2306900  
    config.DEVICE = "cuda:1"
    # config.DEVICE = f"cuda:{gpu_id}"

    exp_name = f"exp_{exp_id}_{config.short_description()}"
    log_path = os.path.join(log_dir, f"{exp_name}.log")
    model_path = os.path.join(model_dir, f"{exp_name}.pt")

    with log_to_file(log_path):
        print(f"Running {exp_name} on GPU {gpu_id}")
        print(f"Full config:\n{config.to_string()}")
        model = run_experiment(config)

        torch.save(
            {
                "model_state": model.state_dict(),
                "config": config.to_dict(),
            },
            model_path,
        )
