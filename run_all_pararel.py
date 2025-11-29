import multiprocessing as mp
import torch
from utils.experimental_settings import generate_configs
from utils.parallel_worker import experiment_worker

LOG_DIR = "logs"
MODEL_DIR = "saved_models"

def main():
    configs = list(generate_configs())

    num_gpus = torch.cuda.device_count()
    print(f"Detected {num_gpus} GPUs")

    processes = []

    for exp_id, config in enumerate(configs):
        gpu_id = exp_id % num_gpus  # round-robin GPU assignment

        p = mp.Process(
            target=experiment_worker,
            args=(exp_id, config, gpu_id, LOG_DIR, MODEL_DIR),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
