import torch
import torch.utils
import wandb
import importlib
import pandas as pd
import hydra
from omegaconf import DictConfig, OmegaConf
from omegaconf.omegaconf import open_dict
from tqdm import tqdm
import os
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def instantiate_class(dict_config):
    module_string = dict_config["class"]
    args = dict_config.get("args", {})
    module_path, class_name = module_string.rsplit(".", 1)
    module = importlib.import_module(module_path)
    class_ = getattr(module, class_name)
    if args:
        return class_(**args)
    return class_()

@hydra.main(config_path="../configs", config_name="test_multihead", version_base=None)
def test_pipeline(cfg: DictConfig):
    
    # 1. Download & Merge Config from WandB
    if not hasattr(cfg, "wandb_path"):
        raise ValueError("wandb_path must be provided in config")
        
    checkpoint_name, downloaded_config = download_model(cfg.wandb_path)
    
    # Merge downloaded config into current config (preserving test dataset settings)
    # We want the MODEL architecture from training, but the DATASET from testing
    merged_cfg = OmegaConf.create(downloaded_config)
    
    # Override dataset and tester with local config
    merged_cfg.test_dataset = cfg.test_dataset
    merged_cfg.tester = cfg.tester
    merged_cfg.batch_size = cfg.batch_size
    merged_cfg.test_name = cfg.test_name
    
    # Add model path
    with open_dict(merged_cfg):
        merged_cfg.model_path = checkpoint_name

    # Initialize WandB for logging test results
    wandb_config = OmegaConf.to_container(merged_cfg, resolve=True)
    with wandb.init(project=cfg.project_name, config=wandb_config, job_type="test"):
        config = wandb.config
        
        # 2. Setup Data and Model
        model, test_loader = make_test_setup(merged_cfg)
        
        # 3. Load Weights
        print(f"Loading weights from {merged_cfg.model_path}")
        checkpoint = torch.load(merged_cfg.model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Model loaded successfully")
        
        # 4. Run Test
        test_model(model, test_loader, merged_cfg)

def make_test_setup(config):
    # Instantiate Dataset
    print(f"Loading Test Data: {config.test_dataset['class']}")
    test_dataset = instantiate_class(config.test_dataset)
    
    # Handle Normalization
    # We must load mean/std/target_min/etc from the training dataset
    # just like we do in the regression tester and trainer.
    if hasattr(config, "train_dataset"):
        try:
            print("Instantiating train dataset to copy normalization stats...")
            train_dataset_config = config.train_dataset
            # Ensure we don't try to load the full dataset if we just need metadata,
            # but usually we have to instantiate it. 
            # If the dataset class is heavy, this might be slow, but it's necessary.
            train_obj = instantiate_class(train_dataset_config)
            # Handle if get_data returned (train, val) tuple or just dataset
            if isinstance(train_obj, tuple):
                 train_dataset = train_obj[0].dataset if hasattr(train_obj[0], 'dataset') else train_obj[0]
            else:
                 train_dataset = train_obj

            if hasattr(train_dataset, "mean"):
                print("Found mean in train dataset, copying to test dataset")
                test_dataset.mean = train_dataset.mean
                test_dataset.std = train_dataset.std
            
            if hasattr(train_dataset, "target_min"):
                print("Found target_min in train dataset, copying to test dataset")
                test_dataset.target_min = train_dataset.target_min
                test_dataset.target_max = train_dataset.target_max
                test_dataset.target_range = train_dataset.target_range
                
        except Exception as e:
            print(f"Warning: Failed to load training dataset for normalization stats: {e}")
            print("Using default normalization (if any) from test dataset.")
    else:
        print("Warning: No train_dataset config found. Cannot copy normalization stats.")

    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=4
    )

    # Instantiate Model
    model = instantiate_class(config.model)
    model.to(device)
    model.eval()
    
    return model, test_loader

def test_model(model, test_loader, config):
    tester = instantiate_class(config.tester)
    
    # If loss is needed for metrics
    if hasattr(config, 'loss'):
        tester.set_criterion(instantiate_class(config.loss))

    results = []
    accumulated_metrics = {}
    total_samples = 0
    total_loss = 0.0

    print("Starting evaluation...")
    with torch.no_grad():
        for batch_idx, (data, targets) in tqdm(enumerate(test_loader)):
            data = data.to(device)
            if isinstance(targets, dict):
                targets = {k: v.to(device) for k, v in targets.items()}
            else:
                targets = targets.to(device)

            outputs = model(data)
            
            # Generate indices for this batch
            batch_size = data.size(0)
            start_idx = batch_idx * config.batch_size
            indices = range(start_idx, start_idx + batch_size)

            # Calculate metrics using MultiHeadTester
            # It returns: (loss, metrics_dict, batch_results_list, ...)
            batch_loss, batch_metrics, batch_res_list, _, _ = tester.calculate_batch_metrics(
                outputs, targets, indices=indices
            )
            
            # Aggregate Loss
            if batch_loss is not None:
                total_loss += batch_loss * batch_size

            # Aggregate Metrics
            for key, value in batch_metrics.items():
                if key not in accumulated_metrics:
                    accumulated_metrics[key] = 0.0
                accumulated_metrics[key] += value * batch_size
            
            results.extend(batch_res_list)
            total_samples += batch_size

    # Average metrics over total samples
    avg_metrics = {k: v / total_samples for k, v in accumulated_metrics.items()}
    avg_loss = total_loss / total_samples
    
    avg_metrics['test_loss'] = avg_loss

    # Save detailed CSV results
    filename = f"results_{config.test_name}.csv"
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    wandb.save(filename)
    print(f"Detailed results saved to {filename}")

    # Log summary to WandB
    wandb.log(avg_metrics)
    
    print("\n=== Test Summary ===")
    for k, v in avg_metrics.items():
        print(f"{k}: {v:.4f}")

def download_model(wandb_path):
    # Clean up path
    for prefix in ["https://wandb.ai/", "/files", "/runs", "/overview"]:
        wandb_path = wandb_path.replace(prefix, "")
    
    api = wandb.Api()
    try:
        run = api.run(wandb_path)
    except Exception as e:
        raise ValueError(f"Error accessing wandb run: {e}")
        
    files = run.files()
    config = run.config
    
    # Look for 'best' checkpoint first, then fallback to latest epoch
    checkpoints = [f for f in files if f.name.endswith('.pth')]
    best_ckpt = next((f for f in checkpoints if "best" in f.name), None)
    
    if best_ckpt:
        target_file = best_ckpt
    else:
        # Sort by epoch number (assuming ckpt_X.pth format)
        try:
            target_file = sorted(checkpoints, key=lambda x: int(x.name.split('_')[-1].split('.')[0]))[-1]
        except:
             target_file = checkpoints[-1] # Fallback if naming is weird

    print(f"Downloading checkpoint: {target_file.name}")
    target_file.download(replace=True)
    return target_file.name, config

if __name__ == "__main__":
    test_pipeline()