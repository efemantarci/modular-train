"""
Multi-Head Trainer for Multi-Target Models

This trainer is specifically designed for multi-head models that:
1. Predict multiple targets (positions, directions, distances, k-means, hit counts)
2. Use MultiHeadLoss which returns a dictionary of losses
3. Use MultiHeadTester which returns a dictionary of metrics

Usage:
    python src/modular_trainer_multihead.py --config-name multihead_kmeans_simple
"""

import torch
import torch.utils
import wandb
from tqdm import tqdm
import importlib
import pandas as pd
import torch.amp as amp
import hydra
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def instantiate_class(dict_config):
    # Loading a class from a string
    module_string = dict_config["class"]
    args = dict_config.get("args", {})
    module_path, class_name = module_string.rsplit(".", 1)
    module = importlib.import_module(module_path)
    class_ = getattr(module, class_name)
    if args:
        return class_(**args)
    return class_()

def xavier_init(model):
    # Xavier initialization for weights
    for m in model.modules():
        if isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0.0)

@hydra.main(config_path="../configs", config_name="multihead_kmeans_full.yaml", version_base=None)
def model_pipeline(cfg: DictConfig):
    downloaded_config = None
    start_epoch = 0
    wandb_config = OmegaConf.to_container(cfg, resolve=True)
    run_id = None
    checkpoint_path = None
    if hasattr(cfg, 'wandb_path'):
        checkpoint_path, start_epoch, downloaded_config, run_id = load_latest_checkpoint(cfg.wandb_path)

        if downloaded_config:
            downloaded_config = OmegaConf.create(downloaded_config)

            if cfg.get("resume", False):
                # If resuming, use all parameters from the wandb checkpoint
                wandb_config = OmegaConf.to_container(downloaded_config, resolve=True)
                # Update only the epochs to continue training from where we left off
                wandb_config["epochs"] = cfg["epochs"]
            else:
                # If not resuming but have wandb_path, selectively merge configs
                # Keep dataset and learning_rate from current config
                wandb_config = OmegaConf.to_container(downloaded_config, resolve=True)
                # Override with current config's dataset and learning rate
                wandb_config["train_dataset"] = OmegaConf.to_container(cfg["train_dataset"], resolve=True)
                wandb_config["test_dataset"] = OmegaConf.to_container(cfg["test_dataset"], resolve=True)
                wandb_config["learning_rate"] = cfg["learning_rate"]
                wandb_config["epochs"] = cfg["epochs"]

    # Initialize wandb run
    init_kwargs = {"project": cfg.project_name, "config": wandb_config}
    if run_id and cfg.get("resume", False):
        init_kwargs["id"] = run_id
        init_kwargs["resume"] = "must"  # 'must' ensures it errors if run doesn't exist

    with wandb.init(**init_kwargs):
        config = wandb.config
        config.device = device
        model, train_loader, val_loader, test_loader, criterion, optimizer, scheduler, scaler = make(config)
        print(model)

        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path)
            if checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])

                # Only load optimizer/scheduler state if resuming
                if cfg.get("resume", False):
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    scaler.load_state_dict(checkpoint['scaler_state_dict'])
                    print(f"Resuming training from epoch {start_epoch}")
                else:
                    print(f"Loading model weights from epoch {start_epoch}, but using new training settings")
            else:
                print("No checkpoint found. Starting training from scratch.")
                xavier_init(model)
        else:
            print("No existing wandb path. Starting from scratch")
            xavier_init(model)

        train(model, train_loader, val_loader, criterion, optimizer, scheduler, scaler, config, start_epoch)
        test(model, test_loader, config)

    return model

def make(config):
    # Make the data
    train, val = get_data(config.train_dataset)
    test = get_data(config.test_dataset, train=False)
    train_dataset = train.dataset
    if hasattr(train_dataset, "mean"):
        print("Found mean")
        test.mean = train_dataset.mean
        test.std = train_dataset.std
        print("Set the mean and std according to train")
    else:
        print("No mean found for dataset")
    if hasattr(train_dataset, "target_min"):
        test.target_min = train_dataset.target_min
        test.target_max = train_dataset.target_max
        test.target_range = train_dataset.target_range
        print("Set target normalization stats according to train")
    train_loader = make_loader(train, batch_size=config.batch_size)
    val_loader = make_loader(val, batch_size=config.batch_size)
    test_loader = make_loader(test, batch_size=config.batch_size)
    # Make the model
    model = instantiate_class(config.model)
    model.to(device)
    # Make the loss and optimizer
    criterion = instantiate_class(config.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    if config.get("lr_scheduler", "cosine") == "cosine":
        eta_min = config.get("eta_min", config.learning_rate * 0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.epochs,
            eta_min=eta_min
        )
    elif config.get("lr_scheduler") == "cosine_warm_restarts":
        T_0 = config.get("T_0", 50)
        T_mult = config.get("T_mult", 2)
        eta_min = config.get("eta_min", config.learning_rate * 0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min
        )
    elif config.get("lr_scheduler") == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            threshold=0.01
        )
    else:
        # Fall back to your original scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    scaler = amp.GradScaler()
    return model, train_loader, val_loader, test_loader, criterion, optimizer, scheduler, scaler

def get_data(dataset_config, train=True):
    dataset = instantiate_class(dataset_config)
    if not train:
        return dataset
    # For tiny datasets (<=10 samples), don't split - use all for training
    if len(dataset) <= 10:
        print(f"Tiny dataset detected ({len(dataset)} samples). Using all samples for training and validation.")
        return dataset, dataset  # Use same data for train and val to enable overfitting
    else:
        train_data, val_data = torch.utils.data.random_split(dataset, [int(0.9 * len(dataset)), len(dataset) - int(0.9 * len(dataset))])
    return train_data, val_data

def make_loader(dataset, batch_size):
    loader = DataLoader(dataset=dataset,
                        batch_size=batch_size,
                        shuffle=True,
                        num_workers=4,
                        pin_memory=True,
                        persistent_workers=True,
                        )
    return loader

def train(model, train_loader, val_loader, criterion, optimizer, scheduler, scaler, config, start_epoch):
    wandb.watch(model, log="all", log_freq=10)
    example_counter = start_epoch * len(train_loader.dataset)
    batch_counter = start_epoch * len(train_loader)  # Approximate batch counter
    best_val_loss = float('inf')  # Track best validation loss
    patience_counter = 0
    early_stopping_patience = config.get("early_stopping_patience", None)

    print("Epochs in this run: ", config.epochs)
    if early_stopping_patience:
        print(f"Early stopping enabled with patience: {early_stopping_patience}")

    for epoch in tqdm(range(start_epoch, start_epoch + config.epochs)):
        model.train()
        for data, targets in train_loader:
            loss = train_batch(data, targets, model, optimizer, criterion, scaler, config)
            example_counter += len(data)
            batch_counter += 1

            # Report metrics every 25th batch
            if ((batch_counter + 1) % 25) == 0:
                train_log(loss, example_counter, epoch)

        # Validate the model
        val_loss, averaged_metrics, log_dict, tester = validate(model, val_loader, config)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()

        # Log learning rate and metrics from tester
        current_lr = optimizer.param_groups[0]['lr']
        log_dict["epoch"] = epoch
        log_dict["learning_rate"] = current_lr
        wandb.log(log_dict)

        if hasattr(model, 'time_weights'):
            weights = model.time_weights.detach().cpu().numpy()

            # Create a line plot of all time weights
            fig = plt.figure(figsize=(10, 6))
            plt.plot(range(len(weights)), weights)
            plt.xlabel('Time Bin')
            plt.xticks(range(len(weights)))
            plt.grid()
            plt.ylabel('Weight Value')
            plt.title(f'Time Weights at Epoch {epoch}')
            wandb.log({"time_weights_plot": wandb.Image(fig), "epoch": epoch})
            plt.close(fig)

        # Check for best checkpoint every epoch
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"New best validation loss: {val_loss:.4f}. Saving best checkpoint.")
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'loss': loss,
                'val_loss': val_loss,
            }
            best_checkpoint_path = "ckpt_best.pth"
            torch.save(checkpoint, best_checkpoint_path)
            wandb.save(best_checkpoint_path)
        else:
            patience_counter += 1
            if early_stopping_patience and patience_counter >= early_stopping_patience:
                print(f"Early stopping triggered after {patience_counter} epochs without improvement")
                break

        # Save checkpoint periodically
        if (epoch + 1) % config.checkpoint_frequency == 0:
           save_checkpoint(
               model, optimizer, scheduler, scaler, epoch, loss,
               val_loss=val_loss, best_val_loss=best_val_loss
           )

    # Save final checkpoint
    save_checkpoint(
        model, optimizer, scheduler, scaler, epoch, loss,
        val_loss=val_loss, best_val_loss=best_val_loss
    )

def validate(model, val_loader, config):
    """
    Validate multi-head model and return metrics.

    Returns:
        tuple: (val_loss, metrics_dict, log_dict, tester)
            - val_loss: Average validation loss
            - metrics_dict: Dictionary of averaged metrics
            - log_dict: Dictionary ready for wandb.log()
            - tester: The tester instance
    """
    model.eval()
    tester = instantiate_class(config.tester)
    tester.set_criterion(instantiate_class(config.loss))
    val_loss = 0.0

    # Initialize accumulators for dictionary metrics
    metric_accumulators = {}

    with torch.no_grad():
        for data, targets in val_loader:
            data = data.to(device)
            if isinstance(targets, dict):
                targets = {k: v.to(device) for k, v in targets.items()}
            else:
                targets = targets.to(device)
            outputs = model(data)
            outputs = outputs.detach() if not isinstance(outputs, dict) else {k: v.detach() for k, v in outputs.items()}
            batch_result = tester.calculate_batch_metrics(outputs, targets)

            # Extract loss and metrics
            batch_loss = batch_result[0]
            metric_tuple = batch_result[1]
            val_loss += batch_loss.item() if isinstance(batch_loss, torch.Tensor) else batch_loss

            # MultiHeadTester returns dictionary of metrics
            if isinstance(metric_tuple, dict):
                for key, value in metric_tuple.items():
                    if key not in metric_accumulators:
                        # Initialize accumulator based on value type
                        if isinstance(value, list):
                            metric_accumulators[key] = [0.0] * len(value)
                        else:
                            metric_accumulators[key] = 0.0

                    # Accumulate the value
                    if isinstance(value, list):
                        for idx, val in enumerate(value):
                            metric_accumulators[key][idx] += val
                    else:
                        metric_accumulators[key] += value

    # Average the metrics
    num_batches = len(val_loader)
    averaged_metrics = {}

    for k, v in metric_accumulators.items():
        if isinstance(v, list):
            averaged_metrics[k] = [val / num_batches for val in v]
        else:
            averaged_metrics[k] = v / num_batches

    avg_val_loss = val_loss / num_batches

    # Use tester's get_log_dict() to get properly formatted metrics for wandb
    if hasattr(tester, 'get_log_dict'):
        # MultiHeadTester.get_log_dict expects (val_loss, metrics, mape, mape_per_tx)
        mape = averaged_metrics.get("pos_mape")
        mape_per_tx = None  # Could be added if needed
        log_dict = tester.get_log_dict(avg_val_loss, averaged_metrics, mape=mape, mape_per_tx=mape_per_tx)
    else:
        # Fallback: just log val_loss and all metrics
        log_dict = {"val_loss": avg_val_loss}
        log_dict.update(averaged_metrics)

    return avg_val_loss, averaged_metrics, log_dict, tester


def train_batch(data, targets, model, optimizer, criterion, scaler, config):
    """
    Train on a single batch.

    Handles multi-head models where:
    - criterion returns a dictionary with 'total' key
    - model outputs dictionary of predictions
    - targets is dictionary of targets
    """
    # Move data to device
    data = data.to(device)

    # Move targets to device (handle both dict and tensor)
    if isinstance(targets, dict):
        targets = {k: v.to(device) for k, v in targets.items()}
    else:
        targets = targets.to(device)

    # Check input data for NaN/Inf
    if torch.isnan(data).any() or torch.isinf(data).any():
        print("Warning: NaN/Inf detected in input data")
        return torch.tensor(0.0, device=device, requires_grad=True)

    # For multi-target datasets, targets is a dict - check each target
    if isinstance(targets, dict):
        for target_name, target_value in targets.items():
            if torch.isnan(target_value).any() or torch.isinf(target_value).any():
                print(f"Warning: NaN/Inf detected in target '{target_name}'")
                return torch.tensor(0.0, device=device, requires_grad=True)
    elif torch.isnan(targets).any() or torch.isinf(targets).any():
        print("Warning: NaN/Inf detected in targets")
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Forward pass
    outputs = model(data)
    loss_result = criterion(outputs, targets)

    # Handle multi-head losses (returns dict with 'total' key)
    if isinstance(loss_result, dict):
        loss = loss_result['total']
        # Optionally log individual head losses
        if wandb.run is not None:
            head_losses = {f"train_{k}_loss": v.item() for k, v in loss_result.items() if k != 'total'}
            if head_losses:
                wandb.log(head_losses)
    else:
        loss = loss_result

    if torch.isnan(loss) or torch.isinf(loss):
        print(f"Warning: Invalid loss detected: {loss}")
        print(f"Outputs keys: {outputs.keys() if isinstance(outputs, dict) else 'not a dict'}")
        print(f"Targets keys: {targets.keys() if isinstance(targets, dict) else 'not a dict'}")
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    # Gradient clipping
    grad_norm = config.get("gradient_clip_norm", 1.0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_norm)
    optimizer.step()

    return loss

def train_log(loss, example_counter, epoch):
    wandb.log({"epoch": epoch, "loss": loss}, step=example_counter)
    print(f"Loss after {str(example_counter).zfill(5)} examples: {loss:.3f}")

def save_results(results, filename):
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    wandb.save(filename)

def test(model, test_loader, config):
    """Test multi-head model and save detailed results."""
    model.eval()
    tester = instantiate_class(config.tester)
    tester.set_criterion(instantiate_class(config.loss))
    total_loss = 0
    metric_accumulators = {}
    results = []
    example_input = None

    # Run the model on test examples
    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            if isinstance(targets, dict):
                targets = {k: v.to(device) for k, v in targets.items()}
            else:
                targets = targets.to(device)
            outputs = model(data)
            if example_input is None:
                example_input = data
            batch_result = tester.calculate_batch_metrics(outputs, targets)

            # Extract loss and metrics
            batch_loss = batch_result[0]
            metric_tuple = batch_result[1]
            batch_results = batch_result[2] if len(batch_result) > 2 else []

            # Handle the loss value
            loss_value = batch_loss.item() if isinstance(batch_loss, torch.Tensor) else batch_loss
            total_loss += loss_value

            # Accumulate metrics (dictionary from MultiHeadTester)
            if isinstance(metric_tuple, dict):
                for key, value in metric_tuple.items():
                    if key not in metric_accumulators:
                        metric_accumulators[key] = 0.0
                    metric_accumulators[key] += value

            results.extend(batch_results)

    # Average metrics
    num_batches = len(test_loader)
    averaged_test_metrics = {k: v / num_batches for k, v in metric_accumulators.items()}
    averaged_test_metrics["test_loss"] = total_loss / num_batches

    save_results(results, "test_results.csv")

    # Save the model in ONNX format
    try:
        torch.onnx.export(model, example_input, "model.onnx")
        wandb.save("model.onnx")
    except Exception as e:
        print(f"Could not export ONNX model: {e}")

    # Log test metrics (rename keys to have 'test_' prefix)
    test_log_dict = {f"test_{k}" if not k.startswith("test_") else k: v
                     for k, v in averaged_test_metrics.items()}
    wandb.log(test_log_dict)

    print("\n=== Test Results ===")
    for k, v in averaged_test_metrics.items():
        print(f"{k}: {v:.4f}")

def load_latest_checkpoint(wandb_path):
    if "https://wandb.ai/" in wandb_path:
        wandb_path = wandb_path.replace("https://wandb.ai/", "")
    if "/files" in wandb_path:
        wandb_path = wandb_path.replace("/files", "")
    if "/runs" in wandb_path:
        wandb_path = wandb_path.replace("/runs", "")
    if "/overview" in wandb_path:
        wandb_path = wandb_path.replace("/overview", "")

    api = wandb.Api()
    try:
        run = api.run(wandb_path)
        config = run.config
        print(f"Downloading checkpoint from run: {run.name}")

        # Get all files from the run
        files = run.files()
        checkpoint_files = [f for f in files if f.name.endswith('.pth')]

        if not checkpoint_files:
            print("No checkpoint files found in the run.")
            return None, 0, None, run.id

        # Sort by file name to get the latest (assuming naming convention has epoch number)
        latest_file = sorted(checkpoint_files, key=lambda x: x.name, reverse=True)[0]
        print(f"Downloading checkpoint: {latest_file.name}")

        # Download the file
        checkpoint_path = latest_file.download(replace=True).name

        # Load checkpoint to get epoch number
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        start_epoch = checkpoint.get('epoch', 0) + 1  # Resume from next epoch

        return checkpoint_path, start_epoch, config, run.id

    except Exception as e:
        print(f"Error loading checkpoint from wandb: {e}")
        return None, 0, None, None

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, loss, val_loss=None, best_val_loss=None):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'loss': loss,
    }
    if val_loss is not None:
        checkpoint['val_loss'] = val_loss
    if best_val_loss is not None:
        checkpoint['best_val_loss'] = best_val_loss

    checkpoint_path = f"ckpt_{epoch}.pth"
    torch.save(checkpoint, checkpoint_path)
    wandb.save(checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")

if __name__ == "__main__":
    model_pipeline()
