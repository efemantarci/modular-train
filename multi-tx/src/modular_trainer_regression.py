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
import copy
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

def use_amp(config):
    """Mixed precision on CUDA unless the config sets amp: false."""
    return device.type == "cuda" and bool(config.get("amp", True))

def xavier_init(model):
    # Xavier initialization for weights
    for m in model.modules():
        if isinstance(m, torch.nn.Conv1d) or isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0.0)

@hydra.main(config_path="../configs", config_name="dummy.yaml",version_base=None)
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
        # Evaluate the best-validation checkpoint, not the last epoch
        if os.path.exists("ckpt_best.pth"):
            best = torch.load("ckpt_best.pth", map_location=device)
            model.load_state_dict(best["model_state_dict"])
            print(f"Testing best checkpoint from epoch {best.get('epoch')} (val_loss={best.get('val_loss')})")
        test(model, test_loader, config)

    return model

def make(config):
    # Make the data
    train, val = get_data(config.train_dataset)
    test = get_data(config.test_dataset,train=False)
    train_dataset = train.dataset
    if hasattr(train_dataset,"mean"):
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
    num_workers = config.get("num_workers", 4)
    train_loader = make_loader(train, batch_size=config.batch_size, shuffle=True, num_workers=num_workers)
    val_loader = make_loader(val, batch_size=config.batch_size, shuffle=False, num_workers=num_workers)
    test_loader = make_loader(test, batch_size=config.batch_size, shuffle=False, num_workers=num_workers)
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
    scaler = amp.GradScaler("cuda", enabled=use_amp(config))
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
        # Fixed seed: the split must be the same when a run is resumed, otherwise
        # validation samples leak into training across resumes.
        generator = torch.Generator().manual_seed(int(dataset_config.get("split_seed", 42)))
        n_train = int(0.9 * len(dataset))
        train_data, val_data = torch.utils.data.random_split(
            dataset, [n_train, len(dataset) - n_train], generator=generator)
        # Validation must not be augmented: use an augmentation-free copy of the
        # dataset with the same indices.
        if getattr(dataset, "augment", False):
            val_dataset = copy.copy(dataset)
            val_dataset.augment = False
            val_data = torch.utils.data.Subset(val_dataset, val_data.indices)
    return train_data, val_data

def make_loader(dataset, batch_size, shuffle=True, num_workers=4):
    loader = DataLoader(dataset=dataset,
                        batch_size=batch_size, 
                        shuffle=shuffle,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=num_workers > 0,
                        )
    return loader
    
def train(model, train_loader, val_loader, criterion, optimizer, scheduler, scaler, config, start_epoch):
    # Parameter+gradient histograms every 10 steps are costly; configurable now.
    watch_log = config.get("wandb_watch", "all")
    if watch_log:
        wandb.watch(model, criterion, log=watch_log, log_freq=config.get("wandb_watch_freq", 100))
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
    Validate model and return metrics.

    Returns:
        tuple: (val_loss, metrics_dict, tester)
            - val_loss: Average validation loss
            - metrics_dict: Dictionary of metrics ready for wandb.log()
            - tester: The tester instance (for detailed result extraction if needed)
    """
    model.eval()
    tester = instantiate_class(config.tester)
    tester.set_criterion(instantiate_class(config.loss))
    val_loss = 0.0

    # Initialize accumulators - different testers return different metrics
    metric_accumulators = {}

    with torch.no_grad():
        for data, targets in val_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            outputs = outputs.detach()
            batch_result = tester.calculate_batch_metrics(outputs, targets)

            # Handle different tester types that return different number of metrics
            # Some testers return: (loss, metrics_tuple, batch_results)
            # Others return: (loss, metrics_tuple, batch_results, mape_dict, confidence_accuracy)
            batch_loss = batch_result[0]
            metric_tuple = batch_result[1]
            val_loss += batch_loss.item() if isinstance(batch_loss, torch.Tensor) else batch_loss

            # Accumulate metrics based on what the tester returns
            if isinstance(metric_tuple, tuple) and len(metric_tuple) == 2:
                # Standard HEALPix testers: (euclidean_mse, amortized_mse)
                euclidean_mse, amortized_mse = metric_tuple
                if "euclidean_mse" not in metric_accumulators:
                    metric_accumulators["euclidean_mse"] = 0.0
                    metric_accumulators["amortized_mse"] = 0.0
                metric_accumulators["euclidean_mse"] += euclidean_mse
                metric_accumulators["amortized_mse"] += amortized_mse

            elif isinstance(metric_tuple, tuple) and len(metric_tuple) == 3:
                # Center-distance tester: (angular_error, distance_error, position_error)
                angular_error, distance_error, position_error = metric_tuple
                if "angular_error_deg" not in metric_accumulators:
                    metric_accumulators["angular_error_deg"] = 0.0
                    metric_accumulators["distance_error"] = 0.0
                    metric_accumulators["position_error"] = 0.0
                metric_accumulators["angular_error_deg"] += angular_error
                metric_accumulators["distance_error"] += distance_error
                metric_accumulators["position_error"] += position_error

            # Also accumulate MAPE and confidence metrics if present
            # For DynamicTransmitterTesterWithConfidence: batch_result[3] is mape_dict, batch_result[4] is confidence_accuracy
            if len(batch_result) > 3:
                extra_data = batch_result[3]
                confidence_accuracy = batch_result[4] if len(batch_result) > 4 else None

                # Handle MAPE dict (from DynamicTransmitterTesterWithConfidence)
                if isinstance(extra_data, dict) and "overall" in extra_data:
                    if "mape_overall" not in metric_accumulators:
                        metric_accumulators["mape_overall"] = 0.0
                    metric_accumulators["mape_overall"] += extra_data["overall"]

                    if "per_tx" in extra_data:
                        if "mape_per_tx" not in metric_accumulators:
                            metric_accumulators["mape_per_tx"] = [0.0] * len(extra_data["per_tx"])
                        for idx, mape_val in enumerate(extra_data["per_tx"]):
                            metric_accumulators["mape_per_tx"][idx] += mape_val

                    if "by_count" in extra_data:
                        if "mape_by_count" not in metric_accumulators:
                            metric_accumulators["mape_by_count"] = {}
                        for tx_count, mape_val in extra_data["by_count"].items():
                            if tx_count not in metric_accumulators["mape_by_count"]:
                                metric_accumulators["mape_by_count"][tx_count] = 0.0
                            metric_accumulators["mape_by_count"][tx_count] += mape_val

                # Handle confidence accuracy (scalar) or mape_per_tx (list)
                if confidence_accuracy is not None:
                    if isinstance(confidence_accuracy, list):
                        # This is mape_per_tx from HEALPixTesterWithIndexes
                        if "mape_per_tx" not in metric_accumulators:
                            metric_accumulators["mape_per_tx"] = [0.0] * len(confidence_accuracy)
                        for idx, mape_val in enumerate(confidence_accuracy):
                            metric_accumulators["mape_per_tx"][idx] += mape_val
                    else:
                        # This is confidence_accuracy from DynamicTransmitterTesterWithConfidence
                        if "confidence_accuracy" not in metric_accumulators:
                            metric_accumulators["confidence_accuracy"] = 0.0
                        metric_accumulators["confidence_accuracy"] += confidence_accuracy

                # Handle MAPE scalar (from other testers). This used to be an
                # `elif` of the confidence block above, so it never ran for
                # testers that also return a per-tx list.
                if extra_data is not None and not isinstance(extra_data, (dict, list)):
                    if "mape" not in metric_accumulators:
                        metric_accumulators["mape"] = 0.0
                    metric_accumulators["mape"] += extra_data

    # Average the metrics
    num_batches = len(val_loader)
    averaged_metrics = {}

    # Handle regular metrics (simple division)
    for k, v in metric_accumulators.items():
        if k == "mape_by_count":
            # mape_by_count is a dict, average each value
            averaged_metrics[k] = {tx_count: mape / num_batches for tx_count, mape in v.items()}
        elif k == "mape_per_tx":
            # mape_per_tx is a list, average each value
            averaged_metrics[k] = [mape / num_batches for mape in v]
        else:
            averaged_metrics[k] = v / num_batches

    avg_val_loss = val_loss / num_batches

    # Use tester's get_log_dict() to get properly formatted metrics for wandb
    if hasattr(tester, 'get_log_dict'):
        if "amortized_mse" in averaged_metrics:
            # Standard HEALPix tester - check tester type to determine argument format
            import inspect
            sig = inspect.signature(tester.get_log_dict)

            if "mape_dict" in sig.parameters:
                # New-style DynamicTransmitterTesterWithConfidence
                mape_dict = None
                if "mape_overall" in averaged_metrics or "mape_per_tx" in averaged_metrics or "mape_by_count" in averaged_metrics:
                    mape_dict = {
                        "overall": averaged_metrics.get("mape_overall"),
                        "per_tx": averaged_metrics.get("mape_per_tx"),
                        "by_count": averaged_metrics.get("mape_by_count")
                    }
                confidence_accuracy = averaged_metrics.get("confidence_accuracy")

                log_dict = tester.get_log_dict(
                    avg_val_loss,
                    averaged_metrics["euclidean_mse"],
                    averaged_metrics["amortized_mse"],
                    mape_dict=mape_dict,
                    confidence_accuracy=confidence_accuracy
                )
            else:
                # Old-style HEALPixTesterWithIndexes (mape scalar, mape_per_tx list)
                mape = averaged_metrics.get("mape_overall") if "mape_overall" in averaged_metrics else averaged_metrics.get("mape")
                mape_per_tx = averaged_metrics.get("mape_per_tx")

                log_dict = tester.get_log_dict(
                    avg_val_loss,
                    averaged_metrics["euclidean_mse"],
                    averaged_metrics["amortized_mse"],
                    mape=mape,
                    mape_per_tx=mape_per_tx
                )
        elif "position_error" in averaged_metrics:
            # Center-distance tester - similar handling
            import inspect
            sig = inspect.signature(tester.get_log_dict)

            if "mape_dict" in sig.parameters:
                # New-style with mape_dict
                mape_dict = None
                if "mape_overall" in averaged_metrics or "mape_per_tx" in averaged_metrics:
                    mape_dict = {
                        "overall": averaged_metrics.get("mape_overall"),
                        "per_tx": averaged_metrics.get("mape_per_tx"),
                    }
                confidence_accuracy = averaged_metrics.get("confidence_accuracy")

                log_dict = tester.get_log_dict(
                    avg_val_loss,
                    averaged_metrics["angular_error_deg"],
                    averaged_metrics["distance_error"],
                    averaged_metrics["position_error"],
                    mape_dict=mape_dict,
                    confidence_accuracy=confidence_accuracy
                )
            else:
                # Old-style
                mape = averaged_metrics.get("mape_overall") if "mape_overall" in averaged_metrics else averaged_metrics.get("mape")
                mape_per_tx = averaged_metrics.get("mape_per_tx")

                log_dict = tester.get_log_dict(
                    avg_val_loss,
                    averaged_metrics["angular_error_deg"],
                    averaged_metrics["distance_error"],
                    averaged_metrics["position_error"],
                    mape=mape,
                    mape_per_tx=mape_per_tx
                )
        else:
            # Fallback: just log val_loss
            log_dict = {"val_loss": avg_val_loss}
            # Add any other metrics that were accumulated
            for k, v in averaged_metrics.items():
                if k not in log_dict:
                    log_dict[k] = v
    else:
        # For testers without get_log_dict, fallback to basic logging
        log_dict = {"val_loss": avg_val_loss}
        log_dict.update(averaged_metrics)

    return avg_val_loss, averaged_metrics, log_dict, tester


def train_batch(data, targets, model, optimizer, criterion, scaler, config):
    data = data.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    # One forward pass. The old version ran the model twice per batch (once
    # under autocast, result discarded, then again in fp32) and never used the
    # GradScaler, so it paid for both passes and got no mixed precision.
    with amp.autocast(device.type, enabled=use_amp(config)):
        outputs = model(data)
    # Loss in fp32 for stability
    loss = criterion(outputs.float(), targets.float())
    if not torch.isfinite(loss):
        print(f"Warning: Invalid loss detected: {loss}")
        return loss.detach()

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    # Unscale before clipping so the clip threshold is in real gradient units
    scaler.unscale_(optimizer)
    grad_norm = config.get("gradient_clip_norm", 1.0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_norm)
    scaler.step(optimizer)
    scaler.update()

    return loss.detach()

def train_log(loss, example_counter, epoch):
    wandb.log({"epoch": epoch, "loss": loss}, step=example_counter)
    print(f"Loss after {str(example_counter).zfill(5)} examples: {loss:.3f}")

def save_results(results, filename):
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    wandb.save(filename)

def test(model, test_loader, config):
    model.eval()
    tester = instantiate_class(config.tester)
    tester.set_criterion(instantiate_class(config.loss))
    total_loss = 0
    total_euclidean_mse = 0
    total_amortized_mse = 0
    results = []
    example_input = None
    # Run the model on some test examples
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            if example_input is None:
                example_input = data
            batch_result = tester.calculate_batch_metrics(outputs, targets)

            # Handle different tester return formats (3 or 5 values)
            batch_loss = batch_result[0]
            metric_tuple = batch_result[1]
            batch_results = batch_result[2] if len(batch_result) > 2 else []

            # Unpack metric tuple
            batch_euclidean_mse, batch_amortized_mse = metric_tuple

            # Handle the loss value (could be tensor or float)
            loss_value = batch_loss.item() if isinstance(batch_loss, torch.Tensor) else batch_loss

            total_loss += loss_value
            total_euclidean_mse += batch_euclidean_mse
            total_amortized_mse += batch_amortized_mse
            results.extend(batch_results)
    save_results(results, "test_results.csv")
    # Save the model in ONNX format because it's cool
    torch.onnx.export(model, example_input, "model.onnx")
    wandb.save("model.onnx")
    wandb.log({"test_loss": total_loss / len(test_loader), "test_euclidean_mse": total_euclidean_mse / len(test_loader), "test_amortized_mse": total_amortized_mse / len(test_loader)})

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
    run = api.run(wandb_path)
    files = run.files()
    
    # First try to find best checkpoint
    best_checkpoint = next((f for f in files if f.name == "ckpt_best.pth"), None)
    if best_checkpoint:
        best_checkpoint.download(replace=True)
        # Load to get epoch
        checkpoint_data = torch.load(best_checkpoint.name)
        epoch = checkpoint_data.get('epoch', 0)
        print(f"Best checkpoint found at epoch {epoch} with val_loss: {checkpoint_data.get('val_loss', 'N/A')}")
        run_id = wandb_path.split('/')[-1]
        config = run.config
        return best_checkpoint.name, epoch, config, run_id
    
    # Fall back to latest epoch checkpoint
    checkpoints = [f for f in files if f.name.startswith("ckpt_epoch_")]
    if not checkpoints:
        return None, 0, None, None
    
    # Sort the checkpoints number before .pth
    checkpoints.sort(key=lambda x: int(x.name.split("_")[-1].split(".")[0]))
    # Download the latest checkpoint
    latest_checkpoint = checkpoints[-1]
    latest_checkpoint.download(replace=True)
    epoch = int(latest_checkpoint.name.split("_")[-1].split(".")[0])
    run_id = wandb_path.split('/')[-1]
    print("Last checkpoint found at epoch", epoch)
    # Get config from the run
    config = run.config
    return latest_checkpoint.name, epoch, config, run_id 

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, loss, val_loss=None, best_val_loss=float('inf')):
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

    # Save periodic checkpoint
    checkpoint_path = f"ckpt_epoch_{epoch+1}.pth"
    torch.save(checkpoint, checkpoint_path)
    wandb.save(checkpoint_path)

if __name__ == "__main__":
    # I am calling this because torch warns me about it
    torch.multiprocessing.set_start_method('spawn')
    model = model_pipeline()