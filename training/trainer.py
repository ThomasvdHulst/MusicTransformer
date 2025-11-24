"""
Trainer class for Music Transformer.

Implements the training loop, validation, checkpointing and sample generation.
"""

# Import used libraries
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from typing import Dict
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import wandb
except ImportError:
    wandb = None

from config import TrainingConfig
from optimizer import create_optimizer, create_scheduler, get_learning_rate
from utils import (
    save_checkpoint,
    load_checkpoint,
    MetricsTracker,
    save_samples,
    save_training_info,
    count_parameters,
    format_number,
    format_time,
)


class Trainer:
    """ Trainer for Music Transformer. """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        config: TrainingConfig,
    ):
        """
        Initialize trainer.

        Args:
            model: Music Transformer model
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            config: Training configuration
        """

        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config

        # Setup device
        self.device = torch.device(config.device)
        self.model.to(self.device)

        # Calculate total steps
        steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
        self.total_steps = steps_per_epoch * config.num_epochs

        # Create optimizer and scheduler
        self.optimizer = create_optimizer(model, config)
        self.scheduler = create_scheduler(self.optimizer, config, self.total_steps)

        # Initialize scheduler to set the first LR correctly
        if self.scheduler:
            self.scheduler.step() # Sets LR for first optimizer step

        # Mixed precision training
        self.scaler = GradScaler() if config.mixed_precision else None

        # Metrics tracking
        self.train_metrics = MetricsTracker()
        self.val_metrics = MetricsTracker()

        # Training state
        self.current_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.steps_since_improvement = 0

        # Logging
        self.setup_logging()

        # Save training info
        save_training_info(config, config.output_dir)

        # Print model info
        self.print_model_info()

    
    def setup_logging(self):
        """ Setup logging with TensorBoard and/or Weights & Biases. """
        self.writer = None
        self.use_wandb = False

        # TensorBoard
        if self.config.use_tensorboard and SummaryWriter:
            # log_dir already includes experiment_name from config
            self.writer = SummaryWriter(self.config.log_dir)
            print(f"TensorBoard logging to {self.config.log_dir}")

        # Weights & Biases
        if self.config.use_wandb and wandb:
            wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                name=self.config.wandb_run_name or self.config.experiment_name,
                config=self.config.to_dict(),
            )
            self.use_wandb = True
            print(f"W&B logging initialized")


    def print_model_info(self):
        """ Print model information. """
        params = count_parameters(self.model)
        print("\n" + "=" * 80)
        print("Model Information")
        print("=" * 80)
        print(f"Total parameters: {format_number(params['total'])}")
        print(f"Trainable parameters: {format_number(params['trainable'])}")
        print(f"Non-trainable parameters: {format_number(params['non_trainable'])}")
        print(f"Total training steps: {self.total_steps:,}")
        print("=" * 80 + "\n")


    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Execute one training step.

        Note: The dataset already provides properly shifted input_ids and labels,
        so no additional shifting is needed here.
        """
        input_ids = batch['input_ids'].to(self.device)
        labels = batch['labels'].to(self.device)

        # Forward pass with mixed precision
        if self.scaler:
            with autocast():
                logits = self.model(input_ids)
                loss = nn.functional.cross_entropy(
                    logits.transpose(1, 2), # (B, vocab, L)
                    labels,
                    ignore_index = self.config.pad_token_id if hasattr(self.config, "pad_token_id") else -100,
                )
        else:
            logits = self.model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.transpose(1, 2),
                labels,
                ignore_index = self.config.pad_token_id if hasattr(self.config, "pad_token_id") else -100,
            )

        # Backward pass
        # Normalize loss when using gradient accumulation so effective step size is consistent
        org_loss = loss
        loss = loss / self.config.gradient_accumulation_steps
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Compute metrics
        with torch.no_grad():
            perplexity = torch.exp(org_loss)
            preds = torch.argmax(logits, dim=-1)
            # Compute accuracy ignoring pad tokens if provided
            pad_id = self.config.pad_token_id if hasattr(self.config, "pad_token_id") else None
            if pad_id is not None:
                mask = (labels != pad_id)
                correct = ((preds == labels) & mask).float().sum()
                denom = mask.float().sum().clamp_min(1.0)
                accuracy = (correct / denom).item()
            else:
                # Fallback: simple mean over sequence
                min_len = min(preds.size(1), labels.size(1))
                accuracy = (preds[:, :min_len] == labels[:, :min_len]).float().mean().item()

        return {
            "loss": loss.item(),
            "perplexity": perplexity.item(),
            "accuracy": accuracy,
        }


    def optimizer_step(self):
        """ Execute optimizer step with gradient clipping. """
        # Gradient clipping
        if self.config.max_grad_norm > 0:
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
            )
        
        # Optimizer step
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
            
        # Apply scheduler before stepping so warmup affects the very first update
        if self.scheduler:
            self.scheduler.step()

        # Zero gradients
        self.optimizer.zero_grad()


    def train_epoch(self):
        """ Train for one epoch. """
        self.model.train()
        self.train_metrics.reset()

        epoch_iterator = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.current_epoch}",
            dynamic_ncols=True,
        )

        for step, batch in enumerate(epoch_iterator):
            # Training step
            metrics = self.train_step(batch)
            self.train_metrics.update(metrics)

            # Gradient accumulation
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                self.optimizer_step()
                self.current_step += 1

                # Logging
                if self.current_step % self.config.log_every == 0:
                    self.log_metrics('train', self.train_metrics.get_averages())
                    self.train_metrics.reset()

                # Validation
                if self.current_step % self.config.eval_every == 0:
                    val_metrics = self.validate()
                    self.log_metrics('val', val_metrics)

                    # Check for improvement
                    val_loss = val_metrics['loss']
                    is_best = val_loss < self.best_val_loss

                    if is_best:
                        self.best_val_loss = val_loss
                        self.steps_since_improvement = 0
                    else:
                        self.steps_since_improvement += 1

                    # Save checkpoint
                    if self.current_step % self.config.save_every == 0:
                        save_checkpoint(
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            step=self.current_step,
                            epoch=self.current_epoch,
                            best_loss=self.best_val_loss,
                            config=self.config,
                            checkpoint_dir=self.config.checkpoint_dir,
                            is_best=is_best,
                        )

                    # Early stopping check
                    if self.config.early_stopping:
                        if self.steps_since_improvement >= self.config.patience:
                            print(f"\nEarly stopping triggered after {self.config.patience} evaluations without improvement")
                            return True  # Signal to stop training

                    self.model.train()

                # Generate samples
                if self.current_step % self.config.generate_samples_every == 0:
                    self.generate_samples()
                    self.model.train()

                # Update progress bar
                lr = get_learning_rate(self.optimizer)
                epoch_iterator.set_postfix({
                    'loss': f"{metrics['loss']:.4f}",
                    'ppl': f"{metrics['perplexity']:.2f}",
                    'lr': f"{lr:.2e}",
                })
        
        return False  # Continue training


    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """ Run validation.

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()

        val_iterator = tqdm(
            self.val_dataloader,
            desc="Validation",
            leave=False,
            dynamic_ncols=True,
        )

        for batch in val_iterator:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass (dataset already provides properly shifted sequences)
            logits = self.model(input_ids)

            loss = nn.functional.cross_entropy(
                logits.transpose(1, 2),
                labels,
                ignore_index=self.config.pad_token_id if hasattr(self.config, "pad_token_id") else -100,
            )

            perplexity = torch.exp(loss)
            preds = torch.argmax(logits, dim=-1)
            pad_id = self.config.pad_token_id if hasattr(self.config, "pad_token_id") else None
            if pad_id is not None:
                mask = (labels != pad_id)
                correct = ((preds == labels) & mask).float().sum()
                denom = mask.float().sum().clamp_min(1.0)
                accuracy = (correct / denom).item()
            else:
                min_len = min(preds.size(1), labels.size(1))
                accuracy = (preds[:, :min_len] == labels[:, :min_len]).float().mean().item()
            
            self.val_metrics.update({
                'loss': loss.item(),
                'perplexity': perplexity.item(),
                'accuracy': accuracy,
            })
        
        return self.val_metrics.get_averages()


    @torch.no_grad()
    def generate_samples(self):
        """Generate and save samples during training."""
        self.model.eval()
        print("\nGenerating samples...")
        
        # Get a random batch for primers
        batch = next(iter(self.val_dataloader))
        primers = batch['input_ids'][:self.config.num_sample_generations, :self.config.generation_primer_length]
        primers = primers.to(self.device)
        
        # Generate
        samples = self.model.generate(
            primer=primers,
            max_length=self.config.generation_max_length,
            temperature=self.config.generation_temperature,
            top_k=self.config.generation_top_k,
            top_p=self.config.generation_top_p,
        )
        
        # Save samples
        save_samples(
            samples=samples,
            step=self.current_step,
            output_dir=self.config.output_dir,
        )
        
        print(f"Generated {len(samples)} samples")


    def log_metrics(self, split: str, metrics: Dict[str, float]):
        """
        Log metrics to TensorBoard and W&B.
        
        Args:
            split: 'train' or 'val'
            metrics: Dictionary of metrics
        """
        # Console logging
        metric_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        print(f"Step {self.current_step} [{split}] {metric_str}")
        
        # TensorBoard
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(f"{split}/{key}", value, self.current_step)
            
            # Log learning rate
            if split == 'train':
                lr = get_learning_rate(self.optimizer)
                self.writer.add_scalar("train/learning_rate", lr, self.current_step)
        
        # Weights & Biases
        if self.use_wandb:
            wandb.log({
                f"{split}/{key}": value for key, value in metrics.items()
            }, step=self.current_step)
            
            if split == 'train':
                wandb.log({
                    "train/learning_rate": get_learning_rate(self.optimizer)
                }, step=self.current_step)


    def train(self):
        """ Main training loop. """
        print("\n" + "=" * 80)
        print("Starting Training")
        print("=" * 80 + "\n")

        start_time = time.time()

        # Resume from checkpoint if specified
        if self.config.resume_from_checkpoint:
            checkpoint_info = load_checkpoint(
                checkpoint_path=self.config.resume_from_checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                device=self.device,
            )
            self.current_step = checkpoint_info['step']
            self.current_epoch = checkpoint_info['epoch']
            self.best_val_loss = checkpoint_info['best_loss']

        # Training loop
        try:
            for epoch in range(self.current_epoch, self.config.num_epochs):
                self.current_epoch = epoch

                # Train one epoch
                should_stop = self.train_epoch()

                if should_stop:
                    break
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")


        # Final checkpoint
        save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.current_step,
            epoch=self.current_epoch,
            best_loss=self.best_val_loss,
            config=self.config,
            checkpoint_dir=self.config.checkpoint_dir,
            is_best=False,
        )

        # Training summary
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print("Training Complete")
        print("=" * 80)
        print(f"Total time: {format_time(total_time)}")
        print(f"Total steps: {self.current_step:,}")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("=" * 80 + "\n")

        # Close loggers
        if self.writer:
            self.writer.close()
        
        if self.use_wandb:
            wandb.finish()
