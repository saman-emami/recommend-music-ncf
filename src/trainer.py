import torch.nn as nn
import torch.optim as optim
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from .config import Config
from typing import Dict, List
import time


class NCFTrainer:
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device = Config.device,
        weight_decay: float = Config.weight_decay,
        patience: int = Config.early_stop_patience,
    ):
        self.model = model.to(device)

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = criterion
        self.weight_decay = weight_decay
        self.patience = patience

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=Config.learning_rate,
            weight_decay=self.weight_decay,
        )

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            patience=patience // 2,
            factor=0.5,
        )

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def train_epoch(self) -> float:
        """Train for one epoch"""

        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        progress_bar = tqdm(self.train_loader, desc="Training")

        for batch_pairs, batch_labels in progress_bar:
            users = batch_pairs[:, 0].to(self.device)
            items = batch_pairs[:, 1].to(self.device)
            labels = batch_labels.to(self.device)

            # Forward pass
            outputs = self.model(users, items)
            loss = self.criterion(outputs, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()

            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

        return total_loss / num_batches

    def validate_epoch(self) -> float:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)

        with torch.no_grad():
            for batch_pairs, batch_labels in self.val_loader:
                users = batch_pairs[:, 0].to(self.device)
                items = batch_pairs[:, 1].to(self.device)
                labels = batch_labels.to(self.device)

                outputs = self.model(users, items)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()

        return total_loss / num_batches

    def train(
        self,
        num_epochs: int = Config.num_epochs,
    ) -> Dict[str, List[float]]:
        print(f"Starting training for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            start_time = time.time()

            # Training phase
            train_loss = self.train_epoch()

            # Validation phase
            val_loss = self.validate_epoch()

            # Update learning rate
            self.scheduler.step(val_loss)

            # Track metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            epoch_time = time.time() - start_time

            print(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"Time: {epoch_time:.2f}s\n"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), "best_model.pth")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"Early stopping after {epoch+1} epochs")
                    break

        self.model.load_state_dict(torch.load("best_model.pth"))

        return {"train_losses": self.train_losses, "val_losses": self.val_losses}
