"""
Training pipeline for Two Towers medical diagnosis model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

from two_towers_model import TwoTowersModel, InfoNCELoss, TripletLoss, create_model
from data_structures import MedicalDataset, Disease, Patient, Vocabulary


class Trainer:
    """
    Trainer for Two Towers model with comprehensive training loop.
    """
    def __init__(
        self,
        model: TwoTowersModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        loss_fn: str = 'infonce',
        temperature: float = 0.07,
        margin: float = 0.3,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        checkpoint_dir: str = './checkpoints'
    ):
        """
        Args:
            model: TwoTowersModel instance
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            loss_fn: 'infonce' or 'triplet'
            temperature: Temperature for InfoNCE loss
            margin: Margin for triplet loss
            learning_rate: Initial learning rate
            weight_decay: L2 regularization weight
            device: 'cuda' or 'cpu'
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Loss function
        if loss_fn == 'infonce':
            self.loss_fn = InfoNCELoss(temperature=temperature)
        elif loss_fn == 'triplet':
            self.loss_fn = TripletLoss(margin=margin)
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")

        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )

        # Tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        self.best_val_loss = float('inf')
        self.epochs_trained = 0

    def train_epoch(self) -> float:
        """
        Train for one epoch.

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(self.train_loader, desc='Training')

        for batch in progress_bar:
            # Move to device
            patient_vec = batch['patient_vector'].to(self.device)
            positive_vec = batch['positive_vector'].to(self.device)
            negative_vecs = batch['negative_vectors'].to(self.device)

            # Forward pass
            patient_emb = self.model.encode_patient(patient_vec)
            positive_emb = self.model.encode_disease(positive_vec)

            # Encode negatives: (batch_size, num_negatives, vocab_size)
            batch_size, num_negatives, vocab_size = negative_vecs.shape
            negative_vecs_flat = negative_vecs.view(-1, vocab_size)
            negative_emb_flat = self.model.encode_disease(negative_vecs_flat)
            negative_emb = negative_emb_flat.view(batch_size, num_negatives, -1)

            # Compute loss
            loss = self.loss_fn(patient_emb, positive_emb, negative_emb)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Track
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / num_batches
        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """
        Validate on validation set.

        Returns:
            Average validation loss
        """
        if self.val_loader is None:
            return float('inf')

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            # Move to device
            patient_vec = batch['patient_vector'].to(self.device)
            positive_vec = batch['positive_vector'].to(self.device)
            negative_vecs = batch['negative_vectors'].to(self.device)

            # Forward pass
            patient_emb = self.model.encode_patient(patient_vec)
            positive_emb = self.model.encode_disease(positive_vec)

            # Encode negatives
            batch_size, num_negatives, vocab_size = negative_vecs.shape
            negative_vecs_flat = negative_vecs.view(-1, vocab_size)
            negative_emb_flat = self.model.encode_disease(negative_vecs_flat)
            negative_emb = negative_emb_flat.view(batch_size, num_negatives, -1)

            # Compute loss
            loss = self.loss_fn(patient_emb, positive_emb, negative_emb)

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 10,
        save_best: bool = True
    ):
        """
        Full training loop.

        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Stop if no improvement for N epochs
            save_best: Whether to save best model
        """
        print(f"\nStarting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        print()

        epochs_without_improvement = 0

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)

            # Validate
            val_loss = self.validate()
            if self.val_loader:
                self.history['val_loss'].append(val_loss)

            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rate'].append(current_lr)

            # Print metrics
            print(f"Train Loss: {train_loss:.4f}")
            if self.val_loader:
                print(f"Val Loss: {val_loss:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")

            # Learning rate scheduling
            if self.val_loader:
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step(train_loss)

            # Save best model
            if save_best and self.val_loader:
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best_model.pt')
                    print(f"✓ Best model saved (val_loss: {val_loss:.4f})")
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

            # Early stopping
            if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
                print(f"\nEarly stopping triggered (no improvement for {early_stopping_patience} epochs)")
                break

            self.epochs_trained += 1

        # Save final model
        self.save_checkpoint('final_model.pt')
        print("\n✓ Training completed")

    def save_checkpoint(self, filename: str):
        """
        Save model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'epochs_trained': self.epochs_trained,
            'best_val_loss': self.best_val_loss,
            'model_config': {
                'vocab_size': self.model.vocab_size,
                'latent_dim': self.model.latent_dim,
            }
        }

        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, filename: str):
        """
        Load model checkpoint.

        Args:
            filename: Checkpoint filename
        """
        checkpoint_path = self.checkpoint_dir / filename

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        self.epochs_trained = checkpoint['epochs_trained']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"Checkpoint loaded from {checkpoint_path}")
        print(f"Epochs trained: {self.epochs_trained}")

    def plot_history(self, save_path: Optional[str] = None):
        """
        Plot training history.

        Args:
            save_path: Path to save plot (optional)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss plot
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        if self.history['val_loss']:
            axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Learning rate plot
        axes[1].plot(self.history['learning_rate'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()


def train_test_split_patients(
    patients: List[Patient],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[List[Patient], List[Patient], List[Patient]]:
    """
    Split patients into train/val/test sets.

    Args:
        patients: List of patients
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        seed: Random seed

    Returns:
        (train_patients, val_patients, test_patients)
    """
    np.random.seed(seed)
    np.random.shuffle(patients)

    n = len(patients)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_patients = patients[:n_train]
    val_patients = patients[n_train:n_train + n_val]
    test_patients = patients[n_train + n_val:]

    return train_patients, val_patients, test_patients


def create_data_loaders(
    train_patients: List[Patient],
    val_patients: List[Patient],
    diseases: List[Disease],
    vocabulary: Vocabulary,
    batch_size: int = 32,
    num_negatives: int = 10,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders.

    Args:
        train_patients: Training patients
        val_patients: Validation patients
        diseases: All diseases
        vocabulary: Vocabulary
        batch_size: Batch size
        num_negatives: Number of negative samples
        num_workers: Number of data loading workers

    Returns:
        (train_loader, val_loader)
    """
    train_dataset = MedicalDataset(
        patients=train_patients,
        diseases=diseases,
        vocabulary=vocabulary,
        num_negatives=num_negatives,
        negative_sampling='random'
    )

    val_dataset = MedicalDataset(
        patients=val_patients,
        diseases=diseases,
        vocabulary=vocabulary,
        num_negatives=num_negatives,
        negative_sampling='random'
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


if __name__ == '__main__':
    # Example training script
    print("Two Towers Model - Training Example")
    print("=" * 50)

    # This is a placeholder - replace with actual data loading
    print("\nNote: This is an example. Replace with actual data loading.")
    print("Expected workflow:")
    print("  1. Load diseases from your dataset")
    print("  2. Load patients with ground truth diagnoses")
    print("  3. Build vocabulary")
    print("  4. Split into train/val/test")
    print("  5. Create data loaders")
    print("  6. Train model")

    # Dummy example
    from data_structures import Element

    # Create dummy data
    print("\n" + "=" * 50)
    print("Creating dummy data for demonstration...")

    diseases = []
    for i in range(100):  # 100 diseases
        elements = [
            Element(f'S{j}', 'symptom', np.random.uniform(0.5, 1.0))
            for j in range(np.random.randint(3, 10))
        ]
        diseases.append(Disease(
            disease_id=f'D{i:03d}',
            name=f'Disease {i}',
            elements=elements
        ))

    # Create dummy patients
    patients = []
    for i in range(500):  # 500 patients
        # Random disease
        true_disease = np.random.choice(diseases)

        # Sample some symptoms from the true disease
        num_symptoms = min(len(true_disease.elements), np.random.randint(2, 6))
        sampled_elements = np.random.choice(true_disease.elements, num_symptoms, replace=False)

        # Add some noise to scores
        patient_elements = [
            Element(e.code, e.element_type, np.clip(e.score + np.random.normal(0, 0.1), 0, 1))
            for e in sampled_elements
        ]

        patients.append(Patient(
            patient_id=f'P{i:03d}',
            elements=patient_elements,
            true_disease_id=true_disease.disease_id
        ))

    print(f"Created {len(diseases)} diseases and {len(patients)} patients")

    # Build vocabulary
    vocab = Vocabulary()
    vocab.build_from_diseases(diseases)
    print(f"Vocabulary size: {vocab.size}")

    # Split data
    train_patients, val_patients, test_patients = train_test_split_patients(
        patients, train_ratio=0.7, val_ratio=0.15, seed=42
    )
    print(f"Train: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}")

    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        train_patients, val_patients, diseases, vocab,
        batch_size=16, num_negatives=5, num_workers=0
    )

    # Create model
    model = create_model(vocab.size, latent_dim=128, architecture='small')
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn='infonce',
        temperature=0.07,
        learning_rate=1e-3,
        device='cpu',  # Use 'cuda' if available
        checkpoint_dir='./checkpoints_demo'
    )

    # Train
    print("\n" + "=" * 50)
    print("Starting training...")
    trainer.train(num_epochs=5, early_stopping_patience=3)

    # Plot history
    trainer.plot_history(save_path='./training_history.png')

    print("\n" + "=" * 50)
    print("Training completed!")
    print("Next steps:")
    print("  - Evaluate on test set (see inference.py)")
    print("  - Compute disease embeddings for fast retrieval")
    print("  - Deploy for real-time diagnosis")
