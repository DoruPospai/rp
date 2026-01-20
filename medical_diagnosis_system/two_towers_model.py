"""
Two Towers (Dual Encoder) architecture for medical diagnosis.

Implements the mathematical model defined in MODEL_MATEMATIC.md
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np


class TowerEncoder(nn.Module):
    """
    Single tower (encoder) for either patient or disease.

    Architecture:
        Input (vocab_size) → Dense → ReLU → Dropout
                          → Dense → ReLU → BatchNorm
                          → Dense → L2 Normalize
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, ...] = (1024, 512),
        latent_dim: int = 256,
        dropout: float = 0.2,
        use_batch_norm: bool = True
    ):
        """
        Args:
            input_dim: Input dimension (vocabulary size |E|)
            hidden_dims: Tuple of hidden layer dimensions
            latent_dim: Latent space dimension (d_latent)
            dropout: Dropout probability
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Build layers
        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # Dense layer
            layers.append(nn.Linear(prev_dim, hidden_dim))

            # Activation
            layers.append(nn.ReLU())

            # Dropout (only on first layer typically)
            if i == 0 and dropout > 0:
                layers.append(nn.Dropout(p=dropout))

            # Batch normalization (on later layers)
            if i > 0 and use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            prev_dim = hidden_dim

        # Final projection to latent space
        layers.append(nn.Linear(prev_dim, latent_dim))

        self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with L2 normalization.

        Args:
            x: Input vector (batch_size, input_dim)

        Returns:
            L2-normalized embedding (batch_size, latent_dim)
        """
        # Encode
        h = self.encoder(x)

        # L2 normalization: h_norm = h / ||h||_2
        h_norm = F.normalize(h, p=2, dim=1)

        return h_norm


class TwoTowersModel(nn.Module):
    """
    Two Towers (Dual Encoder) model for patient-disease matching.

    Consists of:
        - Patient Tower: Encodes patient symptoms/signs → latent space
        - Disease Tower: Encodes disease characteristics → latent space
        - Similarity: Cosine similarity in latent space
    """
    def __init__(
        self,
        vocab_size: int,
        patient_hidden_dims: Tuple[int, ...] = (1024, 512),
        disease_hidden_dims: Tuple[int, ...] = (1024, 512),
        latent_dim: int = 256,
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        tie_weights: bool = False
    ):
        """
        Args:
            vocab_size: Size of vocabulary (|E|)
            patient_hidden_dims: Hidden dimensions for patient tower
            disease_hidden_dims: Hidden dimensions for disease tower
            latent_dim: Shared latent space dimension
            dropout: Dropout probability
            use_batch_norm: Whether to use batch normalization
            tie_weights: If True, patient and disease towers share weights
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.tie_weights = tie_weights

        # Patient tower
        self.patient_tower = TowerEncoder(
            input_dim=vocab_size,
            hidden_dims=patient_hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout,
            use_batch_norm=use_batch_norm
        )

        # Disease tower (either separate or shared)
        if tie_weights:
            self.disease_tower = self.patient_tower
        else:
            self.disease_tower = TowerEncoder(
                input_dim=vocab_size,
                hidden_dims=disease_hidden_dims,
                latent_dim=latent_dim,
                dropout=dropout,
                use_batch_norm=use_batch_norm
            )

    def encode_patient(self, patient_vector: torch.Tensor) -> torch.Tensor:
        """
        Encode patient to latent space.

        Args:
            patient_vector: (batch_size, vocab_size)

        Returns:
            Patient embedding: (batch_size, latent_dim), L2-normalized
        """
        return self.patient_tower(patient_vector)

    def encode_disease(self, disease_vector: torch.Tensor) -> torch.Tensor:
        """
        Encode disease to latent space.

        Args:
            disease_vector: (batch_size, vocab_size)

        Returns:
            Disease embedding: (batch_size, latent_dim), L2-normalized
        """
        return self.disease_tower(disease_vector)

    def compute_similarity(
        self,
        patient_emb: torch.Tensor,
        disease_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cosine similarity between patient and disease embeddings.

        Since embeddings are L2-normalized, this is just a dot product.

        Args:
            patient_emb: (batch_size, latent_dim) or (latent_dim,)
            disease_emb: (num_diseases, latent_dim) or (latent_dim,)

        Returns:
            Similarity scores: (batch_size, num_diseases) or scalar
        """
        # Ensure 2D
        if patient_emb.dim() == 1:
            patient_emb = patient_emb.unsqueeze(0)
        if disease_emb.dim() == 1:
            disease_emb = disease_emb.unsqueeze(0)

        # Cosine similarity = dot product (since L2-normalized)
        # (batch_size, latent_dim) x (latent_dim, num_diseases) → (batch_size, num_diseases)
        similarity = torch.mm(patient_emb, disease_emb.t())

        return similarity

    def forward(
        self,
        patient_vector: torch.Tensor,
        disease_vectors: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Args:
            patient_vector: (batch_size, vocab_size)
            disease_vectors: (batch_size, num_diseases, vocab_size)
                            or (num_diseases, vocab_size)

        Returns:
            Tuple of:
                - patient_emb: (batch_size, latent_dim)
                - disease_emb: (batch_size, num_diseases, latent_dim) or (num_diseases, latent_dim)
                - similarities: (batch_size, num_diseases) or (batch_size,)
        """
        # Encode patient
        patient_emb = self.encode_patient(patient_vector)

        # Encode diseases
        if disease_vectors.dim() == 3:
            # (batch_size, num_diseases, vocab_size)
            batch_size, num_diseases, vocab_size = disease_vectors.shape
            # Flatten: (batch_size * num_diseases, vocab_size)
            disease_vectors_flat = disease_vectors.view(-1, vocab_size)
            # Encode: (batch_size * num_diseases, latent_dim)
            disease_emb_flat = self.encode_disease(disease_vectors_flat)
            # Reshape: (batch_size, num_diseases, latent_dim)
            disease_emb = disease_emb_flat.view(batch_size, num_diseases, self.latent_dim)

            # Compute similarities: (batch_size, num_diseases)
            # For each batch, compute dot product with each disease
            similarities = torch.bmm(
                disease_emb,  # (batch_size, num_diseases, latent_dim)
                patient_emb.unsqueeze(2)  # (batch_size, latent_dim, 1)
            ).squeeze(2)  # (batch_size, num_diseases)

        else:
            # (num_diseases, vocab_size)
            disease_emb = self.encode_disease(disease_vectors)
            # Similarities: (batch_size, num_diseases)
            similarities = self.compute_similarity(patient_emb, disease_emb)

        return patient_emb, disease_emb, similarities


class InfoNCELoss(nn.Module):
    """
    InfoNCE (Noise Contrastive Estimation) loss for contrastive learning.

    Loss = -log( exp(sim(patient, positive)/τ) / Σ exp(sim(patient, disease_i)/τ) )

    where the sum is over positive and all negatives.
    """
    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature parameter τ (smaller = harder contrasts)
        """
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        patient_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.

        Args:
            patient_emb: (batch_size, latent_dim)
            positive_emb: (batch_size, latent_dim)
            negative_emb: (batch_size, num_negatives, latent_dim)

        Returns:
            Scalar loss
        """
        batch_size = patient_emb.shape[0]
        num_negatives = negative_emb.shape[1]

        # Compute similarity with positive: (batch_size,)
        pos_sim = torch.sum(patient_emb * positive_emb, dim=1)  # element-wise dot product

        # Compute similarity with negatives: (batch_size, num_negatives)
        neg_sim = torch.bmm(
            negative_emb,  # (batch_size, num_negatives, latent_dim)
            patient_emb.unsqueeze(2)  # (batch_size, latent_dim, 1)
        ).squeeze(2)  # (batch_size, num_negatives)

        # Concatenate: (batch_size, 1 + num_negatives)
        # First column is positive, rest are negatives
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)

        # Scale by temperature
        logits = logits / self.temperature

        # Labels: positive is always at index 0
        labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)

        # Cross-entropy loss
        loss = F.cross_entropy(logits, labels)

        return loss


class TripletLoss(nn.Module):
    """
    Triplet loss for metric learning.

    Loss = max(0, margin + sim(patient, negative) - sim(patient, positive))
    """
    def __init__(self, margin: float = 0.3):
        """
        Args:
            margin: Margin parameter (typical: 0.2-0.5)
        """
        super().__init__()
        self.margin = margin

    def forward(
        self,
        patient_emb: torch.Tensor,
        positive_emb: torch.Tensor,
        negative_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute triplet loss.

        Args:
            patient_emb: (batch_size, latent_dim)
            positive_emb: (batch_size, latent_dim)
            negative_emb: (batch_size, num_negatives, latent_dim)

        Returns:
            Scalar loss
        """
        # Similarity with positive: (batch_size,)
        pos_sim = torch.sum(patient_emb * positive_emb, dim=1)

        # Similarity with negatives: (batch_size, num_negatives)
        neg_sim = torch.bmm(
            negative_emb,
            patient_emb.unsqueeze(2)
        ).squeeze(2)

        # For each negative, compute triplet loss
        # (batch_size, num_negatives)
        losses = F.relu(self.margin - pos_sim.unsqueeze(1) + neg_sim)

        # Average over negatives and batch
        loss = losses.mean()

        return loss


def create_model(
    vocab_size: int,
    latent_dim: int = 256,
    architecture: str = 'default'
) -> TwoTowersModel:
    """
    Factory function to create a Two Towers model with preset architectures.

    Args:
        vocab_size: Size of vocabulary
        latent_dim: Latent space dimension
        architecture: 'default', 'small', 'large', or 'xl'

    Returns:
        TwoTowersModel instance
    """
    architectures = {
        'small': {
            'patient_hidden_dims': (512,),
            'disease_hidden_dims': (512,),
            'latent_dim': 128,
            'dropout': 0.3
        },
        'default': {
            'patient_hidden_dims': (1024, 512),
            'disease_hidden_dims': (1024, 512),
            'latent_dim': latent_dim,
            'dropout': 0.2
        },
        'large': {
            'patient_hidden_dims': (2048, 1024, 512),
            'disease_hidden_dims': (2048, 1024, 512),
            'latent_dim': 512,
            'dropout': 0.2
        },
        'xl': {
            'patient_hidden_dims': (4096, 2048, 1024),
            'disease_hidden_dims': (4096, 2048, 1024),
            'latent_dim': 1024,
            'dropout': 0.1
        }
    }

    config = architectures.get(architecture, architectures['default'])
    if architecture not in architectures:
        print(f"Warning: Unknown architecture '{architecture}', using 'default'")

    model = TwoTowersModel(
        vocab_size=vocab_size,
        **config
    )

    return model


if __name__ == '__main__':
    # Example usage
    print("Two Towers Model - Example Usage\n")

    # Parameters
    vocab_size = 5000
    batch_size = 32
    num_negatives = 10
    latent_dim = 256

    # Create model
    model = create_model(vocab_size, latent_dim, architecture='default')

    print(f"Model created:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Latent dimension: {latent_dim}")
    print(f"  Patient tower parameters: {sum(p.numel() for p in model.patient_tower.parameters()):,}")
    print(f"  Disease tower parameters: {sum(p.numel() for p in model.disease_tower.parameters()):,}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    # Create dummy data
    patient_vectors = torch.randn(batch_size, vocab_size)
    positive_vectors = torch.randn(batch_size, vocab_size)
    negative_vectors = torch.randn(batch_size, num_negatives, vocab_size)

    # Forward pass
    print("Forward pass:")
    patient_emb = model.encode_patient(patient_vectors)
    positive_emb = model.encode_disease(positive_vectors)

    print(f"  Patient embeddings: {patient_emb.shape}")
    print(f"  Positive embeddings: {positive_emb.shape}")
    print(f"  Embeddings are L2-normalized: {torch.allclose(torch.norm(patient_emb, dim=1), torch.ones(batch_size))}")

    # Compute loss
    print("\nLoss computation:")

    # InfoNCE loss
    info_nce_loss = InfoNCELoss(temperature=0.07)
    # Need to encode negatives
    neg_emb = model.encode_disease(negative_vectors.view(-1, vocab_size))
    neg_emb = neg_emb.view(batch_size, num_negatives, latent_dim)

    loss_nce = info_nce_loss(patient_emb, positive_emb, neg_emb)
    print(f"  InfoNCE Loss: {loss_nce.item():.4f}")

    # Triplet loss
    triplet_loss = TripletLoss(margin=0.3)
    loss_triplet = triplet_loss(patient_emb, positive_emb, neg_emb)
    print(f"  Triplet Loss: {loss_triplet.item():.4f}")

    # Similarity computation
    print("\nSimilarity computation:")
    similarities = model.compute_similarity(patient_emb, positive_emb)
    print(f"  Similarities shape: {similarities.shape}")
    print(f"  Similarity range: [{similarities.min().item():.4f}, {similarities.max().item():.4f}]")
    print(f"  Mean similarity: {similarities.mean().item():.4f}")
