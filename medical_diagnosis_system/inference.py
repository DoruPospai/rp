"""
Inference pipeline for medical diagnosis using Two Towers model.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
from tqdm import tqdm

from two_towers_model import TwoTowersModel, create_model
from data_structures import Disease, Patient, Vocabulary, Element


class DiagnosisPredictor:
    """
    Inference engine for patient-disease matching.

    Pre-computes disease embeddings for fast retrieval.
    """
    def __init__(
        self,
        model: TwoTowersModel,
        diseases: List[Disease],
        vocabulary: Vocabulary,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            model: Trained TwoTowersModel
            diseases: List of all diseases
            vocabulary: Vocabulary object
            device: 'cuda' or 'cpu'
        """
        self.model = model.to(device)
        self.model.eval()  # Set to evaluation mode
        self.diseases = diseases
        self.vocabulary = vocabulary
        self.device = device

        # Pre-compute disease embeddings
        print("Pre-computing disease embeddings...")
        self.disease_embeddings = self._precompute_disease_embeddings()
        print(f"✓ Computed embeddings for {len(diseases)} diseases")

        # Create disease ID to index mapping
        self.disease_id_to_idx = {
            d.disease_id: i for i, d in enumerate(diseases)
        }

    @torch.no_grad()
    def _precompute_disease_embeddings(self) -> torch.Tensor:
        """
        Pre-compute embeddings for all diseases.

        Returns:
            Tensor of shape (num_diseases, latent_dim)
        """
        disease_vectors = []

        for disease in tqdm(self.diseases, desc='Computing disease embeddings'):
            vec = disease.to_sparse_vector(
                self.vocabulary.code_to_idx,
                self.vocabulary.size
            )
            disease_vectors.append(vec)

        # Stack: (num_diseases, vocab_size)
        disease_vectors = np.stack(disease_vectors)
        disease_vectors_tensor = torch.FloatTensor(disease_vectors).to(self.device)

        # Encode: (num_diseases, latent_dim)
        embeddings = self.model.encode_disease(disease_vectors_tensor)

        return embeddings

    @torch.no_grad()
    def predict(
        self,
        patient: Patient,
        top_k: int = 10,
        return_scores: bool = True
    ) -> List[Dict]:
        """
        Predict diseases for a patient.

        Args:
            patient: Patient object
            top_k: Number of top predictions to return
            return_scores: Whether to include similarity scores

        Returns:
            List of predictions, sorted by similarity score (descending)
            Each prediction is a dict with:
                - disease_id
                - disease_name
                - score (if return_scores=True)
                - rank
        """
        # Convert patient to vector
        patient_vec = patient.to_sparse_vector(
            self.vocabulary.code_to_idx,
            self.vocabulary.size
        )
        patient_tensor = torch.FloatTensor(patient_vec).unsqueeze(0).to(self.device)

        # Encode patient
        patient_emb = self.model.encode_patient(patient_tensor)  # (1, latent_dim)

        # Compute similarities with all diseases
        # (1, latent_dim) x (latent_dim, num_diseases) → (1, num_diseases)
        similarities = torch.mm(patient_emb, self.disease_embeddings.t())
        similarities = similarities.squeeze(0)  # (num_diseases,)

        # Get top-k
        top_k = min(top_k, len(self.diseases))
        top_scores, top_indices = torch.topk(similarities, k=top_k)

        # Convert to list
        top_scores = top_scores.cpu().numpy()
        top_indices = top_indices.cpu().numpy()

        # Build predictions
        predictions = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), start=1):
            disease = self.diseases[idx]

            pred = {
                'rank': rank,
                'disease_id': disease.disease_id,
                'disease_name': disease.name,
            }

            if return_scores:
                pred['score'] = float(score)

            # Add metadata if available
            if disease.metadata:
                pred['metadata'] = disease.metadata

            predictions.append(pred)

        return predictions

    @torch.no_grad()
    def predict_batch(
        self,
        patients: List[Patient],
        top_k: int = 10
    ) -> List[List[Dict]]:
        """
        Predict diseases for multiple patients (batch inference).

        Args:
            patients: List of patients
            top_k: Number of top predictions per patient

        Returns:
            List of prediction lists (one per patient)
        """
        # Convert all patients to vectors
        patient_vectors = []
        for patient in patients:
            vec = patient.to_sparse_vector(
                self.vocabulary.code_to_idx,
                self.vocabulary.size
            )
            patient_vectors.append(vec)

        # Stack: (batch_size, vocab_size)
        patient_vectors = np.stack(patient_vectors)
        patient_tensor = torch.FloatTensor(patient_vectors).to(self.device)

        # Encode patients: (batch_size, latent_dim)
        patient_embs = self.model.encode_patient(patient_tensor)

        # Compute similarities: (batch_size, num_diseases)
        similarities = torch.mm(patient_embs, self.disease_embeddings.t())

        # Get top-k for each patient
        top_k = min(top_k, len(self.diseases))
        top_scores, top_indices = torch.topk(similarities, k=top_k, dim=1)

        # Convert to numpy
        top_scores = top_scores.cpu().numpy()
        top_indices = top_indices.cpu().numpy()

        # Build predictions for each patient
        all_predictions = []
        for patient_idx in range(len(patients)):
            predictions = []
            for rank, (disease_idx, score) in enumerate(
                zip(top_indices[patient_idx], top_scores[patient_idx]),
                start=1
            ):
                disease = self.diseases[disease_idx]
                predictions.append({
                    'rank': rank,
                    'disease_id': disease.disease_id,
                    'disease_name': disease.name,
                    'score': float(score)
                })
            all_predictions.append(predictions)

        return all_predictions

    def explain_prediction(
        self,
        patient: Patient,
        disease: Disease,
        top_n_elements: int = 5
    ) -> Dict:
        """
        Explain why a disease was predicted for a patient.

        Shows:
        - Matching symptoms/signs
        - Patient-specific intensities
        - Disease-specific participation scores

        Args:
            patient: Patient object
            disease: Disease object
            top_n_elements: Number of top contributing elements to show

        Returns:
            Explanation dictionary
        """
        # Get patient and disease element codes
        patient_codes = {e.code: e for e in patient.elements}
        disease_codes = {e.code: e for e in disease.elements}

        # Find matching elements
        matching_codes = set(patient_codes.keys()) & set(disease_codes.keys())

        # Compute contribution scores (product of patient intensity and disease score)
        contributions = []
        for code in matching_codes:
            patient_elem = patient_codes[code]
            disease_elem = disease_codes[code]

            contribution = patient_elem.score * disease_elem.score

            contributions.append({
                'code': code,
                'description': self.vocabulary.get_description(code),
                'type': patient_elem.element_type,
                'patient_intensity': patient_elem.score,
                'disease_participation': disease_elem.score,
                'contribution': contribution
            })

        # Sort by contribution
        contributions.sort(key=lambda x: x['contribution'], reverse=True)

        # Build explanation
        explanation = {
            'patient_id': patient.patient_id,
            'disease_id': disease.disease_id,
            'disease_name': disease.name,
            'num_patient_elements': len(patient.elements),
            'num_disease_elements': len(disease.elements),
            'num_matching_elements': len(matching_codes),
            'match_ratio': len(matching_codes) / max(len(patient.elements), 1),
            'top_contributions': contributions[:top_n_elements],
            'all_contributions': contributions
        }

        return explanation

    def evaluate_predictions(
        self,
        patients: List[Patient],
        k_values: List[int] = [1, 5, 10, 20]
    ) -> Dict:
        """
        Evaluate model on patients with ground truth diagnoses.

        Computes:
        - Recall@K
        - Mean Reciprocal Rank (MRR)
        - Mean Average Precision (MAP)

        Args:
            patients: Patients with true_disease_id set
            k_values: List of K values for Recall@K

        Returns:
            Dictionary of metrics
        """
        # Filter patients with ground truth
        valid_patients = [
            p for p in patients
            if p.true_disease_id and p.true_disease_id in self.disease_id_to_idx
        ]

        print(f"Evaluating on {len(valid_patients)} patients with ground truth")

        if not valid_patients:
            return {}

        # Get predictions for all patients
        max_k = max(k_values)
        all_predictions = self.predict_batch(valid_patients, top_k=max_k)

        # Compute metrics
        recalls = {k: [] for k in k_values}
        reciprocal_ranks = []
        average_precisions = []

        for patient, predictions in zip(valid_patients, all_predictions):
            true_disease_id = patient.true_disease_id

            # Find rank of true disease
            true_rank = None
            for pred in predictions:
                if pred['disease_id'] == true_disease_id:
                    true_rank = pred['rank']
                    break

            # Recall@K
            for k in k_values:
                if true_rank and true_rank <= k:
                    recalls[k].append(1.0)
                else:
                    recalls[k].append(0.0)

            # MRR
            if true_rank:
                reciprocal_ranks.append(1.0 / true_rank)
            else:
                reciprocal_ranks.append(0.0)

            # MAP (for single relevant item, AP = 1/rank if found, else 0)
            if true_rank:
                average_precisions.append(1.0 / true_rank)
            else:
                average_precisions.append(0.0)

        # Aggregate metrics
        metrics = {
            f'recall@{k}': np.mean(recalls[k]) for k in k_values
        }
        metrics['mrr'] = np.mean(reciprocal_ranks)
        metrics['map'] = np.mean(average_precisions)
        metrics['num_evaluated'] = len(valid_patients)

        return metrics

    def save_disease_embeddings(self, filepath: str):
        """
        Save pre-computed disease embeddings to file.

        Args:
            filepath: Path to save embeddings
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'embeddings': self.disease_embeddings.cpu().numpy(),
            'disease_ids': [d.disease_id for d in self.diseases],
            'latent_dim': self.disease_embeddings.shape[1]
        }

        np.savez(filepath, **data)
        print(f"Disease embeddings saved to {filepath}")

    def load_disease_embeddings(self, filepath: str):
        """
        Load pre-computed disease embeddings from file.

        Args:
            filepath: Path to embeddings file
        """
        data = np.load(filepath)

        self.disease_embeddings = torch.FloatTensor(data['embeddings']).to(self.device)

        # Verify disease IDs match
        saved_ids = data['disease_ids'].tolist()
        current_ids = [d.disease_id for d in self.diseases]

        if saved_ids != current_ids:
            print("Warning: Disease IDs in saved embeddings don't match current diseases")

        print(f"Disease embeddings loaded from {filepath}")


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> TwoTowersModel:
    """
    Load trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        Loaded TwoTowersModel
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model config
    config = checkpoint['model_config']

    # Create model
    model = create_model(
        vocab_size=config['vocab_size'],
        latent_dim=config['latent_dim']
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Model loaded from {checkpoint_path}")
    print(f"  Epochs trained: {checkpoint.get('epochs_trained', 'N/A')}")
    print(f"  Best val loss: {checkpoint.get('best_val_loss', 'N/A'):.4f}")

    return model


if __name__ == '__main__':
    # Example inference script
    print("Two Towers Model - Inference Example")
    print("=" * 50)

    # This is a placeholder - replace with actual data loading
    print("\nNote: This is an example. In practice, you would:")
    print("  1. Load your trained model from checkpoint")
    print("  2. Load diseases database")
    print("  3. Build vocabulary")
    print("  4. Create DiagnosisPredictor")
    print("  5. Make predictions for new patients")

    # Dummy example
    from data_structures import Element, load_diseases_from_dict, load_patients_from_dict

    print("\n" + "=" * 50)
    print("Creating dummy data for demonstration...")

    # Create dummy diseases
    diseases_data = [
        {
            'disease_id': 'D001',
            'name': 'Type 1 Diabetes',
            'elements': [
                {'code': 'S001', 'type': 'symptom', 'score': 0.9},
                {'code': 'S002', 'type': 'symptom', 'score': 0.85},
                {'code': 'S003', 'type': 'symptom', 'score': 0.8},
            ]
        },
        {
            'disease_id': 'D002',
            'name': 'Hypertension',
            'elements': [
                {'code': 'S010', 'type': 'symptom', 'score': 0.7},
                {'code': 'S011', 'type': 'signe', 'score': 0.95},
            ]
        },
        {
            'disease_id': 'D003',
            'name': 'Flu',
            'elements': [
                {'code': 'S020', 'type': 'symptom', 'score': 0.85},
                {'code': 'S021', 'type': 'symptom', 'score': 0.8},
                {'code': 'S022', 'type': 'symptom', 'score': 0.75},
            ]
        }
    ]

    diseases = load_diseases_from_dict(diseases_data)

    # Create vocabulary
    vocab = Vocabulary()
    vocab.build_from_diseases(diseases)
    vocab.add_descriptions({
        'S001': 'Polyuria (excessive urination)',
        'S002': 'Polydipsia (excessive thirst)',
        'S003': 'Weight loss',
        'S010': 'Headache',
        'S011': 'High blood pressure',
        'S020': 'Fever',
        'S021': 'Cough',
        'S022': 'Fatigue',
    })

    # Create a simple model (not trained, just for demo)
    model = create_model(vocab.size, latent_dim=64, architecture='small')

    # Create predictor
    predictor = DiagnosisPredictor(
        model=model,
        diseases=diseases,
        vocabulary=vocab,
        device='cpu'
    )

    # Create test patient
    test_patient = Patient(
        patient_id='P_TEST',
        elements=[
            Element('S001', 'symptom', 0.8),
            Element('S002', 'symptom', 0.7),
        ],
        true_disease_id='D001'
    )

    # Make prediction
    print("\n" + "=" * 50)
    print("Making prediction for test patient...")
    print(f"Patient symptoms: {[(e.code, vocab.get_description(e.code), e.score) for e in test_patient.elements]}")

    predictions = predictor.predict(test_patient, top_k=3)

    print("\nTop 3 predictions:")
    for pred in predictions:
        print(f"  {pred['rank']}. {pred['disease_name']} (ID: {pred['disease_id']}, Score: {pred['score']:.4f})")

    # Explain top prediction
    print("\n" + "=" * 50)
    print("Explanation for top prediction:")
    top_disease = diseases[0]  # For demo
    explanation = predictor.explain_prediction(test_patient, top_disease, top_n_elements=3)

    print(f"Disease: {explanation['disease_name']}")
    print(f"Matching elements: {explanation['num_matching_elements']}/{explanation['num_patient_elements']}")
    print("\nTop contributing elements:")
    for contrib in explanation['top_contributions']:
        print(f"  - {contrib['description']}")
        print(f"    Patient intensity: {contrib['patient_intensity']:.2f}")
        print(f"    Disease participation: {contrib['disease_participation']:.2f}")
        print(f"    Contribution: {contrib['contribution']:.3f}")

    print("\n" + "=" * 50)
    print("Inference demo completed!")
