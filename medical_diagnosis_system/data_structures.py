"""
Data structures for medical diagnosis system.
Handles diseases, patients, symptoms, and clinical signs.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
import numpy as np
import torch
from torch.utils.data import Dataset
from collections import defaultdict


@dataclass
class Element:
    """
    Represents a symptom or clinical sign.

    Attributes:
        code: Unique identifier for the element
        element_type: 'symptom' or 'signe' (clinical sign)
        score: Normalized score [0, 1] representing:
               - For disease: degree of participation in the disease
               - For patient: intensity reported by patient
    """
    code: str
    element_type: str  # 'symptom' or 'signe'
    score: float  # [0, 1]

    def __post_init__(self):
        assert self.element_type in ['symptom', 'signe'], \
            f"element_type must be 'symptom' or 'signe', got {self.element_type}"
        assert 0 <= self.score <= 1, \
            f"score must be in [0, 1], got {self.score}"


@dataclass
class Disease:
    """
    Represents a disease with its characteristic symptoms and clinical signs.

    Attributes:
        disease_id: Unique identifier
        name: Disease name
        elements: List of symptoms and clinical signs
        metadata: Additional information (category, ICD code, etc.)
    """
    disease_id: str
    name: str
    elements: List[Element]
    metadata: Dict = field(default_factory=dict)

    def to_sparse_vector(self, code_to_idx: Dict[str, int], vocab_size: int) -> np.ndarray:
        """
        Convert disease to sparse vector representation.

        Args:
            code_to_idx: Mapping from element code to vector index
            vocab_size: Total size of vocabulary (|E|)

        Returns:
            Sparse vector of shape (vocab_size,)
        """
        vector = np.zeros(vocab_size, dtype=np.float32)
        for elem in self.elements:
            if elem.code in code_to_idx:
                idx = code_to_idx[elem.code]
                vector[idx] = elem.score
        return vector

    def get_element_codes(self) -> Set[str]:
        """Get set of all element codes for this disease."""
        return {elem.code for elem in self.elements}

    def get_symptoms(self) -> List[Element]:
        """Get only symptoms."""
        return [e for e in self.elements if e.element_type == 'symptom']

    def get_signes(self) -> List[Element]:
        """Get only clinical signs."""
        return [e for e in self.elements if e.element_type == 'signe']


@dataclass
class Patient:
    """
    Represents a patient with reported symptoms and observed clinical signs.

    Attributes:
        patient_id: Unique identifier
        elements: List of symptoms and clinical signs
        true_disease_id: Ground truth disease (for training/evaluation)
        metadata: Additional information (age, sex, etc.)
    """
    patient_id: str
    elements: List[Element]
    true_disease_id: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    def to_sparse_vector(self, code_to_idx: Dict[str, int], vocab_size: int) -> np.ndarray:
        """
        Convert patient to sparse vector representation.

        Args:
            code_to_idx: Mapping from element code to vector index
            vocab_size: Total size of vocabulary (|E|)

        Returns:
            Sparse vector of shape (vocab_size,)
        """
        vector = np.zeros(vocab_size, dtype=np.float32)
        for elem in self.elements:
            if elem.code in code_to_idx:
                idx = code_to_idx[elem.code]
                vector[idx] = elem.score
        return vector

    def get_element_codes(self) -> Set[str]:
        """Get set of all element codes for this patient."""
        return {elem.code for elem in self.elements}


class Vocabulary:
    """
    Manages the vocabulary of all symptom and clinical sign codes.
    """
    def __init__(self):
        self.code_to_idx: Dict[str, int] = {}
        self.idx_to_code: Dict[int, str] = {}
        self.code_to_description: Dict[str, str] = {}

    def build_from_diseases(self, diseases: List[Disease]):
        """
        Build vocabulary from a list of diseases.

        Args:
            diseases: List of Disease objects
        """
        all_codes = set()
        for disease in diseases:
            all_codes.update(disease.get_element_codes())

        # Sort for deterministic ordering
        sorted_codes = sorted(all_codes)

        for idx, code in enumerate(sorted_codes):
            self.code_to_idx[code] = idx
            self.idx_to_code[idx] = code

    def add_descriptions(self, descriptions: Dict[str, str]):
        """
        Add human-readable descriptions for element codes.

        Args:
            descriptions: Mapping from code to description
        """
        self.code_to_description.update(descriptions)

    @property
    def size(self) -> int:
        """Get vocabulary size (|E|)."""
        return len(self.code_to_idx)

    def get_description(self, code: str) -> str:
        """Get description for a code."""
        return self.code_to_description.get(code, code)


class MedicalDataset(Dataset):
    """
    PyTorch Dataset for training the Two Towers model.

    Each sample is a triplet: (patient, positive_disease, negative_diseases)
    """
    def __init__(
        self,
        patients: List[Patient],
        diseases: List[Disease],
        vocabulary: Vocabulary,
        num_negatives: int = 10,
        negative_sampling: str = 'random'
    ):
        """
        Args:
            patients: List of patients with ground truth diseases
            diseases: List of all diseases
            vocabulary: Vocabulary object
            num_negatives: Number of negative samples per positive
            negative_sampling: 'random', 'hard', or 'semi_hard'
        """
        self.patients = patients
        self.diseases = diseases
        self.vocabulary = vocabulary
        self.num_negatives = num_negatives
        self.negative_sampling = negative_sampling

        # Create disease_id to disease object mapping
        self.disease_dict = {d.disease_id: d for d in diseases}

        # Pre-compute disease vectors
        self.disease_vectors = self._precompute_disease_vectors()

        # Filter patients with valid ground truth
        self.valid_patients = [
            p for p in patients
            if p.true_disease_id and p.true_disease_id in self.disease_dict
        ]

        print(f"Dataset initialized with {len(self.valid_patients)} valid patients, "
              f"{len(diseases)} diseases, vocabulary size: {vocabulary.size}")

    def _precompute_disease_vectors(self) -> torch.Tensor:
        """Pre-compute all disease vectors for efficient negative sampling."""
        vectors = []
        for disease in self.diseases:
            vec = disease.to_sparse_vector(
                self.vocabulary.code_to_idx,
                self.vocabulary.size
            )
            vectors.append(vec)
        return torch.FloatTensor(np.stack(vectors))

    def __len__(self) -> int:
        return len(self.valid_patients)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.

        Returns:
            Dictionary with:
                - patient_vector: Patient sparse vector
                - positive_vector: Positive disease vector
                - negative_vectors: Negative disease vectors (num_negatives,)
                - patient_id: Patient ID (for tracking)
                - positive_disease_id: Positive disease ID
        """
        patient = self.valid_patients[idx]

        # Get patient vector
        patient_vec = patient.to_sparse_vector(
            self.vocabulary.code_to_idx,
            self.vocabulary.size
        )

        # Get positive disease
        positive_disease = self.disease_dict[patient.true_disease_id]
        positive_vec = positive_disease.to_sparse_vector(
            self.vocabulary.code_to_idx,
            self.vocabulary.size
        )

        # Sample negative diseases
        negative_indices = self._sample_negatives(
            patient,
            positive_disease,
            self.num_negatives
        )
        negative_vecs = self.disease_vectors[negative_indices].numpy()

        return {
            'patient_vector': torch.FloatTensor(patient_vec),
            'positive_vector': torch.FloatTensor(positive_vec),
            'negative_vectors': torch.FloatTensor(negative_vecs),
            'patient_id': patient.patient_id,
            'positive_disease_id': positive_disease.disease_id,
        }

    def _sample_negatives(
        self,
        patient: Patient,
        positive_disease: Disease,
        num_negatives: int
    ) -> List[int]:
        """
        Sample negative diseases.

        Args:
            patient: Current patient
            positive_disease: Positive (correct) disease
            num_negatives: Number of negatives to sample

        Returns:
            List of indices into self.diseases
        """
        # Get index of positive disease
        positive_idx = next(
            i for i, d in enumerate(self.diseases)
            if d.disease_id == positive_disease.disease_id
        )

        # All possible negative indices
        all_indices = list(range(len(self.diseases)))
        all_indices.remove(positive_idx)

        if self.negative_sampling == 'random':
            # Random sampling
            negative_indices = np.random.choice(
                all_indices,
                size=min(num_negatives, len(all_indices)),
                replace=False
            )

        elif self.negative_sampling in ['hard', 'semi_hard']:
            # For hard negative mining, we'd need pre-computed similarities
            # For now, use random sampling (can be extended later)
            negative_indices = np.random.choice(
                all_indices,
                size=min(num_negatives, len(all_indices)),
                replace=False
            )

        else:
            raise ValueError(f"Unknown negative_sampling: {self.negative_sampling}")

        return negative_indices.tolist()


class DataAugmentation:
    """
    Data augmentation techniques for medical diagnosis.
    """
    @staticmethod
    def dropout_elements(
        patient: Patient,
        dropout_prob: float = 0.2,
        seed: Optional[int] = None
    ) -> Patient:
        """
        Randomly drop some elements (simulate missing symptoms).

        Args:
            patient: Original patient
            dropout_prob: Probability of dropping each element
            seed: Random seed for reproducibility

        Returns:
            New patient with some elements dropped
        """
        if seed is not None:
            np.random.seed(seed)

        kept_elements = [
            elem for elem in patient.elements
            if np.random.random() > dropout_prob
        ]

        # Ensure at least one element remains
        if not kept_elements:
            kept_elements = [np.random.choice(patient.elements)]

        return Patient(
            patient_id=f"{patient.patient_id}_aug_dropout",
            elements=kept_elements,
            true_disease_id=patient.true_disease_id,
            metadata=patient.metadata.copy()
        )

    @staticmethod
    def add_noise_to_scores(
        patient: Patient,
        noise_std: float = 0.1,
        seed: Optional[int] = None
    ) -> Patient:
        """
        Add Gaussian noise to element scores.

        Args:
            patient: Original patient
            noise_std: Standard deviation of noise
            seed: Random seed

        Returns:
            New patient with noisy scores
        """
        if seed is not None:
            np.random.seed(seed)

        noisy_elements = []
        for elem in patient.elements:
            noise = np.random.normal(0, noise_std)
            noisy_score = np.clip(elem.score + noise, 0.0, 1.0)
            noisy_elements.append(Element(
                code=elem.code,
                element_type=elem.element_type,
                score=noisy_score
            ))

        return Patient(
            patient_id=f"{patient.patient_id}_aug_noise",
            elements=noisy_elements,
            true_disease_id=patient.true_disease_id,
            metadata=patient.metadata.copy()
        )


def load_diseases_from_dict(data: List[Dict]) -> List[Disease]:
    """
    Load diseases from a list of dictionaries.

    Expected format:
    [
        {
            'disease_id': 'D001',
            'name': 'Diabetes Type 1',
            'elements': [
                {'code': 'S001', 'type': 'symptom', 'score': 0.9},
                {'code': 'SG001', 'type': 'signe', 'score': 0.8},
                ...
            ],
            'metadata': {...}
        },
        ...
    ]
    """
    diseases = []
    for d in data:
        elements = [
            Element(
                code=e['code'],
                element_type=e['type'],
                score=float(e['score'])
            )
            for e in d.get('elements', [])
        ]

        disease = Disease(
            disease_id=d['disease_id'],
            name=d['name'],
            elements=elements,
            metadata=d.get('metadata', {})
        )
        diseases.append(disease)

    return diseases


def load_patients_from_dict(data: List[Dict]) -> List[Patient]:
    """
    Load patients from a list of dictionaries.

    Expected format:
    [
        {
            'patient_id': 'P001',
            'elements': [
                {'code': 'S001', 'type': 'symptom', 'score': 0.7},
                ...
            ],
            'true_disease_id': 'D001',  # Optional for training
            'metadata': {...}
        },
        ...
    ]
    """
    patients = []
    for p in data:
        elements = [
            Element(
                code=e['code'],
                element_type=e['type'],
                score=float(e['score'])
            )
            for e in p.get('elements', [])
        ]

        patient = Patient(
            patient_id=p['patient_id'],
            elements=elements,
            true_disease_id=p.get('true_disease_id'),
            metadata=p.get('metadata', {})
        )
        patients.append(patient)

    return patients


if __name__ == '__main__':
    # Example usage
    print("Example: Creating sample data structures")

    # Create sample disease
    disease = Disease(
        disease_id='D001',
        name='Type 1 Diabetes',
        elements=[
            Element(code='S001', element_type='symptom', score=0.9),  # polyuria
            Element(code='S002', element_type='symptom', score=0.85), # polydipsia
            Element(code='SG001', element_type='signe', score=0.8),   # hyperglycemia
        ],
        metadata={'category': 'Endocrine'}
    )

    # Create sample patient
    patient = Patient(
        patient_id='P001',
        elements=[
            Element(code='S001', element_type='symptom', score=0.8),
            Element(code='S002', element_type='symptom', score=0.7),
        ],
        true_disease_id='D001',
        metadata={'age': 25, 'sex': 'M'}
    )

    # Create vocabulary
    vocab = Vocabulary()
    vocab.build_from_diseases([disease])
    vocab.add_descriptions({
        'S001': 'Polyuria (excessive urination)',
        'S002': 'Polydipsia (excessive thirst)',
        'SG001': 'Hyperglycemia (high blood sugar)'
    })

    print(f"\nDisease: {disease.name}")
    print(f"  Elements: {len(disease.elements)}")
    print(f"  Vector shape: {disease.to_sparse_vector(vocab.code_to_idx, vocab.size).shape}")

    print(f"\nPatient: {patient.patient_id}")
    print(f"  Elements: {len(patient.elements)}")
    print(f"  True disease: {patient.true_disease_id}")

    print(f"\nVocabulary size: {vocab.size}")
    for code, idx in vocab.code_to_idx.items():
        print(f"  {code} ({idx}): {vocab.get_description(code)}")
