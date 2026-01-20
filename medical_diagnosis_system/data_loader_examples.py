"""
Examples for loading disease and patient data from various formats.

Supports:
- CSV files
- JSON files
- Pandas DataFrames
- Custom formats
"""

import json
import csv
from typing import List, Dict
from pathlib import Path
import pandas as pd

from data_structures import Disease, Patient, Element, Vocabulary


class DataLoader:
    """
    Flexible data loader for diseases and patients from various formats.
    """

    @staticmethod
    def load_diseases_from_csv(filepath: str) -> List[Disease]:
        """
        Load diseases from CSV file.

        Expected CSV format:
        disease_id,disease_name,element_code,element_type,element_score,metadata
        D001,Diabetes Type 1,S001,symptom,0.9,"{""category"":""Endocrine""}"
        D001,Diabetes Type 1,S002,symptom,0.85,"{""category"":""Endocrine""}"
        D002,Hypertension,S010,symptom,0.7,"{""category"":""Cardiovascular""}"

        Multiple rows per disease (one per element).
        """
        # Read CSV
        df = pd.read_csv(filepath)

        # Group by disease
        diseases_dict = {}

        for _, row in df.iterrows():
            disease_id = row['disease_id']

            if disease_id not in diseases_dict:
                # Parse metadata (JSON string)
                try:
                    metadata = json.loads(row.get('metadata', '{}'))
                except:
                    metadata = {}

                diseases_dict[disease_id] = {
                    'disease_id': disease_id,
                    'name': row['disease_name'],
                    'elements': [],
                    'metadata': metadata
                }

            # Add element
            element = Element(
                code=row['element_code'],
                element_type=row['element_type'],
                score=float(row['element_score'])
            )
            diseases_dict[disease_id]['elements'].append(element)

        # Convert to Disease objects
        diseases = [
            Disease(
                disease_id=d['disease_id'],
                name=d['name'],
                elements=d['elements'],
                metadata=d['metadata']
            )
            for d in diseases_dict.values()
        ]

        print(f"Loaded {len(diseases)} diseases from {filepath}")
        return diseases

    @staticmethod
    def load_diseases_from_json(filepath: str) -> List[Disease]:
        """
        Load diseases from JSON file.

        Expected format:
        [
          {
            "disease_id": "D001",
            "name": "Diabetes Type 1",
            "elements": [
              {"code": "S001", "type": "symptom", "score": 0.9},
              ...
            ],
            "metadata": {...}
          },
          ...
        ]
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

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

        print(f"Loaded {len(diseases)} diseases from {filepath}")
        return diseases

    @staticmethod
    def load_diseases_from_wide_format_csv(filepath: str) -> List[Disease]:
        """
        Load diseases from wide-format CSV.

        Expected format (one disease per row, multiple element columns):
        disease_id,disease_name,S001_score,S002_score,S003_score,...,category
        D001,Diabetes Type 1,0.9,0.85,0.8,...,Endocrine
        D002,Hypertension,0.0,0.0,0.7,...,Cardiovascular

        Element codes are column names ending with '_score'.
        Score of 0 means element is not present.
        """
        df = pd.read_csv(filepath)

        # Identify element columns (ending with '_score')
        element_columns = [col for col in df.columns if col.endswith('_score')]

        diseases = []

        for _, row in df.iterrows():
            disease_id = row['disease_id']
            disease_name = row['disease_name']

            # Extract elements
            elements = []
            for col in element_columns:
                score = float(row[col])
                if score > 0:  # Only include if present
                    # Extract code from column name (e.g., 'S001_score' -> 'S001')
                    code = col.replace('_score', '')

                    # Determine type (assume 'S' = symptom, 'SG' = signe)
                    element_type = 'signe' if code.startswith('SG') else 'symptom'

                    elements.append(Element(
                        code=code,
                        element_type=element_type,
                        score=score
                    ))

            # Metadata (all non-standard columns)
            metadata_cols = [
                col for col in df.columns
                if col not in ['disease_id', 'disease_name'] and not col.endswith('_score')
            ]
            metadata = {col: row[col] for col in metadata_cols if pd.notna(row[col])}

            disease = Disease(
                disease_id=disease_id,
                name=disease_name,
                elements=elements,
                metadata=metadata
            )
            diseases.append(disease)

        print(f"Loaded {len(diseases)} diseases from {filepath}")
        return diseases

    @staticmethod
    def load_patients_from_csv(filepath: str) -> List[Patient]:
        """
        Load patients from CSV file.

        Expected format:
        patient_id,element_code,element_type,element_score,true_disease_id,metadata
        P001,S001,symptom,0.8,D001,"{""age"":25,""sex"":""M""}"
        P001,S002,symptom,0.7,D001,"{""age"":25,""sex"":""M""}"
        P002,S010,symptom,0.6,D002,"{""age"":45,""sex"":""F""}"

        Multiple rows per patient (one per element).
        """
        df = pd.read_csv(filepath)

        # Group by patient
        patients_dict = {}

        for _, row in df.iterrows():
            patient_id = row['patient_id']

            if patient_id not in patients_dict:
                # Parse metadata
                try:
                    metadata = json.loads(row.get('metadata', '{}'))
                except:
                    metadata = {}

                patients_dict[patient_id] = {
                    'patient_id': patient_id,
                    'elements': [],
                    'true_disease_id': row.get('true_disease_id'),
                    'metadata': metadata
                }

            # Add element
            element = Element(
                code=row['element_code'],
                element_type=row['element_type'],
                score=float(row['element_score'])
            )
            patients_dict[patient_id]['elements'].append(element)

        # Convert to Patient objects
        patients = [
            Patient(
                patient_id=p['patient_id'],
                elements=p['elements'],
                true_disease_id=p.get('true_disease_id'),
                metadata=p['metadata']
            )
            for p in patients_dict.values()
        ]

        print(f"Loaded {len(patients)} patients from {filepath}")
        return patients

    @staticmethod
    def load_patients_from_json(filepath: str) -> List[Patient]:
        """
        Load patients from JSON file.

        Expected format:
        [
          {
            "patient_id": "P001",
            "elements": [
              {"code": "S001", "type": "symptom", "score": 0.8},
              ...
            ],
            "true_disease_id": "D001",
            "metadata": {"age": 25, "sex": "M"}
          },
          ...
        ]
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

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

        print(f"Loaded {len(patients)} patients from {filepath}")
        return patients

    @staticmethod
    def load_code_descriptions_from_csv(filepath: str) -> Dict[str, str]:
        """
        Load element code descriptions from CSV.

        Expected format:
        code,description
        S001,Polyuria (excessive urination)
        S002,Polydipsia (excessive thirst)
        SG001,Hyperglycemia (high blood sugar)
        """
        df = pd.read_csv(filepath)

        descriptions = dict(zip(df['code'], df['description']))

        print(f"Loaded {len(descriptions)} code descriptions from {filepath}")
        return descriptions

    @staticmethod
    def save_diseases_to_json(diseases: List[Disease], filepath: str):
        """
        Save diseases to JSON file.
        """
        data = []
        for disease in diseases:
            d = {
                'disease_id': disease.disease_id,
                'name': disease.name,
                'elements': [
                    {
                        'code': e.code,
                        'type': e.element_type,
                        'score': e.score
                    }
                    for e in disease.elements
                ],
                'metadata': disease.metadata
            }
            data.append(d)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(diseases)} diseases to {filepath}")

    @staticmethod
    def save_patients_to_json(patients: List[Patient], filepath: str):
        """
        Save patients to JSON file.
        """
        data = []
        for patient in patients:
            p = {
                'patient_id': patient.patient_id,
                'elements': [
                    {
                        'code': e.code,
                        'type': e.element_type,
                        'score': e.score
                    }
                    for e in patient.elements
                ],
                'true_disease_id': patient.true_disease_id,
                'metadata': patient.metadata
            }
            data.append(p)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(patients)} patients to {filepath}")


def create_sample_datasets(output_dir: str = './sample_data'):
    """
    Create sample datasets in various formats for testing.
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Sample diseases
    diseases = [
        Disease(
            disease_id='D001',
            name='Type 1 Diabetes',
            elements=[
                Element('S001', 'symptom', 0.9),
                Element('S002', 'symptom', 0.85),
                Element('S003', 'symptom', 0.8),
                Element('SG001', 'signe', 0.95),
            ],
            metadata={'category': 'Endocrine', 'icd10': 'E10'}
        ),
        Disease(
            disease_id='D002',
            name='Hypertension',
            elements=[
                Element('S010', 'symptom', 0.7),
                Element('S011', 'symptom', 0.65),
                Element('SG010', 'signe', 0.95),
            ],
            metadata={'category': 'Cardiovascular', 'icd10': 'I10'}
        ),
        Disease(
            disease_id='D003',
            name='Influenza',
            elements=[
                Element('S020', 'symptom', 0.85),
                Element('S021', 'symptom', 0.8),
                Element('S022', 'symptom', 0.75),
                Element('SG020', 'signe', 0.7),
            ],
            metadata={'category': 'Infectious', 'icd10': 'J11'}
        )
    ]

    # Sample patients
    patients = [
        Patient(
            patient_id='P001',
            elements=[
                Element('S001', 'symptom', 0.8),
                Element('S002', 'symptom', 0.7),
                Element('SG001', 'signe', 0.9),
            ],
            true_disease_id='D001',
            metadata={'age': 25, 'sex': 'M'}
        ),
        Patient(
            patient_id='P002',
            elements=[
                Element('S010', 'symptom', 0.6),
                Element('SG010', 'signe', 0.85),
            ],
            true_disease_id='D002',
            metadata={'age': 45, 'sex': 'F'}
        )
    ]

    # Save as JSON
    DataLoader.save_diseases_to_json(diseases, output_path / 'diseases.json')
    DataLoader.save_patients_to_json(patients, output_path / 'patients.json')

    # Save code descriptions
    descriptions = {
        'S001': 'Polyuria (excessive urination)',
        'S002': 'Polydipsia (excessive thirst)',
        'S003': 'Weight loss',
        'SG001': 'Hyperglycemia (high blood sugar)',
        'S010': 'Headache',
        'S011': 'Dizziness',
        'SG010': 'Elevated blood pressure',
        'S020': 'Fever',
        'S021': 'Cough',
        'S022': 'Fatigue',
        'SG020': 'Elevated body temperature',
    }

    with open(output_path / 'code_descriptions.json', 'w', encoding='utf-8') as f:
        json.dump(descriptions, f, indent=2, ensure_ascii=False)

    # Create CSV format (long format)
    with open(output_path / 'diseases.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['disease_id', 'disease_name', 'element_code', 'element_type', 'element_score', 'metadata'])

        for disease in diseases:
            metadata_json = json.dumps(disease.metadata)
            for elem in disease.elements:
                writer.writerow([
                    disease.disease_id,
                    disease.name,
                    elem.code,
                    elem.element_type,
                    elem.score,
                    metadata_json
                ])

    with open(output_path / 'patients.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['patient_id', 'element_code', 'element_type', 'element_score', 'true_disease_id', 'metadata'])

        for patient in patients:
            metadata_json = json.dumps(patient.metadata)
            for elem in patient.elements:
                writer.writerow([
                    patient.patient_id,
                    elem.code,
                    elem.element_type,
                    elem.score,
                    patient.true_disease_id,
                    metadata_json
                ])

    with open(output_path / 'code_descriptions.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['code', 'description'])
        for code, desc in descriptions.items():
            writer.writerow([code, desc])

    print(f"\n✓ Sample datasets created in {output_path}/")
    print("  - diseases.json / diseases.csv")
    print("  - patients.json / patients.csv")
    print("  - code_descriptions.json / code_descriptions.csv")


if __name__ == '__main__':
    print("Data Loader Examples")
    print("=" * 50)

    # Create sample datasets
    create_sample_datasets('./sample_data')

    print("\n" + "=" * 50)
    print("Testing data loaders...")

    # Test JSON loading
    print("\n1. Loading from JSON:")
    diseases = DataLoader.load_diseases_from_json('./sample_data/diseases.json')
    patients = DataLoader.load_patients_from_json('./sample_data/patients.json')

    # Test CSV loading
    print("\n2. Loading from CSV:")
    diseases_csv = DataLoader.load_diseases_from_csv('./sample_data/diseases.csv')
    patients_csv = DataLoader.load_patients_from_csv('./sample_data/patients.csv')

    # Test code descriptions
    print("\n3. Loading code descriptions:")
    descriptions = DataLoader.load_code_descriptions_from_csv('./sample_data/code_descriptions.csv')

    # Build vocabulary
    print("\n4. Building vocabulary:")
    vocab = Vocabulary()
    vocab.build_from_diseases(diseases)
    vocab.add_descriptions(descriptions)

    print(f"   Vocabulary size: {vocab.size}")
    print("   Sample codes:")
    for code in list(vocab.code_to_idx.keys())[:5]:
        print(f"     {code}: {vocab.get_description(code)}")

    print("\n✓ All data loaders working correctly!")
    print("\nYou can now adapt these loaders to your specific data format.")
