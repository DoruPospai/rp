# Sistem de Diagnostic Medical cu Arhitectura Two Towers

Implementare completă a modelului matematic pentru matching pacient-boală folosind neural networks și cosine similarity în spațiu latent.

## 📋 Descriere

Acest sistem implementează arhitectura **Two Towers (Dual Encoder)** pentru a identifica cele mai probabile boli ale unui pacient pe baza simptomelor și semnelor clinice raportate.

### Caracteristici Principale

- ✅ **Arhitectură Two Towers**: Encodere separate pentru pacienți și boli
- ✅ **Spațiu latent compact**: Reducere dimensională cu embeddings de 128-512 dimensiuni
- ✅ **Similaritate cosinus**: Matching rapid și eficient în spațiul latent
- ✅ **Loss functions**: InfoNCE și Triplet Loss pentru contrastive learning
- ✅ **Inference rapidă**: Pre-computare embeddings pentru toate bolile
- ✅ **Explainability**: Identificarea elementelor care contribuie la diagnostic
- ✅ **Scalabilitate**: O(N · d_latent) pentru N boli, foarte rapid pentru N=3000

## 🏗️ Structura Proiectului

```
medical_diagnosis_system/
├── data_structures.py      # Clase pentru Disease, Patient, Vocabulary, Dataset
├── two_towers_model.py     # Implementarea modelului neural Two Towers
├── training.py             # Pipeline de antrenare
├── inference.py            # Pipeline de predicție și evaluare
├── requirements.txt        # Dependențe Python
└── README.md              # Documentație
```

## 📚 Documentație Matematică

Pentru fundamentele matematice complete, consultați: **[MODEL_MATEMATIC.md](../MODEL_MATEMATIC.md)**

Documentul conține:
- Formularea matematică a problemei
- Arhitectura detaliată a modelului
- Funcțiile de loss (InfoNCE, Triplet)
- Pipeline de training și inference
- Tratarea deviațiilor și incertitudinii
- Metrici de evaluare

## 🚀 Instalare

```bash
# Instalare dependențe
pip install -r requirements.txt

# Pentru GPU support (opțional)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 📊 Format Date

### 1. Dataset Boli

Format JSON:
```json
[
  {
    "disease_id": "D001",
    "name": "Diabetes Type 1",
    "elements": [
      {"code": "S001", "type": "symptom", "score": 0.9},
      {"code": "S002", "type": "symptom", "score": 0.85},
      {"code": "SG001", "type": "signe", "score": 0.8}
    ],
    "metadata": {"category": "Endocrine", "icd10": "E10"}
  }
]
```

### 2. Dataset Pacienți

Format JSON:
```json
[
  {
    "patient_id": "P001",
    "elements": [
      {"code": "S001", "type": "symptom", "score": 0.8},
      {"code": "S002", "type": "symptom", "score": 0.7}
    ],
    "true_disease_id": "D001",
    "metadata": {"age": 25, "sex": "M"}
  }
]
```

### 3. Dicționar Coduri (Opțional)

```json
{
  "S001": "Polyuria (excessive urination)",
  "S002": "Polydipsia (excessive thirst)",
  "SG001": "Hyperglycemia (high blood sugar)"
}
```

## 🎯 Utilizare

### 1. Încărcarea Datelor

```python
from data_structures import (
    load_diseases_from_dict,
    load_patients_from_dict,
    Vocabulary
)
import json

# Încărcare boli
with open('diseases.json', 'r') as f:
    diseases_data = json.load(f)
diseases = load_diseases_from_dict(diseases_data)

# Încărcare pacienți
with open('patients.json', 'r') as f:
    patients_data = json.load(f)
patients = load_patients_from_dict(patients_data)

# Creare vocabular
vocab = Vocabulary()
vocab.build_from_diseases(diseases)

# Adăugare descrieri (opțional)
with open('code_descriptions.json', 'r') as f:
    descriptions = json.load(f)
vocab.add_descriptions(descriptions)

print(f"Loaded {len(diseases)} diseases")
print(f"Loaded {len(patients)} patients")
print(f"Vocabulary size: {vocab.size}")
```

### 2. Antrenare Model

```python
from training import (
    Trainer,
    train_test_split_patients,
    create_data_loaders
)
from two_towers_model import create_model

# Split date
train_patients, val_patients, test_patients = train_test_split_patients(
    patients,
    train_ratio=0.7,
    val_ratio=0.15,
    seed=42
)

# Creare data loaders
train_loader, val_loader = create_data_loaders(
    train_patients=train_patients,
    val_patients=val_patients,
    diseases=diseases,
    vocabulary=vocab,
    batch_size=64,
    num_negatives=10,
    num_workers=4
)

# Creare model
model = create_model(
    vocab_size=vocab.size,
    latent_dim=256,
    architecture='default'  # sau 'small', 'large', 'xl'
)

# Creare trainer
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn='infonce',  # sau 'triplet'
    temperature=0.07,
    learning_rate=1e-3,
    weight_decay=1e-4,
    device='cuda',  # sau 'cpu'
    checkpoint_dir='./checkpoints'
)

# Antrenare
trainer.train(
    num_epochs=100,
    early_stopping_patience=10,
    save_best=True
)

# Vizualizare istoric
trainer.plot_history(save_path='training_history.png')
```

### 3. Predicție (Inference)

```python
from inference import DiagnosisPredictor, load_model_from_checkpoint
from data_structures import Patient, Element

# Încărcare model antrenat
model = load_model_from_checkpoint(
    checkpoint_path='./checkpoints/best_model.pt',
    device='cuda'
)

# Creare predictor
predictor = DiagnosisPredictor(
    model=model,
    diseases=diseases,
    vocabulary=vocab,
    device='cuda'
)

# Creare pacient
patient = Patient(
    patient_id='P_NEW',
    elements=[
        Element(code='S001', element_type='symptom', score=0.8),
        Element(code='S002', element_type='symptom', score=0.7),
        Element(code='SG001', element_type='signe', score=0.9),
    ]
)

# Predicție Top-10 boli
predictions = predictor.predict(patient, top_k=10)

for pred in predictions:
    print(f"{pred['rank']}. {pred['disease_name']}")
    print(f"   Similarity: {pred['score']:.4f}")
    print(f"   ID: {pred['disease_id']}\n")
```

### 4. Explicarea Predicțiilor

```python
# Explicație pentru top predicție
top_disease = diseases[0]  # sau găsește după ID
explanation = predictor.explain_prediction(
    patient=patient,
    disease=top_disease,
    top_n_elements=5
)

print(f"Disease: {explanation['disease_name']}")
print(f"Match ratio: {explanation['match_ratio']:.2%}")
print("\nTop contributing elements:")

for contrib in explanation['top_contributions']:
    print(f"  - {contrib['description']}")
    print(f"    Patient intensity: {contrib['patient_intensity']:.2f}")
    print(f"    Disease score: {contrib['disease_participation']:.2f}")
    print(f"    Contribution: {contrib['contribution']:.3f}\n")
```

### 5. Evaluare Model

```python
# Evaluare pe test set
metrics = predictor.evaluate_predictions(
    patients=test_patients,
    k_values=[1, 5, 10, 20, 50]
)

print("Evaluation Metrics:")
for metric, value in metrics.items():
    if metric.startswith('recall'):
        print(f"  {metric}: {value:.2%}")
    elif metric in ['mrr', 'map']:
        print(f"  {metric.upper()}: {value:.4f}")
```

### 6. Predicție Batch (Multiple Patients)

```python
# Predicții pentru multiple pacienți simultan
batch_predictions = predictor.predict_batch(
    patients=test_patients[:100],
    top_k=10
)

for i, predictions in enumerate(batch_predictions):
    patient_id = test_patients[i].patient_id
    top_disease = predictions[0]
    print(f"{patient_id}: {top_disease['disease_name']} (score: {top_disease['score']:.4f})")
```

## 🔧 Configurare Hyperparametri

### Arhitecturi Predefinite

```python
# Small: Pentru teste rapide sau date limitate
model = create_model(vocab_size, architecture='small')
# Hidden: (512,), Latent: 128, Params: ~5M

# Default: Balansat pentru production
model = create_model(vocab_size, architecture='default')
# Hidden: (1024, 512), Latent: 256, Params: ~15M

# Large: Pentru date abundente și performanță maximă
model = create_model(vocab_size, architecture='large')
# Hidden: (2048, 1024, 512), Latent: 512, Params: ~40M

# XL: Pentru cercetare și datasets foarte mari
model = create_model(vocab_size, architecture='xl')
# Hidden: (4096, 2048, 1024), Latent: 1024, Params: ~80M
```

### Parametri Loss Function

```python
# InfoNCE (recomandat)
trainer = Trainer(
    ...,
    loss_fn='infonce',
    temperature=0.07  # Range: 0.05-0.1
                      # Mai mic = contraste mai dure
)

# Triplet Loss
trainer = Trainer(
    ...,
    loss_fn='triplet',
    margin=0.3  # Range: 0.2-0.5
                # Mai mare = separare mai strictă
)
```

### Parametri Training

```python
trainer = Trainer(
    ...,
    learning_rate=1e-3,      # Start: 1e-3, apoi decay
    weight_decay=1e-4,       # L2 regularization
    batch_size=64,           # 32-128 în funcție de GPU
    num_negatives=10,        # 5-20 negatives per positive
)
```

## 📈 Metrici de Performanță

### Metrici Implementate

1. **Recall@K**: Proporția de cazuri unde diagnosticul corect este în top-K
   - Recall@1: Acuratețe strict (diagnostic corect pe poziția 1)
   - Recall@5: Diagnostic în top 5
   - Recall@10: Diagnostic în top 10

2. **Mean Reciprocal Rank (MRR)**: Reciproca poziției medii a diagnosticului corect
   - MRR = 1 → Toate diagnosticele pe poziția 1
   - MRR = 0.5 → Poziție medie ~2

3. **Mean Average Precision (MAP)**: Precizie medie pentru ranking

### Interpretare Rezultate

```
Bune rezultate pentru deployment:
- Recall@1 > 70%
- Recall@5 > 90%
- Recall@10 > 95%
- MRR > 0.8
```

## 🎨 Extinderi Posibile

### 1. Atenție pentru Simptome

```python
# În two_towers_model.py, adaugă:
class AttentionTower(nn.Module):
    # Implementare cu self-attention pentru a ponderea simptomele
    pass
```

### 2. Multi-Modal (Date Adiționale)

```python
# Extinde Patient cu:
patient = Patient(
    ...,
    metadata={
        'age': 45,
        'sex': 'F',
        'lab_results': {...},
        'medical_history': {...}
    }
)
```

### 3. Approximate Nearest Neighbors (FAISS)

Pentru baze de date foarte mari (N > 100,000):

```python
import faiss

# Build FAISS index
index = faiss.IndexFlatIP(latent_dim)
index.add(disease_embeddings.cpu().numpy())

# Fast search
D, I = index.search(patient_embedding.cpu().numpy(), k=100)
```

### 4. Active Learning

Identifică cazuri incerte pentru review de experți:

```python
predictions = predictor.predict(patient, top_k=10)

# Low confidence = scoruri apropiate
top_score = predictions[0]['score']
second_score = predictions[1]['score']

if top_score - second_score < 0.1:
    print("⚠️ Incertitudine ridicată - review manual recomandat")
```

## 🐛 Troubleshooting

### 1. Out of Memory (OOM)

```python
# Reduce batch size
batch_size=16  # în loc de 64

# Sau reduce dimensiunea modelului
model = create_model(vocab_size, architecture='small')

# Sau folosește gradient accumulation
# (implementează în training.py)
```

### 2. Training Instabil

```python
# Reduce learning rate
learning_rate=1e-4

# Increase gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)

# Reduce temperature (InfoNCE)
temperature=0.05
```

### 3. Overfitting

```python
# Increase dropout
dropout=0.3

# Increase weight decay
weight_decay=1e-3

# Data augmentation
from data_structures import DataAugmentation
augmented_patients = [
    DataAugmentation.dropout_elements(p, dropout_prob=0.2)
    for p in train_patients
]
```

## 📄 Licență

Acest cod este furnizat ca exemplu de implementare a modelului matematic descris în MODEL_MATEMATIC.md.

## 🤝 Contribuții

Pentru îmbunătățiri sau bug reports, vă rugăm să deschideți un issue sau pull request.

## 📧 Contact

Pentru întrebări despre implementare sau model matematic, consultați documentația tehnică din MODEL_MATEMATIC.md.

---

**Următorii pași:**

1. ✅ Adaptați data loaders la formatul dumneavoastră specific de date
2. ✅ Antrenați modelul pe dataset-ul complet de ~3000 boli
3. ✅ Evaluați pe test set și ajustați hyperparametrii
4. ✅ Deploy pentru inference real-time
5. ✅ Monitorizați performanța și colectați feedback medical
