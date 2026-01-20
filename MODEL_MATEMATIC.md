# Model Matematic: Diagnostic Medical cu Arhitectura Two Towers

## 1. Formularea Problemei

### 1.1 Contexte și Obiectiv

Fie:
- **D** = {d₁, d₂, ..., d_N} mulțimea de N ≈ 3000 boli din baza de date
- **P** = profil pacient caracterizat de simptome și semne clinice

**Obiectiv**: Găsirea bolii d* ∈ D care maximizează similaritatea cu P:

```
d* = argmax_{d ∈ D} sim(P, d)
```

unde sim(·,·) este o funcție de similaritate în spațiul latent învățat.

### 1.2 Reprezentarea Datelor

#### Boală (Disease)
Fiecare boală d_i este reprezentată ca o mulțime de triplete:

```
d_i = {(e_ij, t_ij, s_ij) | j = 1...m_i}
```

unde:
- **e_ij** ∈ E = cod element (simptom sau semn clinic)
- **t_ij** ∈ {symptom, signe} = tip element
- **s_ij** ∈ [0, 1] = scor normalizat (grad de participare)

#### Pacient
Profilul pacient P este reprezentat similar:

```
P = {(e_k, t_k, i_k) | k = 1...m_P}
```

unde:
- **e_k** = cod element observat la pacient
- **t_k** = tip element
- **i_k** ∈ [0, 1] = intensitate normalizată raportată de pacient

### 1.3 Reprezentare Vectorială (Sparse)

Pentru implementare computațională, transformăm în vectori sparși:

```
V_disease ∈ ℝ^|E| : V_disease[e_ij] = s_ij
V_patient ∈ ℝ^|E| : V_patient[e_k] = i_k
```

Dimensiunea |E| poate fi foarte mare (mii de coduri posibile), deci reprezentarea sparse este esențială.

## 2. Arhitectura Two Towers (Dual Encoder)

### 2.1 Principiul Arhitectural

Arhitectura Two Towers constă în două rețele neuronale independente (turnuri) care proiectează inputurile în același spațiu latent de dimensiune redusă:

```
Tower_patient: ℝ^|E| → ℝ^d_latent
Tower_disease: ℝ^|E| → ℝ^d_latent
```

unde d_latent << |E| (ex: 128, 256, 512 dimensiuni).

### 2.2 Tower Patient (Encoder Pacient)

```
Input: V_patient ∈ ℝ^|E| (sparse)
       ↓
Embedding Layer: Linear(|E|, d₁)
       ↓
z₁ = ReLU(W₁ · V_patient + b₁)
       ↓
Hidden Layer: Linear(d₁, d₂)
       ↓
z₂ = ReLU(W₂ · z₁ + b₂)
       ↓
Projection Layer: Linear(d₂, d_latent)
       ↓
h_patient = W₃ · z₂ + b₃
       ↓
Output: h_patient_norm = h_patient / ||h_patient||₂
```

**Normalizare L2**: Crucială pentru similaritatea cosinus.

### 2.3 Tower Disease (Encoder Boală)

```
Input: V_disease ∈ ℝ^|E| (sparse)
       ↓
Embedding Layer: Linear(|E|, d₁')
       ↓
z₁' = ReLU(W₁' · V_disease + b₁')
       ↓
Hidden Layer: Linear(d₁', d₂')
       ↓
z₂' = ReLU(W₂' · z₁' + b₂')
       ↓
Projection Layer: Linear(d₂', d_latent)
       ↓
h_disease = W₃' · z₂' + b₃'
       ↓
Output: h_disease_norm = h_disease / ||h_disease||₂
```

**Note**:
- Dimensiunile (d₁, d₂) pot diferi de (d₁', d₂')
- Spațiul latent final trebuie să fie același: d_latent
- Ponderile W sunt complet independente între turnuri

### 2.4 Arhitectura Completă cu Atenție (Opțional Avansată)

Pentru a captura importanța relativă a simptomelor:

```
Tower cu Atenție:

Input: {(e_ij, s_ij)}
       ↓
Embed each element: emb_j = Embed(e_ij)
       ↓
Weighted by score: weighted_j = s_ij · emb_j
       ↓
Self-Attention: α_j = softmax(Q·K^T/√d_k)
       ↓
Context: c = Σ_j α_j · weighted_j
       ↓
Feed-forward layers → h_norm
```

## 3. Similaritatea Cosinus în Spațiul Latent

### 3.1 Definiție

După proiectarea în spațiul latent normalizat:

```
sim(P, d_i) = cos(h_patient, h_disease_i) = h_patient^T · h_disease_i
```

Datorită normalizării L2:
```
||h_patient||₂ = 1
||h_disease_i||₂ = 1
```

Rezultă:
```
sim(P, d_i) ∈ [-1, 1]
```

- **sim = 1**: similaritate perfectă
- **sim = 0**: ortogonali (necorelați)
- **sim = -1**: complet opuși

### 3.2 Proprietăți Matematice

1. **Simetrie**: cos(a, b) = cos(b, a)
2. **Independență de magnitudine**: Doar direcția contează
3. **Eficiență computațională**: O(d_latent) pentru un produs scalar

## 4. Funcția de Loss și Optimizare

### 4.1 Contrastive Loss (Triplet Loss)

Pentru antrenare, avem nevoie de triplete (anchor, positive, negative):

```
Triplet = (P, d_pos, d_neg)
```

unde:
- **P**: profil pacient (anchor)
- **d_pos**: boală corectă (diagnostic)
- **d_neg**: boală incorectă (sampled)

**Funcția de loss triplet**:

```
L_triplet = max(0, margin + sim(P, d_neg) - sim(P, d_pos))
```

sau echivalent:

```
L_triplet = max(0, margin - cos(h_P, h_pos) + cos(h_P, h_neg))
```

**Parametru**: margin ∈ [0.1, 0.5] (tipic 0.2-0.3)

### 4.2 InfoNCE Loss (Noise Contrastive Estimation)

Alternativ, pentru batch training mai eficient:

```
L_InfoNCE = -log( exp(sim(P, d_pos)/τ) / Σ_{i=1}^K exp(sim(P, d_i)/τ) )
```

unde:
- **τ**: temperatură (hyperparametru, tipic 0.07-0.1)
- **K**: număr de exemple negative în batch
- Suma include d_pos și K-1 d_neg

**Interpretare**: Maximizează probabilitatea de a selecta d_pos dintre K candidați.

### 4.3 Loss cu Ponderare (Weighted Loss)

Pentru a trata deviațiile în date (clase rare, scoruri zgomot):

```
L_weighted = w_sample · L_base
```

unde:

```
w_sample = {
    w_rare      dacă boala este rară (< 1% din dataset)
    w_common    altfel
}
```

### 4.4 Regularizare

**L2 Regularization**:
```
L_total = L_contrastive + λ₁ · (||W_patient||²_F + ||W_disease||²_F)
```

**Dropout** în layere:
```
z = Dropout(ReLU(W·x + b), p=0.1-0.3)
```

**Batch Normalization**:
```
z_norm = BN(W·x + b)
```

### 4.5 Optimizare

**Adam Optimizer**:
```
θ_{t+1} = θ_t - α · m̂_t / (√v̂_t + ε)
```

unde:
- **m̂_t**: momentum estimate (β₁ = 0.9)
- **v̂_t**: variance estimate (β₂ = 0.999)
- **α**: learning rate (typic 1e-4 to 1e-3)

**Learning Rate Schedule**:
```
α_t = α_0 · min(1, t/warmup_steps) · decay_factor^epoch
```

## 5. Training Pipeline

### 5.1 Generarea Exemplelor de Antrenare

**Positive Pairs**: (Pacient, Diagnostic Confirmat)

**Negative Sampling Strategies**:

1. **Random Sampling**:
   ```
   d_neg ~ Uniform(D \ {d_pos})
   ```

2. **Hard Negative Mining**:
   ```
   d_neg = argmax_{d ∈ D \ {d_pos}} sim(P, d)
   ```
   (bolile cele mai similare dar incorecte)

3. **Semi-Hard Negatives**:
   ```
   d_neg : sim(P, d_pos) > sim(P, d_neg) > sim(P, d_pos) - margin
   ```

### 5.2 Data Augmentation

Pentru a crea mai multe exemple de antrenare:

1. **Dropout de simptome** (simulează simptome absente):
   ```
   P' = {(e_k, t_k, i_k) | rand() > p_drop, k = 1...m_P}
   ```

2. **Noise în scoruri**:
   ```
   i_k' = i_k + ε, ε ~ N(0, σ²)
   ```

3. **Sampling de subseturi**:
   ```
   Sample m < m_P simptome aleatoriu
   ```

### 5.3 Batch Construction

```
Batch = {(P_i, d_pos_i, {d_neg_i_j}_{j=1}^K) | i = 1...B}
```

unde:
- **B**: batch size (32, 64, 128)
- **K**: negatives per positive (5-20)

## 6. Inference (Predicție)

### 6.1 Pipeline de Inferență

```
Input: Profil pacient P_new

Step 1: Encode patient
    h_patient = Tower_patient(V_patient)
    h_patient = h_patient / ||h_patient||₂

Step 2: Retrieve disease embeddings (pre-computed)
    H_diseases = {h_d1, h_d2, ..., h_dN} ∈ ℝ^{N × d_latent}

Step 3: Compute similarities (batch operation)
    scores = h_patient^T · H_diseases^T  ∈ ℝ^N

Step 4: Rank diseases
    ranked_indices = argsort(scores, descending=True)

Output: Top-K diseases with scores
    {(d_i, scores[i]) | i ∈ ranked_indices[:K]}
```

### 6.2 Optimizare Computațională

**Pre-computation**: Calculăm embeddings pentru toate bolile offline:

```
Offline (o dată):
    for d_i in D:
        h_disease_i = Tower_disease(V_disease_i)
        store h_disease_i

Online (per pacient):
    h_patient = Tower_patient(V_patient)
    scores = h_patient · H_diseases^T  ← Matrix multiplication (fast!)
```

**Complexitate**:
- Online: O(|E| · d₁) + O(N · d_latent) ≈ O(N · d_latent) dacă |E| sparse
- Foarte rapid pentru d_latent = 128-256, N = 3000

### 6.3 Approximate Nearest Neighbors (ANN)

Pentru baze de date foarte mari (N >> 10,000):

**FAISS (Facebook AI Similarity Search)**:
```python
import faiss

# Build index
index = faiss.IndexFlatIP(d_latent)  # Inner Product
index.add(H_diseases)

# Query
D, I = index.search(h_patient, k=100)  # Top 100
```

**Complexitate**: O(log N) în loc de O(N)

## 7. Relații Semantice în Spațiul Latent

### 7.1 Proprietăți Învățate

Spațiul latent învață:

1. **Cluster de boli similare**:
   ```
   ||h_diabetes_type1 - h_diabetes_type2||₂ < ||h_diabetes_type1 - h_flu||₂
   ```

2. **Structură vectorială**:
   ```
   h_disease_severe ≈ h_disease_mild + Δ_severity
   ```

3. **Relații simptome-boală**:
   ```
   Boli cu simptome comune → embeddings apropiate
   ```

### 7.2 Vizualizare (t-SNE/UMAP)

Pentru analiza spațiului latent:

```
H_diseases ∈ ℝ^{N × d_latent}
     ↓ t-SNE/UMAP
H_2D ∈ ℝ^{N × 2}
```

Permite observarea:
- Clusterelor de boli
- Outliers (boli rare sau cu simptome unice)
- Calitatea separării

## 8. Tratarea Deviațiilor și Incertitudinii

### 8.1 Deviații în Date

**Problema**: Scoruri zgomot, simptome lipsă, erori de cod

**Soluții**:

1. **Input Dropout**:
   ```
   P_robust = Dropout(P, p=0.1)
   ```

2. **Label Smoothing**:
   ```
   target = (1 - α) · one_hot(d_pos) + α/N
   ```

3. **Ensemble de Modele**:
   ```
   score_final = (1/M) Σ_{m=1}^M sim_m(P, d)
   ```

### 8.2 Calibrare de Incertitudine

**Temperature Scaling**:
```
P(d|P) = softmax(scores / T)
```

unde T se calibrează pe un validation set.

**Confidence Estimate**:
```
confidence = max(scores) - median(scores)
```

- **High confidence**: Score top >> restul
- **Low confidence**: Multiple boli cu scoruri similare → necesită investigații suplimentare

### 8.3 Detectarea Out-of-Distribution

Pentru pacienți cu profile atipice:

```
If max(scores) < threshold_min:
    Alert: "Profile atipic, necesită evaluare clinică detaliată"
```

## 9. Metrici de Evaluare

### 9.1 Metrici de Ranking

**Recall@K**: Proporția de cazuri unde diagnosticul corect este în top-K:
```
Recall@K = (1/N_test) Σ_i I(d_true_i ∈ TopK(P_i))
```

**Mean Reciprocal Rank (MRR)**:
```
MRR = (1/N_test) Σ_i (1/rank_i)
```

unde rank_i = poziția diagnosticului corect pentru P_i.

**Mean Average Precision (MAP)**:
```
MAP = (1/N_test) Σ_i AP_i
```

### 9.2 Metrici de Similaritate

**Cosine Similarity Distribution**:
- Pozitive pairs: mean(sim(P, d_pos))
- Negative pairs: mean(sim(P, d_neg))
- **Gap**: mean_positive - mean_negative (cât mai mare)

### 9.3 Metrici Clinice

**Diagnostic Accuracy**: Dacă avem gold standard
```
Accuracy@K = % cazuri cu diagnostic corect în Top-K
```

**Specificitate/Sensitivitate** per categorie de boli.

## 10. Arhitectură Detaliată - Exemplu Concret

### 10.1 Hyperparametri Recomandați

```
|E| = 5000              # Număr total coduri simptome/semne
d_latent = 256          # Dimensiune spațiu latent

Tower Patient:
  Input: 5000 → 1024 (Dense, ReLU, Dropout 0.2)
  → 512 (Dense, ReLU, BatchNorm)
  → 256 (Dense, L2 Normalize)

Tower Disease:
  Input: 5000 → 1024 (Dense, ReLU, Dropout 0.2)
  → 512 (Dense, ReLU, BatchNorm)
  → 256 (Dense, L2 Normalize)

Training:
  Loss: InfoNCE, τ = 0.07
  Optimizer: Adam, lr = 1e-3 → 1e-4 (decay)
  Batch size: 64
  Negatives per sample: 10
  Epochs: 50-100
  Regularization: L2 λ = 1e-4
```

### 10.2 Formule Complete Forward Pass

**Patient Tower**:
```
h₁ = ReLU(W₁ · V_patient + b₁)           # ℝ^5000 → ℝ^1024
h₁_drop = Dropout(h₁, p=0.2)
h₂ = ReLU(W₂ · h₁_drop + b₂)              # ℝ^1024 → ℝ^512
h₂_bn = BatchNorm(h₂)
h₃ = W₃ · h₂_bn + b₃                      # ℝ^512 → ℝ^256
h_patient = h₃ / ||h₃||₂                  # L2 normalization
```

**Disease Tower**: Similar

**Similarity**:
```
sim(P, d) = h_patient^T · h_disease ∈ [-1, 1]
```

**Loss (InfoNCE) per batch**:
```
logits_i = [sim(P_i, d_pos_i), sim(P_i, d_neg_i_1), ..., sim(P_i, d_neg_i_K)] / τ
L_i = -log_softmax(logits_i)[0]  # Primul element este pozitivul
L_batch = mean(L_i for i in batch)
```

## 11. Considerații Practice de Implementare

### 11.1 Framework-uri Recomandate

- **PyTorch**: Flexibilitate, debugging ușor
- **TensorFlow/Keras**: Production-ready, TF Serving
- **JAX**: Performance maxim, research

### 11.2 Structura Codului

```
model/
  ├── data_loader.py       # Încărcare boli, pacienți
  ├── preprocessing.py     # Creare vectori sparși
  ├── two_towers.py        # Arhitectura modelului
  ├── training.py          # Loop de antrenare
  ├── inference.py         # Predicție
  └── evaluation.py        # Metrici
```

### 11.3 Pipeline Complete

```
1. Data Preparation
   Raw data → Sparse vectors → Train/Val/Test split

2. Training
   Initialize model → Loop epochs → Save checkpoints

3. Evaluation
   Load checkpoint → Compute embeddings → Rank diseases → Metrics

4. Deployment
   Pre-compute disease embeddings → API endpoint → Real-time inference
```

## 12. Extinderi Posibile

### 12.1 Multi-Modal

Includerea de informații adiționale:

```
h_patient = Concat[
    h_symptoms,           # Din simptome/semne
    h_demographics,       # Vârstă, sex, istoric
    h_lab_results        # Rezultate analize
]
```

### 12.2 Temporal Modeling

Pentru evoluția simptomelor în timp:

```
{P_t1, P_t2, ..., P_tn} → LSTM/Transformer → h_patient_temporal
```

### 12.3 Explainability

**Attention Weights** pentru a identifica simptomele cele mai importante:

```
α = Attention(symptoms)
"Diagnostic sugerat: Diabetes (92%)
 Simptome cheie: poliurie (α=0.35), polidipsie (α=0.28), pierdere în greutate (α=0.22)"
```

### 12.4 Active Learning

Identificarea cazurilor incerte pentru labeling de către experți:

```
If confidence(P) < threshold:
    Request expert review
    Add to training set
    Retrain model
```

## Concluzie

Acest model matematic oferă:

1. ✅ **Claritate**: Fiecare componentă este definită matematic precis
2. ✅ **Implementabilitate**: Formule directe transpuse în cod
3. ✅ **Scalabilitate**: O(N · d_latent) pentru inferență, rapid pentru N=3000
4. ✅ **Flexibilitate**: Extensibil cu atenție, multi-modal, temporal
5. ✅ **Robustețe**: Tratarea deviațiilor prin regularizare și augmentare

Arhitectura Two Towers este ideală pentru:
- **Training eficient**: Turnuri independente
- **Inference rapidă**: Pre-compute disease embeddings
- **Scalabilitate**: Adăugare de boli noi fără reantrenare completă (fine-tuning)
- **Interpretabilitate**: Analiza spațiului latent

Următorii pași: Implementare în PyTorch/TensorFlow, experimentare cu hyperparametri, validare pe date reale.
