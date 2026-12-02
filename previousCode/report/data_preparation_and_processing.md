# Comprehensive Data Preparation and Processing Documentation

## 1. Dataset Overview & Context

The dataset [`data/Combined_data_weather.csv.xlsx`](file:///d:/Rajeev_Sir/F1/data/Combined_data_weather.csv.xlsx) represents a comprehensive multi-environmental agricultural field trial repository capturing complex **Genotype $\times$ Environment $\times$ Weather $\times$ Phenology $\times$ Canopy Physiology** interactions.

### High-Level Summary Statistics:
- **Total Dataset Size**: 67,600 experimental observation records
- **Total Feature Attributes**: 25 initial columns (expanded to 28 columns post-encoding)
- **Target Variable**: `GRYLD` (Grain Yield in metric tons/hectare or standard yield units)
- **Number of Environments ($E$)**: 24 distinct agro-climatic trial environments (`E1` to `E24`)
- **Number of Genotypes ($G$)**: 520 distinct crop varieties / breeding lines
- **Growth / Developmental Stages ($S$)**: 6 phenological monitoring stages
- **Missing Values**: 0 missing entries (100% complete dataset after quality validation)

---

## 2. Feature Group Taxonomy & Domain Attributes

To prevent treating all variables uniformly and to enable specialized multi-modal neural encoding, the 24 input features are segregated into **6 distinct domain groups** alongside categorical entity identifiers:

```text
                                  INPUT ATTRIBUTES
                                         │
     ┌───────────────┬───────────────────┼───────────────────┬───────────────┐
     ↓               ↓                   ↓                   ↓               ↓
Categorical    Environmental         Phenological          Plant &         Vegetation &
 Entities         Weather               Traits              Grain         Canopy Temp
 (Env, Gen,     (Temp, RH,            (DTB, DTHD,         Morphology       (Multi-Stage
   Stage)       Rain, etc.)          DAYSFL, DAYSMT)      (PH, TGW)        NDVI & CT)
```

### Table 1: Detailed Field Dictionary and Feature Categorization

| Group Name | Feature Name | Description | Type | Biological / Agronomic Relevance |
| :--- | :--- | :--- | :--- | :--- |
| **Categorical** | `Environment` | Location / Trial Site identifier (`E1` to `E24`) | String | Captures broad macro-climatic and soil conditions |
| **Categorical** | `Genotypes` | Crop variety / breeding accession code | String | Captures genetic potential and cultivar variation |
| **Categorical** | `Stages` | Phenological monitoring window | String | Development phase during observation |
| **Group 1: Environment** | `Temperature` | Ambient mean temperature (°C) | Float | Thermal stress and growing degree accumulation |
| **Group 1: Environment** | `Relative Humidity` | Atmospheric relative humidity (%) | Float | Vapor pressure deficit and transpiration driver |
| **Group 1: Environment** | `Bright sunshine hours`| Daily solar radiation duration (hours) | Float | Photothermal accumulation and photosynthetic potential |
| **Group 1: Environment** | `Rainfall` | Precipitation amount (mm) | Float | Water availability and drought stress indicator |
| **Group 1: Environment** | `Evaporation` | Atmospheric evaporative demand (mm) | Float | Soil moisture depletion and water loss rate |
| **Group 1: Environment** | `Wind speed` | Average wind velocity (km/h) | Float | Canopy microclimate mixing and lodging risk |
| **Group 2: Phenology** | `DTB` | Days to Booting | Integer | Timing of floral primordia development |
| **Group 2: Phenology** | `DTHD` | Days to Heading | Integer | Emergence of crop spike / panicle |
| **Group 2: Phenology** | `DAYSFL` | Days to 50% Flowering (Anthesis) | Integer | Critical fertilization and yield determination window |
| **Group 2: Phenology** | `DAYSMT` | Days to Physiological Maturity | Integer | Total grain-filling duration |
| **Group 3: Morphology** | `PH` | Plant Height (cm) | Float | Biomass accumulation and plant architectural vigour |
| **Group 4: Grain** | `TGW` | Thousand Grain Weight (grams) | Float | Individual seed density and grain-filling efficiency |
| **Group 5: NDVI** | `NDVI_GC` | NDVI at Germination / Crop Cover | Float | Early seedling emergence and canopy ground cover |
| **Group 5: NDVI** | `NDVI_H` | NDVI at Heading Stage | Float | Vegetative green biomass peak |
| **Group 5: NDVI** | `NDVI_A` | NDVI at Anthesis Stage | Float | Active photosynthetic capacity during flowering |
| **Group 5: NDVI** | `NDVI_GF` | NDVI at Grain Filling Stage | Float | Functional stay-green duration |
| **Group 5: NDVI** | `NDVI_M` | NDVI at Maturity Stage | Float | Canopy senescence rate |
| **Group 6: Canopy Temp**| `CT_H` | Canopy Temperature at Heading (°C) | Float | Transpirational cooling efficiency |
| **Group 6: Canopy Temp**| `CT_A` | Canopy Temperature at Anthesis (°C) | Float | Heat stress tolerance during pollination |
| **Group 6: Canopy Temp**| `CT_GF` | Canopy Temperature at Grain Filling (°C) | Float | Vascular assimilate transport cooling |
| **Group 6: Canopy Temp**| `CT_M` | Canopy Temperature at Maturity (°C) | Float | Terminal plant desiccation temperature |
| **Target Variable** | `GRYLD` | Final Grain Yield | Float | Continuous regression target ($y \in [0.24, 9.93]$) |

---

## 3. Data Cleaning and Preprocessing Pipeline

### 3.1 Whitespace Stripping & String Sanitization
Inspection of raw text entries revealed trailing and leading whitespace anomalies in environment tags (e.g. `'E 21'` vs `'E21'`) and stage descriptions (e.g. `'Vegetative Growth '`). 
*   All categorical attributes are sanitized via `.astype(str).str.strip()`.
*   Verified unique stages:
    1. `Germination and Seedling Stage`
    2. `Vegetative Growth`
    3. `Stem Elongation`
    4. `Reproductive Stage`
    5. `Ear Development and Anthesis`
    6. `Grain Development`

### 3.2 Categorical Entity Label Encoding
For tabular model ingestion, `LabelEncoder` transforms the categorical labels into dense integer indices:
$$\text{Env\_Code} = \text{LabelEncoder}(\text{Environment}) \in [0, 23]$$
$$\text{Genotype\_Code} = \text{LabelEncoder}(\text{Genotypes}) \in [0, 519]$$
$$\text{Stage\_Code} = \text{LabelEncoder}(\text{Stages}) \in [0, 5]$$

For neural and GNN architectures, these indices map to trainable low-dimensional entity embeddings:
$$\mathbf{e}_{\text{env}} = \mathbf{E}_{\text{env}}[\text{Env\_Code}] \in \mathbb{R}^{32}$$
$$\mathbf{e}_{\text{gen}} = \mathbf{E}_{\text{gen}}[\text{Genotype\_Code}] \in \mathbb{R}^{32}$$
$$\mathbf{e}_{\text{stage}} = \mathbf{E}_{\text{stage}}[\text{Stage\_Code}] \in \mathbb{R}^{16}$$

---

## 4. Strict Data Leakage Prevention & Scaling Protocol

A critical failure mode in multi-modal agricultural modeling is data leakage—fitting normalizers on the whole dataset before partitioning.

```text
                           RAW DATASET (67,600 Records)
                                        │
                       ┌────────────────┴────────────────┐
                       ↓                                 ↓
           TRAIN SPLIT (80% = 54,080)        TEST SPLIT (20% = 13,520)
                       │                                 │
                 FIT StandardScaler                      │
               (μ_train, σ_train)                        │
                       │                                 │
                       ├─────────────────────────────────┤
                       ↓                                 ↓
                TRANSFORM TRAIN                   TRANSFORM TEST
             (Zero Information Leakage)        (Strict Out-of-Sample)
```

### 4.1 Numerical Feature Normalization ($z$-Score)
For each of the 21 numerical features $x_j$, normalization is defined strictly on the training set $\mathcal{D}_{\text{train}}$:

$$\mu_j = \frac{1}{|\mathcal{D}_{\text{train}}|} \sum_{i \in \mathcal{D}_{\text{train}}} x_{i, j}, \quad \sigma_j = \sqrt{\frac{1}{|\mathcal{D}_{\text{train}}|} \sum_{i \in \mathcal{D}_{\text{train}}} (x_{i, j} - \mu_j)^2} + \epsilon$$

$$x'_{i, j} = \frac{x_{i, j} - \mu_j}{\sigma_j}$$

The exact same parameters $(\mu_j, \sigma_j)$ are applied to the test split $\mathcal{D}_{\text{test}}$.

### 4.2 Target Standardization for Neural Convergence
The continuous target `GRYLD` has mean $\mu_y \approx 4.947$ and standard deviation $\sigma_y \approx 1.716$. To stabilize gradient descent in PyTorch neural networks and GNNs:

$$y_{\text{norm}} = \frac{y - \mu_y}{\sigma_y}$$

During inference, neural model predictions $\hat{y}_{\text{norm}}$ are mapped back to actual metric yield scale via:

$$\hat{y} = \hat{y}_{\text{norm}} \cdot \sigma_y + \mu_y$$

This eliminates numerical gradient saturation while ensuring regression metrics ($\text{RMSE}, \text{MAE}, R^2$) are computed on the original physical yield scale.

---

## 5. Dataset Splitting Strategies

The pipeline supports three distinct experimental validation regimes:

1.  **Random 80/20 Holdout Partition (Primary Benchmark)**:
    - **Training Set**: 54,080 samples (80.0%)
    - **Test Set**: 13,520 samples (20.0%)
    - *Purpose*: Evaluates broad predictive accuracy across all genotype-environment combinations.

2.  **Leave-One-Environment-Out (LOEO) Cross-Validation**:
    - Folds partitioned by `Env_Code`.
    - *Purpose*: Evaluates how well models predict yield in an entirely unobserved target environment/season.

3.  **Leave-One-Genotype-Out (LOGO) Cross-Validation**:
    - Folds partitioned by `Genotype_Code`.
    - *Purpose*: Evaluates genetic selection accuracy for unobserved candidate crop varieties in breeding programs.
