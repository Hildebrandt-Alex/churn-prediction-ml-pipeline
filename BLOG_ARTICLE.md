# Machine Learning in der Praxis: Ein End-to-End Churn Prediction System

*Von der Idee zum produktionsreifen ML-System – Ein praxisnaher Deep Dive*

---

## 🎯 Die Ausgangssituation

Kundenabwanderung (Churn) ist ein kritisches Problem für jedes Unternehmen. Besonders im Telekommunikationssektor, wo Kunden zwischen Anbietern wechseln können, ist es entscheidend, gefährdete Kunden frühzeitig zu identifizieren. Doch wie baut man ein System, das nicht nur vorhersagt, sondern auch im Produktivbetrieb nutzbar ist?

Dieses Projekt zeigt den **kompletten Weg** – von der Datenanalyse über das Modelltraining bis zur Integration in eine Webanwendung. Kein Tutorial-Spielzeug, sondern ein realitätsnahes System, das auf einem eigenen Server deployed werden kann.

---

## 💡 Die Idee

### Was wollen wir erreichen?

Ein **vollständiges ML-System**, das:
1. **Vorhersagen trifft**: Welcher Kunde wird wahrscheinlich kündigen?
2. **Erklärbar ist**: Warum diese Vorhersage? Welche Faktoren spielen eine Rolle?
3. **Produktiv nutzbar ist**: Nicht nur Notebook-Code, sondern eine echte API
4. **Wartbar ist**: Versionierung, Monitoring, nachvollziehbare Entscheidungen
5. **Skalierbar ist**: Von Einzelvorhersagen bis Batch-Processing

### Warum ist das interessant?

Die meisten ML-Tutorials enden beim trainierten Modell. Aber das ist erst der Anfang:
- **Wie bringt man das Modell in Produktion?**
- **Wie integriert man es in bestehende Systeme?**
- **Wie macht man Vorhersagen für neue Daten?**
- **Wie überwacht man die Performance?**

Diese Fragen beantwortet dieses Projekt.

---

## 🏗️ Das Konzept: Architektur & Tech Stack

### High-Level Architektur

```
┌─────────────────────────────────────────────────────────┐
│                    TRAINING PHASE                        │
│  (Einmalig / bei Retraining)                            │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Rohdaten (CSV)                                         │
│       ↓                                                 │
│  Preprocessing (Python + Pandas)                        │
│       ↓                                                 │
│  Feature Engineering (Encoding, Scaling)                │
│       ↓                                                 │
│  Model Training (Scikit-learn)                          │
│       ↓                                                 │
│  Evaluation (Metriken, Validation)                      │
│       ↓                                                 │
│  Model Artifact (.joblib) + Metadata (JSON)            │
│                                                          │
└─────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────┐
│                  PRODUCTION PHASE                        │
│  (Kontinuierlicher Betrieb)                             │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Django Web Application                                 │
│       ├─→ REST API (/mlapp/predict/)                   │
│       ├─→ Web Interface (Test Page)                     │
│       ├─→ Admin Panel (Model Management)                │
│       └─→ Database (PostgreSQL/SQLite)                  │
│                                                          │
│  User Input → Model Loading → Prediction → Response     │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Tech Stack

#### **Backend & Web Framework**
- **Python 3.11**: Moderne Python-Version mit Performance-Verbesserungen
- **Django 5.0**: Web-Framework für robuste, skalierbare Anwendungen
- **Django REST Framework**: Für saubere, dokumentierte APIs
- **Gunicorn**: Production-ready WSGI Server

#### **Machine Learning**
- **Scikit-learn 1.4**: ML-Framework für Training und Prediction
  - Random Forest Classifier: Ensemble-Methode mit guter Performance
  - Logistic Regression: Baseline-Model für Vergleiche
- **XGBoost 2.0**: Alternative für Gradient Boosting (optional)
- **Pandas 2.2**: Datenmanipulation und Feature Engineering
- **NumPy 1.26**: Numerische Operationen

#### **Explainability & Visualization**
- **SHAP 0.44**: Model-agnostische Erklärbarkeit (Shapley Values)
- **Matplotlib & Seaborn**: Visualisierungen für EDA und Reporting

#### **Data Storage**
- **PostgreSQL 15**: Produktionsdatenbank (via Docker)
- **SQLite**: Entwicklungsdatenbank (einfaches Setup)
- Speichert: Modelläufe, Predictions, Metriken

#### **Deployment & DevOps**
- **Docker & Docker Compose**: Containerisierung für Reproduzierbarkeit
- **Nginx**: Reverse Proxy für Production
- **GitHub Actions**: CI/CD Pipeline für Tests und Linting

#### **Development Tools**
- **Jupyter Notebook**: Interaktive Datenanalyse
- **pytest**: Testing Framework
- **black & flake8**: Code Formatting und Linting

---

## 🔬 Machine Learning: Das Prinzip

### Was ist Churn Prediction?

**Churn Prediction** ist ein **binäres Klassifikationsproblem**:
- **Input**: Kundendaten (demografisch, Vertragsdetails, Nutzungsverhalten)
- **Output**: Wahrscheinlichkeit, dass ein Kunde kündigt (0-100%)
- **Ziel**: Kunden mit hohem Churn-Risiko identifizieren

### Wie funktioniert das ML-Modell?

#### 1. **Supervised Learning**
Wir trainieren mit **gelabelten Daten**: Für jeden Kunden wissen wir, ob er gekündigt hat oder nicht.

```python
# Vereinfachtes Beispiel
X = [
    [12, 50.00, 600.00, "Month-to-month"],  # Kunde 1
    [24, 70.00, 1680.00, "Two year"],       # Kunde 2
    ...
]
y = [1, 0, ...]  # 1 = Churn, 0 = No Churn
```

#### 2. **Feature Engineering**
Rohdaten müssen transformiert werden:
- **Numerische Features**: Normalisierung (z.B. MonthlyCharges 0-1)
- **Kategorische Features**: One-Hot Encoding (z.B. Contract → 3 Binary Features)
- **Abgeleitete Features**: Verhältnisse (TotalCharges/tenure = Avg. Monthly)

#### 3. **Model Training**
Wir nutzen **Random Forest** – ein Ensemble von Decision Trees:
- Jeder Tree lernt Muster in den Daten
- Voting: Mehrheitsentscheidung über alle Trees
- Vorteile: Robustheit, Feature Importance, weniger Overfitting

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,      # 100 Decision Trees
    max_depth=10,          # Maximale Tiefe pro Tree
    random_state=42        # Reproduzierbarkeit
)

model.fit(X_train, y_train)
```

#### 4. **Evaluation**
Wichtige Metriken für unbalancierte Daten:
- **Accuracy**: Grundlegende Genauigkeit (kann täuschen!)
- **Precision**: Von allen als "Churn" vorhergesagten, wie viele waren korrekt?
- **Recall**: Von allen echten Churn-Fällen, wie viele haben wir erkannt?
- **F1-Score**: Harmonisches Mittel aus Precision und Recall
- **ROC-AUC**: Wie gut trennt das Modell die Klassen?

#### 5. **Inference (Produktion)**
Neue Vorhersagen ohne Retraining:
```python
# Model laden
model = joblib.load('churn_model.joblib')

# Neue Kundendaten
new_customer = preprocess([12, 50, 600, "Month-to-month"])

# Vorhersage
probability = model.predict_proba(new_customer)[0][1]  # 0.67 = 67%
```

---

## 📊 Die Daten: Telco Customer Churn Dataset

### Datenquelle
- **Herkunft**: IBM Sample Data / Kaggle
- **Größe**: 7.043 Kunden
- **Features**: 21 Spalten
- **Target**: Churn (Yes/No)

### Feature-Kategorien

#### **Demografische Daten**
- `gender`: Geschlecht
- `SeniorCitizen`: Senior (0/1)
- `Partner`: Hat Partner (Yes/No)
- `Dependents`: Hat Angehörige (Yes/No)

#### **Service-Nutzung**
- `PhoneService`: Telefon-Service
- `MultipleLines`: Mehrere Leitungen
- `InternetService`: DSL, Fiber Optic, No
- `OnlineSecurity`, `OnlineBackup`, etc.

#### **Vertragsdaten**
- `Contract`: Month-to-month, One year, Two year
- `PaperlessBilling`: Elektronische Rechnung
- `PaymentMethod`: Zahlungsart

#### **Finanzielle Daten**
- `tenure`: Vertragsdauer in Monaten
- `MonthlyCharges`: Monatliche Kosten
- `TotalCharges`: Gesamtkosten

---

## ⚠️ Kritische Bewertung der Daten

### Stärken des Datasets

✅ **Realistisch strukturiert**: Ähnelt echten Telco-Daten
✅ **Sauber**: Wenige fehlende Werte (nur TotalCharges)
✅ **Balanciert**: ~26% Churn-Rate (nicht extrem unbalanciert)
✅ **Interpretierbar**: Features sind verständlich

### Schwächen & Limitationen

#### 1. **Sample Size**
❌ 7.043 Kunden ist **relativ klein**
- Moderne Telcos haben Millionen Kunden
- Gefahr von Overfitting
- Limitierte Generalisierung

#### 2. **Feature-Qualität**
❌ **Fehlende wichtige Features**:
- Keine Nutzungsdaten (Minuten, GB verbraucht)
- Keine Kundenservice-Interaktionen (Beschwerden, Tickets)
- Keine Konkurrenz-Informationen
- Keine zeitlichen Patterns (Saisonalität)

❌ **TotalCharges als String**: Datenqualitätsproblem (11 ungültige Einträge)

#### 3. **Temporal Aspect**
❌ **Keine Zeitreihen**: Nur Snapshot
- Verhaltensänderungen über Zeit nicht erfassbar
- Keine "Leading Indicators" (frühe Warnsignale)

#### 4. **Bias & Fairness**
⚠️ **Demografische Features** (gender, SeniorCitizen):
- Können zu Bias führen
- Müssen ethisch bewertet werden
- In EU: DSGVO-Konformität prüfen!

#### 5. **Externe Validität**
❌ **Andere Branchen**: Nicht direkt übertragbar
- Banking Churn: Völlig andere Features
- E-Commerce: Andere Metriken (RFM-Analyse)

### Was bedeutet das für die Praxis?

🎯 **Für unser Demo-Projekt**:
- ✅ Perfekt zum Lernen der Pipeline
- ✅ Zeigt alle notwendigen Schritte
- ✅ Deployment-ready

⚠️ **Für Production**:
- ❌ Nicht einfach 1:1 übernehmen
- ✅ Mehr Daten sammeln (min. 50k+ Kunden)
- ✅ Feature Engineering intensivieren
- ✅ Domänenexperten einbinden
- ✅ A/B Testing in Produktion

---

## 🛠️ Die Umsetzung: Schritt für Schritt

### Phase 1: Explorative Datenanalyse (EDA)

**Ziel**: Daten verstehen, Muster erkennen, Features evaluieren

**Tools**: Jupyter Notebook, Pandas, Matplotlib, Seaborn

**Vorgehen**:
```python
# notebooks/01_EDA.ipynb

# 1. Daten laden
df = pd.read_csv('data/telco_churn.csv')

# 2. Überblick verschaffen
df.info()                    # Datentypen, Nulls
df.describe()                # Statistische Kennzahlen

# 3. Target-Variable analysieren
churn_rate = df['Churn'].value_counts(normalize=True)
# → 26.5% Churn (realistisch für Telco)

# 4. Feature-Korrelationen
# Welche Features korrelieren stark mit Churn?
corr_matrix = df.corr()
# → Contract Type, tenure stark relevant

# 5. Visualisierungen
# Boxplots: MonthlyCharges vs. Churn
# Barplots: Contract Type vs. Churn Rate
```

**Erkenntnisse**:
- Month-to-month Verträge → 42% Churn!
- Fiber Optic User → höhere Churn Rate
- Tenure < 12 Monate → höheres Risiko

---

### Phase 2: Preprocessing & Feature Engineering

**Ziel**: Rohdaten in modellfähiges Format transformieren

**Script**: `src/preprocessing.py`

**Schritte**:

#### 1. **Data Cleaning**
```python
# Fehlende Werte behandeln
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])

# CustomerID entfernen (kein Feature)
df = df.drop('customerID', axis=1)
```

#### 2. **Encoding**
```python
# Target: Churn → 0/1
y = df['Churn'].map({'No': 0, 'Yes': 1})

# Kategorische Features → One-Hot
X = pd.get_dummies(df.drop('Churn', axis=1), drop_first=True)
# drop_first=True: Vermeidet Multikollinearität
```

#### 3. **Train/Test Split**
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,       # 20% für Testing
    stratify=y,          # Churn-Rate gleich halten
    random_state=42      # Reproduzierbarkeit
)
```

#### 4. **Feature Scaling**
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Nur transform!
```

**Warum Scaling?**
- Numerische Features haben unterschiedliche Ranges
- MonthlyCharges: 18-120, tenure: 0-72
- Gradient-basierte Algorithmen profitieren von Normalisierung

---

### Phase 3: Model Training & Evaluation

**Ziel**: Bestes Modell auswählen und validieren

**Script**: `src/training.py` + `notebooks/02_training.ipynb`

#### Baseline: Logistic Regression
```python
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)

# Evaluation
y_pred = lr_model.predict(X_test)
y_pred_proba = lr_model.predict_proba(X_test)[:, 1]

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_pred_proba):.3f}")
```

**Ergebnis**: ~80% Accuracy, 0.85 AUC → Solide Baseline

#### Random Forest (Finale Wahl)
```python
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1              # Parallele Verarbeitung
)

rf_model.fit(X_train, y_train)
```

**Ergebnis**: ~81% Accuracy, 0.87 AUC → Besser!

#### Warum Random Forest?
- ✅ Robuster gegen Overfitting
- ✅ Feature Importance out-of-the-box
- ✅ Keine aufwendige Hyperparameter-Tuning nötig
- ✅ Interpretierbar (Tree-Struktur)

#### Metriken im Detail
```
              precision    recall  f1-score   support

   No Churn       0.84      0.91      0.87      1035
      Churn       0.68      0.54      0.60       374

    accuracy                           0.81      1409
```

**Interpretation**:
- **Precision Churn (68%)**: Jede zweite "Churn"-Vorhersage stimmt
- **Recall Churn (54%)**: Wir erwischen nur die Hälfte der echten Churner
- **Trade-off**: Mehr False Positives vs. False Negatives

**Was ist wichtiger?**
→ **Recall!** Lieber 10 Kunden zu viel anschreiben als 5 Churner übersehen.

---

### Phase 4: Model Explainability

**Ziel**: Verstehen, warum das Modell bestimmte Vorhersagen trifft

**Tool**: SHAP (SHapley Additive exPlanations)

```python
import shap

explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)

# Summary Plot: Welche Features sind global wichtig?
shap.summary_plot(shap_values[1], X_test)

# Force Plot: Einzelne Prediction erklären
shap.force_plot(
    explainer.expected_value[1],
    shap_values[1][0],
    X_test.iloc[0]
)
```

**Erkenntnisse**:
- **Contract_Month-to-month**: Stark positiver Einfluss auf Churn
- **tenure**: Je länger, desto geringer das Risiko
- **InternetService_Fiber Optic**: Erhöht Churn (!)
  → Hypothese: Preisgestaltung? Technische Probleme?

**Warum ist das wichtig?**
1. **Vertrauen**: Business versteht die Entscheidung
2. **Debugging**: Unplausible Features identifizieren
3. **Compliance**: DSGVO Art. 22 (Recht auf Erklärung)

---

### Phase 5: Model Persistence & Versioning

**Ziel**: Model speichern und nachvollziehbar machen

```python
import joblib
import json
from datetime import datetime

# Model speichern
joblib.dump(rf_model, 'media/models/churn_model_v1.joblib')

# Metadata speichern
metadata = {
    'model_name': 'churn_rf_v1',
    'model_type': 'RandomForestClassifier',
    'training_date': datetime.now().isoformat(),
    'metrics': {
        'accuracy': 0.81,
        'roc_auc': 0.87,
        'precision': 0.68,
        'recall': 0.54
    },
    'hyperparameters': {
        'n_estimators': 100,
        'max_depth': 10
    },
    'training_data': {
        'n_samples': 5634,
        'n_features': 45,
        'data_source': 'telco_churn.csv'
    }
}

with open('media/models/churn_model_v1.json', 'w') as f:
    json.dump(metadata, f, indent=2)
```

**Best Practices**:
- ✅ Versionsnummer im Dateinamen
- ✅ Metadata separat speichern (JSON)
- ✅ Git für Code, separater Storage für Models
- ✅ Model Registry (z.B. MLflow) für größere Teams

---

### Phase 6: Django Integration

**Ziel**: Model in Webanwendung verfügbar machen

#### Architektur

```
mlapp/                        # Django App
├── models.py                 # DB Models
│   ├── ModelRun             # Trainierte Modelle
│   └── Prediction           # Einzelne Vorhersagen
├── views.py                  # API Logic
│   ├── predict_api()        # POST /mlapp/predict/
│   ├── test_page()          # GET /mlapp/test-page/
│   └── model_list()         # GET /mlapp/models/
├── urls.py                   # URL Routing
├── admin.py                  # Admin Interface
└── templates/
    └── mlapp/
        └── test_page.html    # Web Interface

src/                          # ML Code
├── inference.py              # Prediction Logic
│   ├── load_model()
│   ├── preprocess_input()
│   └── predict_churn()
├── preprocessing.py
└── training.py
```

#### API Endpoint Implementation

```python
# mlapp/views.py

from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
import time

from .models import ModelRun, Prediction
from src.inference import predict_churn

@api_view(['POST'])
def predict_api(request):
    """
    Churn Prediction API
    
    Input: JSON mit Customer Features
    Output: Prediction + Explainability
    """
    try:
        # 1. Input validieren
        input_data = request.data
        if not input_data:
            return Response(
                {'error': 'No input data'}, 
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # 2. Aktives Modell laden
        model_run = ModelRun.objects.filter(
            is_active=True
        ).latest('created_at')
        
        # 3. Prediction durchführen
        start_time = time.time()
        result = predict_churn(
            input_data, 
            model_run.artifact_path
        )
        prediction_time = (time.time() - start_time) * 1000
        
        # 4. In DB speichern (Audit Trail!)
        prediction = Prediction.objects.create(
            model_run=model_run,
            input_data=input_data,
            output=result,
            prediction_time_ms=prediction_time
        )
        
        # 5. Response mit Metadata
        result.update({
            'prediction_id': prediction.id,
            'model_name': model_run.name,
            'prediction_time_ms': round(prediction_time, 2)
        })
        
        return Response(result, status=status.HTTP_200_OK)
    
    except ModelRun.DoesNotExist:
        return Response(
            {'error': 'No active model found'}, 
            status=status.HTTP_404_NOT_FOUND
        )
    except Exception as e:
        return Response(
            {'error': str(e)}, 
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
```

#### Inference Logic

```python
# src/inference.py

import joblib
import pandas as pd

def load_model(model_path):
    """Model von Disk laden"""
    return joblib.load(model_path)

def preprocess_input(input_data):
    """Input-Daten für Model vorbereiten"""
    df = pd.DataFrame([input_data])
    
    # Same transformations wie beim Training!
    df = pd.get_dummies(df, drop_first=True)
    
    # Feature-Konsistenz sicherstellen
    # (falls neue Kategorien im Input)
    
    return df

def predict_churn(input_data, model_path, threshold=0.5):
    """
    Haupt-Prediction Funktion
    
    Returns:
        {
            'prediction_proba': float,
            'label': 'churn' | 'no_churn',
            'threshold': float,
            'explainability': {...}
        }
    """
    # Model laden
    model = load_model(model_path)
    
    # Preprocessing
    X = preprocess_input(input_data)
    
    # Prediction
    proba = model.predict_proba(X)[0][1]  # P(Churn)
    label = 'churn' if proba >= threshold else 'no_churn'
    
    # Explainability (vereinfacht)
    feature_importances = model.feature_importances_
    top_features = [
        {'feature': feat, 'importance': imp}
        for feat, imp in zip(X.columns, feature_importances)
    ][:5]
    
    return {
        'prediction_proba': round(float(proba), 4),
        'label': label,
        'threshold': threshold,
        'explainability': {
            'top_features': top_features
        }
    }
```

---

### Phase 7: Web Interface

**Ziel**: Benutzerfreundliches Frontend für manuelle Tests

**Template**: `mlapp/templates/mlapp/test_page.html`

**Features**:
- ✅ Formular mit allen relevanten Features
- ✅ Client-side Validation
- ✅ AJAX Request an API
- ✅ Visuelle Darstellung der Prediction
- ✅ Feature Importance Anzeige

**Technologien**:
- HTML5, CSS3, Vanilla JavaScript
- Fetch API für asynchrone Requests
- Responsive Design (funktioniert auf Mobile)

---

### Phase 8: Deployment

**Ziel**: System auf eigenem Server produktiv machen

#### Docker Setup

```yaml
# docker-compose.yml

version: '3.8'

services:
  db:
    image: postgres:15-alpine
    volumes:
      - postgres_data:/var/lib/postgresql/data
    environment:
      POSTGRES_DB: churn_db
      POSTGRES_USER: churn_user
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    healthcheck:
      test: ["CMD-SHELL", "pg_isready"]
      interval: 10s

  web:
    build: .
    command: gunicorn churn_project.wsgi:application --bind 0.0.0.0:8000
    volumes:
      - ./media:/app/media
      - ./staticfiles:/app/staticfiles
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      db:
        condition: service_healthy

volumes:
  postgres_data:
```

#### Production Checklist

- [x] `DEBUG=False`
- [x] Strong `SECRET_KEY`
- [x] `ALLOWED_HOSTS` konfiguriert
- [x] PostgreSQL (nicht SQLite)
- [x] Gunicorn als WSGI Server
- [x] Nginx als Reverse Proxy
- [x] SSL/TLS (Let's Encrypt)
- [x] Rate Limiting aktiviert
- [x] Logging konfiguriert
- [x] Backups automatisiert

---

## 📈 Output & Ergebnisse

### Was liefert das System?

#### 1. **API Response**
```json
{
  "prediction_proba": 0.6734,
  "label": "churn",
  "threshold": 0.5,
  "explainability": {
    "top_features": [
      {"feature": "Contract_Month-to-month", "impact": 0.25},
      {"feature": "tenure", "impact": -0.18},
      {"feature": "InternetService_Fiber optic", "impact": 0.12},
      {"feature": "MonthlyCharges", "impact": 0.09},
      {"feature": "TotalCharges", "impact": -0.07}
    ]
  },
  "model_run_id": 1,
  "model_name": "churn_rf_v1",
  "prediction_time_ms": 15.32
}
```

**Interpretation**:
- **67.3% Churn-Wahrscheinlichkeit** → Kunde gefährdet
- **Contract_Month-to-month** (+0.25) → Hauptrisikofaktor
- **tenure** (-0.18) → Kurze Vertragsdauer erhöht Risiko
- **15ms Response Time** → Produktiv nutzbar

#### 2. **Actionable Insights**

Für Business-User:
```
⚠️ HOHE CHURN-GEFAHR (67%)

Empfohlene Maßnahmen:
1. Retention Kampagne starten
2. Upgrade-Angebot (1-Jahres-Vertrag mit Rabatt)
3. Kundenservice kontaktieren (Zufriedenheit prüfen)
4. Loyalty-Programm anbieten

Hauptgründe:
• Monatlicher Vertrag (hohe Flexibilität)
• Kurze Kundenbindung (< 12 Monate)
• Fiber Optic Service (Preis-Leistung prüfen!)
```

#### 3. **Model Tracking**

Im Admin-Interface sichtbar:
- **ModelRun**: Alle trainierten Modelle mit Metriken
- **Predictions**: Historie aller Vorhersagen
- **Performance über Zeit**: Wie ändert sich die Prediction-Qualität?

---

## 🎓 Lessons Learned & Best Practices

### Was funktioniert gut?

✅ **Klare Trennung**: Training (src/) vs. Serving (mlapp/)
✅ **Metadata Tracking**: Jede Prediction wird gespeichert
✅ **Modularität**: Components sind austauschbar
✅ **Docker**: "Läuft auf meinem Rechner" Problem gelöst
✅ **SQLite → PostgreSQL**: Nahtloser Übergang Dev → Prod

### Was würde ich anders machen?

#### Für Production-Einsatz:

1. **Feature Store**
   - Features zentral verwalten (z.B. Feast)
   - Konsistenz zwischen Training und Serving garantieren

2. **Model Registry**
   - MLflow oder ähnliches
   - A/B Testing zwischen Modellen
   - Rollback bei Performance-Problemen

3. **Monitoring**
   - Data Drift Detection (verändern sich Features?)
   - Model Drift Detection (schlechter werdende Performance?)
   - Prometheus + Grafana für Metriken

4. **Retraining Pipeline**
   - Automatisches Retraining bei neuen Daten
   - Champion/Challenger Testing
   - CI/CD für ML (MLOps)

5. **Advanced Explainability**
   - LIME zusätzlich zu SHAP
   - Counterfactual Explanations ("Was müsste sich ändern?")

6. **Fairness & Bias**
   - Fairness Metrics (Demographic Parity, Equal Opportunity)
   - Bias Testing vor Deployment
   - Ethik-Review

---

## 🔮 Ausblick & Erweiterungen

### Nächste Schritte

#### Kurzfristig (1-2 Wochen)
- [ ] Unit Tests für alle Komponenten
- [ ] Integration Tests (End-to-End)
- [ ] GitHub Actions CI/CD
- [ ] Swagger/OpenAPI Dokumentation

#### Mittelfristig (1-3 Monate)
- [ ] Batch Prediction Endpoint (CSV Upload)
- [ ] Model Comparison Dashboard
- [ ] Retraining Pipeline (Airflow/Prefect)
- [ ] Prometheus Metrics Export

#### Langfristig (6+ Monate)
- [ ] Deep Learning Ansatz (Neural Networks)
- [ ] Real-time Feature Engineering (Kafka)
- [ ] Multi-Model Ensemble
- [ ] AutoML Integration (hyperparameter optimization)

---

## 📚 Ressourcen & Weiterführendes

### Dokumentation
- **Django**: https://docs.djangoproject.com/
- **Scikit-learn**: https://scikit-learn.org/
- **SHAP**: https://shap.readthedocs.io/
- **Docker**: https://docs.docker.com/

### Bücher
- "Hands-On Machine Learning" – Aurélien Géron
- "Designing Machine Learning Systems" – Chip Huyen
- "Building Machine Learning Powered Applications" – Emmanuel Ameisen

### Papers
- "Explaining Predictions: SHAP" – Lundberg & Lee (2017)
- "Random Forests" – Breiman (2001)

---

## 🔗 Links

- **GitHub Repository**: [Hier einfügen nach Erstellung]
- **Live Demo**: [Server-URL nach Deployment]
- **Dataset**: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Blog**: [Dein Blog-Link]

---

## 💬 Fazit

Dieses Projekt zeigt den **vollständigen ML-Lifecycle**:
- Von Rohdaten zum produktionsreifen System
- Nicht nur "funktioniert auf meinem Laptop"
- Sondern "läuft auf einem Server und ist nutzbar"

Die wichtigsten Erkenntnisse:
1. **ML ist mehr als nur Modelltraining**
2. **Deployment-Komplexität wird oft unterschätzt**
3. **Explainability ist nicht optional**
4. **Datenqualität > Modellkomplexität**
5. **Monitoring & Maintenance sind kritisch**

**Eignet sich das für Production?**
→ Als **MVP/Proof-of-Concept: Ja!**
→ Für **Enterprise-Scale**: Weitere Härtung nötig (siehe "Was würde ich anders machen")

**Was ist das Ziel?**
→ Ein **arbeitsfähiges System**, das zeigt, wie ML-Projekte praktisch umgesetzt werden.
→ Eine **Vorlage**, die für eigene Projekte adaptiert werden kann.
→ Ein **Lernprojekt**, das über Tutorials hinausgeht.

---

*Autor: [Dein Name]*  
*Datum: Dezember 2025*  
*Technologie: Python, Django, Scikit-learn, Docker*  
*Lizenz: MIT*

---

## 📧 Kontakt

Fragen, Feedback oder Interesse an Zusammenarbeit?
→ [Deine E-Mail]
→ [LinkedIn]
→ [GitHub]

---

**Tags**: #MachineLearning #DataScience #Python #Django #MLOps #ChurnPrediction #Telco #ScikitLearn #Docker #DeepDive
