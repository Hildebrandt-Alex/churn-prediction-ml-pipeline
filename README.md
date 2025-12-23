# Churn Prediction - ML Demo Project

Ein vollständiges End-to-End Machine Learning Demo-System zur Vorhersage von Kundenabwanderung (Churn) mit Django-Integration.

## 🎯 Projektziel

Dieses Projekt demonstriert eine produktionsreife ML-Pipeline für die Churn-Vorhersage im Telekommunikationsbereich. Es kombiniert:
- **Data Science**: Vollständige ML-Pipeline von EDA bis Deployment
- **Backend Engineering**: Django REST API mit PostgreSQL
- **DevOps**: Docker-basiertes Deployment mit Docker Compose
- **Best Practices**: Reproduzierbarkeit, Testing, CI/CD

## 📊 Features

- ✅ **Automatisierte ML-Pipeline**: Training, Evaluation, Model Management
- ✅ **REST API**: `/mlapp/predict/` für Echtzeitvorhersagen
- ✅ **Web-Interface**: Interaktive Testseite für manuelle Predictions
- ✅ **Model Tracking**: Metadaten & Metriken in PostgreSQL
- ✅ **Explainability**: SHAP-basierte Feature Importance
- ✅ **Docker Ready**: Single-Server Deployment mit docker-compose
- ✅ **Admin Dashboard**: Django Admin für Model Management

## 🏗️ Architektur

```
┌─────────────────┐
│   Data Source   │
│  (Telco Churn)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────┐
│  Preprocessing  │─────▶│   Training   │
│   (src/*.py)    │      │  (Notebooks) │
└─────────────────┘      └──────┬───────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │  Model Artifact       │
                    │  (media/models/*.pkl) │
                    └───────────┬───────────┘
                                │
         ┌──────────────────────┴──────────────────────┐
         │                                              │
         ▼                                              ▼
┌─────────────────┐                          ┌──────────────────┐
│  Django REST API│◀────────────────────────▶│   PostgreSQL     │
│  (mlapp/views)  │                          │   (Predictions)  │
└────────┬────────┘                          └──────────────────┘
         │
         ▼
┌─────────────────┐
│   Test Page     │
│  (Web UI Form)  │
└─────────────────┘
```

## 🚀 Quick Start

### 1. Voraussetzungen

- Python 3.11+
- Docker & Docker Compose
- Git

### 2. Repository klonen

```bash
git clone <your-repo-url>
cd bi-ml-prediction
```

### 3. Environment Setup

```bash
# .env Datei erstellen
cp .env.example .env

# Secrets anpassen (wichtig für Production!)
# Editiere .env und setze:
# - SECRET_KEY
# - POSTGRES_PASSWORD
# - Weitere Credentials
```

### 4. Mit Docker starten

```bash
# Services starten
docker-compose up --build -d

# Warten bis DB bereit ist, dann Migrations ausführen
docker-compose exec web python manage.py migrate

# Admin User erstellen (optional)
docker-compose exec web python manage.py createsuperuser

# Logs anschauen
docker-compose logs -f web
```

### 5. Daten herunterladen & Model trainieren

```powershell
# Daten herunterladen (Windows PowerShell)
.\data\download_data.ps1

# Oder manuell von: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Speichern als: data/sample/telco_churn.csv

# Model trainieren
docker-compose exec web python src/training.py --data data/sample/telco_churn.csv --output media/models/churn_model.joblib
```

### 6. Anwendung nutzen

- **Web UI**: http://localhost:8000/mlapp/test-page/
- **API**: http://localhost:8000/mlapp/predict/
- **Admin**: http://localhost:8000/admin/
- **Health Check**: http://localhost:8000/health/

## 📖 API Dokumentation

### POST /mlapp/predict/

**Request:**
```json
{
  "tenure": 12,
  "MonthlyCharges": 50.00,
  "TotalCharges": 600.00,
  "Contract": "Month-to-month",
  "PaymentMethod": "Electronic check",
  "InternetService": "Fiber optic"
}
```

**Response:**
```json
{
  "prediction_proba": 0.6734,
  "label": "churn",
  "threshold": 0.5,
  "explainability": {
    "top_features": [
      {"feature": "Contract_Month-to-month", "impact": 0.12},
      {"feature": "MonthlyCharges", "impact": 0.09}
    ]
  },
  "model_run_id": 1,
  "model_name": "churn_rf_v1",
  "prediction_time_ms": 15.32
}
```

## 🧪 Entwicklung

### Lokal ohne Docker

```bash
# Virtual Environment erstellen
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Dependencies installieren
pip install -r requirements.txt

# PostgreSQL starten (oder DB Settings in .env anpassen)
docker-compose up db -d

# Migrations
python manage.py migrate

# Development Server
python manage.py runserver
```

### Jupyter Notebooks

```bash
# Jupyter starten
jupyter notebook

# Notebooks sind in notebooks/ Ordner:
# - 01_EDA.ipynb: Explorative Datenanalyse
# - 02_training.ipynb: Model Training & Evaluation
# - 03_explainability.ipynb: SHAP & Feature Importance
```

### Tests ausführen

```bash
# Unit Tests
pytest

# Mit Coverage
pytest --cov=src --cov=mlapp

# Linting
flake8 src/ mlapp/
black --check src/ mlapp/
```

## 📁 Projektstruktur

```
bi-ml-prediction/
├── churn_project/          # Django Projekt Settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── mlapp/                  # Django App für ML
│   ├── models.py          # ModelRun, Prediction Models
│   ├── views.py           # API Endpoints
│   ├── urls.py
│   ├── admin.py
│   └── templates/
│       └── mlapp/
│           └── test_page.html
├── src/                    # ML Source Code
│   ├── training.py        # Training Script (CLI)
│   ├── preprocessing.py   # Data Preprocessing
│   └── inference.py       # Prediction Logic
├── notebooks/              # Jupyter Notebooks
│   ├── 01_EDA.ipynb
│   ├── 02_training.ipynb
│   └── 03_explainability.ipynb
├── data/                   # Data Directory
│   ├── download_data.ps1  # Download Script
│   └── sample/            # CSV Files
├── media/                  # Model Artifacts
│   └── models/            # .joblib Files
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 🔧 Konfiguration

### Environment Variables (.env)

| Variable | Beschreibung | Default |
|----------|-------------|---------|
| `SECRET_KEY` | Django Secret Key | (required) |
| `DEBUG` | Debug Mode | `True` |
| `POSTGRES_DB` | Database Name | `churn_db` |
| `POSTGRES_USER` | DB Username | `churn_user` |
| `POSTGRES_PASSWORD` | DB Password | (required) |
| `REDIS_URL` | Redis Connection | `redis://redis:6379/0` |
| `DEFAULT_MODEL_PATH` | Model Path | `media/models/churn_model.joblib` |
| `PREDICTION_THRESHOLD` | Classification Threshold | `0.5` |

## 🚢 Deployment

### Production Checklist

- [ ] `DEBUG=False` in .env setzen
- [ ] Strong `SECRET_KEY` generieren
- [ ] `ALLOWED_HOSTS` konfigurieren
- [ ] PostgreSQL Passwort ändern
- [ ] Nginx als Reverse Proxy einrichten
- [ ] SSL/TLS Zertifikat (Let's Encrypt)
- [ ] Backups einrichten (DB + Media)
- [ ] Monitoring (Logs, Uptime)
- [ ] Rate Limiting aktivieren

### Server Deployment

```bash
# Auf Server (via SSH)
git clone <repo-url>
cd bi-ml-prediction

# Environment konfigurieren
cp .env.example .env
nano .env  # Secrets anpassen

# Starten
docker-compose -f docker-compose.yml up -d

# Migrations
docker-compose exec web python manage.py migrate
docker-compose exec web python manage.py collectstatic --noinput

# Model trainieren
docker-compose exec web python src/training.py --data data/sample/telco_churn.csv
```

## 📊 Model Training

```bash
# Basic Training
python src/training.py \
  --data data/sample/telco_churn.csv \
  --output media/models/churn_model.joblib

# Mit Optionen
python src/training.py \
  --data data/sample/telco_churn.csv \
  --output media/models/churn_rf_v2.joblib \
  --model-type random_forest \
  --test-size 0.2 \
  --random-state 42
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📝 Lizenz

MIT License - siehe [LICENSE](LICENSE) Datei

## 👤 Autor

Alex - Data Scientist & ML Engineer

## 🔗 Links

- [Django Documentation](https://docs.djangoproject.com/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Docker Documentation](https://docs.docker.com/)
- [Dataset Source](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## ❓ FAQ

**Q: Wo finde ich die trainierten Modelle?**  
A: In `media/models/` - diese sind im `.gitignore` (zu groß für Git)

**Q: Kann ich andere Datasets verwenden?**  
A: Ja! Passe `src/preprocessing.py` entsprechend an

**Q: Wie füge ich ein neues Model hinzu?**  
A: Trainiere es mit `src/training.py`, Model wird automatisch in DB registriert

**Q: Production-ready?**  
A: Basis ist da! Für Production: Load Balancing, Monitoring, Backup-Strategie hinzufügen

---

**Made with ❤️ for the ML Community**
