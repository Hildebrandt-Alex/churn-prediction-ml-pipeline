# Integration in bestehendes Django-Projekt

## Variante A: mlapp als Sub-App integrieren (EMPFOHLEN)

### Schritt 1: Dateien kopieren

```powershell
# In dein bestehendes Django-Projekt
cd C:\path\to\your\existing\django\project

# mlapp Ordner kopieren
Copy-Item -Recurse "C:\Users\alex\Desktop\Projekte_Dev_Jobs\bi-ml-prediction\mlapp" -Destination "."

# src Ordner kopieren
Copy-Item -Recurse "C:\Users\alex\Desktop\Projekte_Dev_Jobs\bi-ml-prediction\src" -Destination "."

# media/models Ordner erstellen
New-Item -ItemType Directory -Path "media\models" -Force
```

### Schritt 2: Settings anpassen

In deinem **bestehenden** `settings.py`:

```python
# INSTALLED_APPS erweitern
INSTALLED_APPS = [
    # ... deine bestehenden Apps
    'rest_framework',      # Falls noch nicht vorhanden
    'mlapp',               # ← Neue ML-App
]

# REST Framework Settings (falls neu)
REST_FRAMEWORK = {
    'DEFAULT_THROTTLE_CLASSES': [
        'rest_framework.throttling.AnonRateThrottle',
    ],
    'DEFAULT_THROTTLE_RATES': {
        'anon': '100/hour',
    }
}

# ML Model Settings
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'media/models/churn_model.joblib')
PREDICTION_THRESHOLD = 0.5
```

### Schritt 3: URLs einbinden

In deinem **bestehenden** `urls.py`:

```python
from django.urls import path, include

urlpatterns = [
    # ... deine bestehenden URLs
    path('mlapp/', include('mlapp.urls')),  # ← ML-App URLs
]
```

### Schritt 4: Dependencies installieren

```powershell
# Nur ML-spezifische Packages (ohne Django wenn schon vorhanden)
pip install scikit-learn==1.4.0
pip install pandas==2.2.0
pip install numpy==1.26.3
pip install joblib==1.3.2
pip install shap==0.44.1
pip install djangorestframework==3.14.0
pip install pydantic==2.5.3
pip install django-ratelimit==4.1.0
```

### Schritt 5: Migrations

```powershell
python manage.py makemigrations mlapp
python manage.py migrate mlapp
```

---

## Variante B: Standalone Service (komplizierter)

Nur wenn du die ML-App als **separaten Microservice** betreiben willst.

---

## Datenmanagement

### Trainingsdaten (NUR lokal):
- `data/sample/telco_churn.csv` (~1 MB)
- **Wird NICHT** auf Server deployed
- Nur für lokales Training benötigt

### Trainierte Modelle:
- `media/models/churn_model.joblib` (~10-50 MB)
- **Wird NICHT** via Git gepushed
- **Manueller Upload** auf Server:

```powershell
# Via SCP auf Linux Server
scp media/models/churn_model.joblib user@server:/path/to/django/media/models/

# Oder via WinSCP/FileZilla
```

---

## Deployment auf Linux Server

### Schritt 1: Code deployen (via Git)
```bash
# Auf Server
cd /path/to/your/django/project
git pull origin main

# Dependencies installieren
pip install -r requirements.txt
```

### Schritt 2: Model hochladen
```bash
# Lokal (Windows)
scp media/models/churn_model.joblib user@server:/path/to/django/media/models/
```

### Schritt 3: Migrations
```bash
python manage.py migrate mlapp
```

### Schritt 4: Static Files (falls nötig)
```bash
python manage.py collectstatic --noinput
```

### Schritt 5: Server neustarten
```bash
# Je nach Setup:
sudo systemctl restart gunicorn
# oder
sudo systemctl restart uwsgi
```

---

## Wichtig für Production

1. **Keine Trainingsdaten auf Production-Server**
   - Training erfolgt lokal
   - Nur fertige Modelle werden deployed

2. **Model Versioning**
   - Modelle mit Versionsnummer: `churn_model_v1.joblib`, `churn_model_v2.joblib`
   - Ermöglicht Rollback

3. **Logs & Monitoring**
   - Prediction-Logs in Django-Logs
   - Admin-Interface für ModelRun Management

4. **Backups**
   - Regelmäßige DB-Backups (ModelRun + Predictions)
   - Model-Artefakte in Backup-Storage
