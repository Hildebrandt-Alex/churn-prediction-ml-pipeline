# Projekt: Churn Demo — End‑to‑End ML‑Pipeline mit Django‑Testseite

Kurzbeschreibung (2–3 Sätze)
----------------------------
Dieses Projekt ist ein reproduzierbares Demo‑System zur Vorhersage von Kundenabwanderung (Churn). Es vereint eine vollständige ML‑Pipeline (Datenaufnahme, Feature‑Engineering, Training, Evaluation, Modellartefakt) mit einer Django‑Integration: Das bestehende Blog‑System erhält eine Sub‑App, über die man Modelle betreiben, testen und Ergebnisse visualisieren kann. Ziel ist ein praxisnahes Arbeitsbeispiel für Interviews und für den produktiven Betrieb auf einem eigenen Server.

Zweck dieser Datei
------------------
Diese Datei enthält eine ausführliche Projektbeschreibung, das IT‑Konzept, technische Spezifikationen, API‑Contracts, Deployment‑Hinweise und eine To‑Do/Lieferliste. Sie ist so geschrieben, dass ein anderer GitHub Copilot / Entwickler sofort verstehen kann, was zu tun ist, wie Komponenten zusammenhängen und welche Schritte nötig sind, um das Projekt aufzusetzen, zu erweitern oder in Produktion zu bringen.

Projektziele (SMART)
--------------------
- S: Erzeuge eine reproduzierbare Demo‑Pipeline zur Churn‑Vorhersage inkl. Web‑Testseite in Django.
- M: Vollständiges Repo mit Notebooks, Trainings‑Script, Django‑App, Docker‑Compose und Beispiel‑Model.
- A: Läuft auf einem Single‑Server (Docker Compose) der bereits die Django‑Blog‑Instanz hostet.
- R: Nutzt öffentliche Telco‑Churn‑Daten als Beispiel; kein sensibler PHI.
- T: MVP lauffähig in 6 Wochen; Artikel/Blogpost publizierbar parallel.

Zielgruppen
----------
- Data Scientists & ML Engineers (Reproduzierbarkeit, Training, Metriken)
- BI Engineers & Backend Engineers (Integration, Deployment, API)
- Hiring Manager / Recruiter (Arbeitsprobe, One‑Pager)
- Forscher/PhD (Methodik + reproduzierbare Experimente)

High‑Level Architektur
----------------------
Komponenten:
- Daten / Storage:
  - data/ : Scripts zum Download und Sample‑CSV
  - media/models/ : gespeicherte Modellartefakte (joblib / pickle)
  - PostgreSQL: persistente Metadaten & Predictions
- Training & Notebooks:
  - notebooks/ (EDA, Training, Explainability)
  - src/training.py : CLI für Training & Evaluation
  - MLflow optional für Tracking
- Django:
  - Neue App `mlapp` (models, views, urls, templates)
  - Endpunkte: `/mlapp/predict/` (POST JSON), `/mlapp/test-page/` (Formular)
  - Models: ModelRun, Prediction
- Orchestrierung & Background:
  - Celery + Redis OR Cron + Django‑management commands für Batch‑Scoring
- Deployment:
  - Docker + docker‑compose (web, db, redis, worker)
  - Gunicorn + Nginx (reverse proxy, SSL via certbot)
- Observability:
  - Logs (Sentry optional), Metrics (Prometheus optional)

Architekturdiagramm (ASCII)
---------------------------
Sources -> data/ (download) -> preprocessing (notebooks/src) -> model training -> artifact -> media/models/
                                                       |
                                                       v
                                               DB (Postgres) <- predictions (batch)
                                                       |
                                                       v
                                          Django App (mlapp) -> test page / API -> User

Funktionale Anforderungen
-------------------------
1. Data ingestion:
   - Script zum Herunterladen und Vorverarbeiten eines Beispiel‑Telco‑Churn Datensatzes.
2. Training:
   - Notebook + CLI, das ein Modell (z. B. XGBoost / RandomForest / LogisticRegression) trainiert,
     evaluiert (AUC, PR‑AUC, Calibration) und als joblib speichert.
3. Modell‑Artefakt:
   - Modell wird unter `media/models/<name>.joblib` gespeichert; Metadaten in DB (ModelRun).
4. Prediction API:
   - POST /mlapp/predict/ accepts JSON features -> returns prediction probability & recommended action.
5. Test‑Seite:
   - HTML‑Formular im Blog, das Eingabefelder ermöglicht, API aufruft und Ergebnis & SHAP‑Summary anzeigt.
6. Batch Scoring:
   - Management command / Celery task, der neue Scores in DB schreibt (cronable).
7. Explainability:
   - SHAP summary plot (vereinfachte Darstellung) für einzelne Predictions.
8. Reproduzierbarkeit:
   - Dockerfile & docker‑compose + environment.yml OR requirements.txt + seed control.
9. Security:
   - CSRF, Auth für Testseite (optional Feature‑Flag), Rate limiting, Input validation.

Nicht‑funktionale Anforderungen
-------------------------------
- Reproduzierbar: Docker Compose für local/production parity.
- Skalierbar: klare Trennung Web/Worker/DB.
- Observability: Logs & minimaler health endpoint.
- Sicher: Keine Speicherung von sensiblen Rohdaten; Input validation; sichere secrets via env.
- Portierbar: Einsatz auf einem eigenen Server mit Docker.

Daten & Datenschutz
-------------------
- Beispiel‑Daten: Telco Churn (öffentlicher Datensatz). Kein PHI enthalten.
- Bei Austausch mit echten Kundendaten: GDPR‑Konformität, PII‑Masking, Data Processing Agreement.
- Hinweise: Dieses Demo ist nicht für Produktionsbetrieb mit echten Kundendaten ohne Review geeignet.

Ordnerstruktur (empfohlen)
--------------------------
- README.md
- PROJECT_DESCRIPTION.md
- docker-compose.yml
- Dockerfile
- .env.example
- data/
  - download_data.sh
  - sample/*.csv
- notebooks/
  - 01_EDA.ipynb
  - 02_training.ipynb
  - 03_explainability.ipynb
- src/
  - training.py
  - preprocessing.py
  - inference.py
- mlapp/
  - models.py
  - views.py
  - urls.py
  - templates/mlapp/test_page.html
  - static/mlapp/
- media/
  - models/
- requirements.txt / environment.yml
- .github/
  - workflows/ci.yml

Datenmodell (Django)
--------------------
models.py (Kurzbeschreibung)
- ModelRun:
  - name (str), created_at (datetime), params (JSON), metrics (JSON), artifact_path (str)
- Prediction:
  - run (FK ModelRun), input_data (JSON), output (JSON), shap_values (JSON optional), created_at

API‑Contract (Predict)
----------------------
POST /mlapp/predict/
Content-Type: application/json
Request body example:
{
  "customerID": "7590-VHVEG",
  "tenure": 1,
  "MonthlyCharges": 29.85,
  "TotalCharges": 29.85,
  "Contract": "Month-to-month",
  "PaymentMethod": "Electronic check",
  ...
}

Response example:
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
  "model_run_id": 12
}

Entwicklungs‑Guidelines / Workflow
----------------------------------
- Branching: feature branches `feature/<short-desc>`, main branch `main`.
- Commit Message: Conventional Commits (feat, fix, docs, chore).
- PR: Tests green, README updated, minimal docs.
- CI: Lint (flake8 / ruff), unit tests (pytest) für src/, black/formatter check.

CI/CD Vorschlag
---------------
- GitHub Actions:
  - `ci.yml`: lint, unit tests, build docker image (optional).
  - `deploy.yml` (optional): push image to registry and trigger remote deploy (via SSH or server webhook).
- Deployment: Auf Server via `docker compose up -d --build`. Nginx + certbot für HTTPS.

Deployment & Betrieb
--------------------
- Produktion: Gunicorn behind Nginx; static & media served by Nginx; environment variables via `.env` managed by Docker Compose or systemd secrets.
- Backups: PostgreSQL backups scheduled (pg_dump), media backup to S3/remote.
- Monitoring: Uptime + logs (Sentry) optional.

Sicherheitsempfehlungen
-----------------------
- Keine Geheimnisse in Git; verwende .env und .gitignore.
- Endpunkte: rate limit & auth for prediction endpoint if public.
- Input validation & schema enforcement (pydantic / serializers).
- Model sandboxing: load models in safe environment, validate sizes.

Tests & Qualitätssicherung
--------------------------
- Unit tests: preprocessing functions, predict pipeline mocking.
- Integration tests: simulate API POST and check response schema.
- E2E: small dataset run via docker compose to ensure Training -> Model artifact -> Prediction works.

Deliverables (MVP)
------------------
- Vollständiges Git Repo mit Struktur oben.
- Beispiel‑Dataset + Download script.
- Notebooks: EDA, Training, Explainability.
- Trainingsscript `src/training.py`.
- Django App `mlapp` mit predict endpoint & test page.
- Docker Compose ready for single‑server deployment.
- README + PROJECT_DESCRIPTION.md (diese Datei).
- One‑pager für Interviews (Problem, Approach, Results, Tech Stack).

Onboarding für neuen Entwickler / Copilot
-----------------------------------------
1. Clone Repo.
2. Kopiere `.env.example` → `.env` und setze Secrets (DB creds, REDIS_URL).
3. Build & run:
   docker compose up --build
4. `docker compose exec web python manage.py migrate`
5. Model lokal trainieren:
   - `docker compose exec web python src/training.py --data data/sample.csv --out media/models/churn_model.joblib`
6. Test API:
   - POST sample JSON to `http://localhost:8000/mlapp/predict/`
7. Optional: Start Celery worker: `docker compose up worker`.

Aufgabenliste / Issues für Start (Vorschlag)
-------------------------------------------
- [ ] Issue #1: Repo skeleton erstellen (folders, docker-compose, README)
- [ ] Issue #2: Daten‑download script + sample data
- [ ] Issue #3: preprocessing.py implementieren + tests
- [ ] Issue #4: training.py implementieren (train + save)
- [ ] Issue #5: Django app `mlapp` scaffold + models
- [ ] Issue #6: predict endpoint + form template
- [ ] Issue #7: Dockerize + ensure media volume
- [ ] Issue #8: CI pipeline (lint + tests)
- [ ] Issue #9: Write the blog article (German) and link to repo

Nächste Schritte (Empfehlung)
-----------------------------
1. Entscheide: Willst du, dass ich das Repo‑Skeleton hier generiere (Datei‑Blöcke), oder bevorzugst du, dass ich die Dateien direkt in ein GitHub‑Repo pushe (du gibst owner/repo)?  
2. Ich erstelle dann automatisch die initialen Files (README, docker‑compose, Django app skeleton, example notebook).  
3. Nach deinem Commit/Upload ins Repo iterieren wir über Issues #3–#6 und implementieren Funktionen.

Kontakt / Kommunikation
-----------------------
Dieser Projekt‑Space (Chat) dient als lebendes Dokument; weitere Anforderungen, Änderungen der Zielsetzungen oder Prioritäten werden hier dokumentiert. Nutze Issues im Repository für konkrete Tasks und PRs für Code‑Reviews.

Lizenz (Vorschlag)
------------------
MIT License (oder eine andere, die du bevorzugst). Bitte bestätige Lizenzwahl.

---  
Ende der Datei.