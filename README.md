 <div align="center">

<!-- 3D-STYLE ANIMATED HEADER -->
<img src="https://capsule-render.vercel.app/api?type=venom&height=260&color=0:0D1117,35:FF6B00,70:FF8C00,100:0D1117&text=AI%20INTERVIEW%20ASSISTANT&fontColor=FFFFFF&fontSize=38&fontAlignY=45&desc=An%20End-to-End%20MLOps%20Platform&descAlignY=65&animation=fadeIn" width="100%" alt="AI Interview Assistant MLOps Banner"/>

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=17&duration=2800&pause=900&color=FF8C00&center=true&vCenter=true&width=750&lines=DATA+%E2%86%92+TRAINING+%E2%86%92+REGISTRY+%E2%86%92+SERVING;MONITORING+%E2%86%92+GOVERNANCE+%E2%86%92+AUTOMATION;ENGINEERED+FOR+REPRODUCIBILITY+AND+CONTROL" alt="Animated project tagline"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containers-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-Data_Versioning-945DD6?style=for-the-badge&logo=dvc&logoColor=white)](https://dvc.org/)

<br/>

**An intelligent interview-answer evaluation platform built with reproducible ML pipelines, model governance, API-based inference, monitoring, and DevOps automation.**

[Architecture](#-system-architecture) • [Features](#-core-capabilities) • [Tech Stack](#-technology-stack) • [Setup](#-getting-started) • [Documentation](#-documentation)

</div>

---

## ◈ 01 — Project Overview

**AI-Based Interview Preparation Assistant** is an end-to-end Machine Learning Operations platform designed to evaluate the quality of technical and behavioral interview answers.

The system processes candidate responses, extracts relevant textual features, and classifies answer quality into four categories:

| Class | Evaluation |
|:---:|---|
| 0 | Poor |
| 1 | Needs Improvement |
| 2 | Good |
| 3 | Excellent |

Beyond model development, the project demonstrates the engineering lifecycle required to manage an ML application: data versioning, experimentation, model evaluation, inference serving, monitoring, and governance.

## ◈ 02 — Core Capabilities

<table>
<tr>
<td width="50%" valign="top">

### 🧠 Machine Learning
- Text-based answer evaluation
- Feature engineering and preprocessing
- Baseline and comparison models
- Model evaluation and validation
- Reproducible training pipelines

</td>
<td width="50%" valign="top">

### ⚙️ MLOps Engineering
- DVC data and pipeline versioning
- MLflow experiment tracking
- Model registry integration
- FastAPI inference service
- Automated testing and validation

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📊 Monitoring & Governance
- Prediction and drift monitoring
- Evaluation and model summaries
- Model promotion and rollback workflows
- Governance and audit visibility
- Prometheus and Grafana integration

</td>
<td width="50%" valign="top">

### 🚀 Dashboard & DevOps
- Dedicated Streamlit MLOps dashboard
- Docker-based service architecture
- Docker Compose orchestration
- GitHub Actions CI/CD
- GHCR image delivery workflow

</td>
</tr>
</table>

## ◈ 03 — System Architecture

```mermaid
flowchart TD
    A["📂 Dataset"] --> B["DVC Versioning"]
    B --> C["Preprocessing & Feature Engineering"]
    C --> D["Model Training & Evaluation"]
    D --> E["MLflow Experiment Tracking"]
    E --> F["Model Registry & Governance"]
    F --> G["FastAPI Inference Service"]

    G --> H["Interview Application"]
    G --> I["Prediction & Telemetry"]
    I --> J["Monitoring & Drift Analysis"]

    F --> K["MLOps Control Center"]
    J --> K

    G --> L["Docker Containers"]
    K --> L
    L --> M["Docker Compose"]
    M --> N["GitHub Actions / GHCR"]
    J --> O["Prometheus & Grafana"]

    classDef orange fill:#FF6B00,stroke:#FFB366,color:#fff,stroke-width:2px
    classDef dark fill:#161B22,stroke:#FF8C00,color:#fff
    class A,B,C,D,E,F,G,H,I,J,K,L,M,N,O dark
```

## ◈ 04 — Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python 3.11+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Versioning | DVC |
| Experiment Tracking | MLflow, Weights & Biases |
| Backend | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| Testing | Pytest |
| Monitoring | Evidently, Prometheus, Grafana |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry |

## ◈ 05 — Project Milestones

| Phase | Scope | Status |
|---|---|:---:|
| Phase 0 | Foundation & Architecture | ✅ |
| Phase 1 | Development & Reproducibility | ✅ |
| Phase 2 | ML Experiments & API Serving | ✅ |
| Phase 3 | Monitoring, Governance & MLOps Dashboard | 🚧 |
| Phase 4 | Automated Retraining & Continuous ML | Planned |
| Phase 5 | Advanced Governance & Responsible AI | Planned |

**Phase 3 engineering contributions include:** a dedicated MLOps dashboard, Docker Compose integration, CI/CD workflow enhancements, and GHCR delivery support. Monitoring and model-governance components are developed through their respective team workstreams.

## ◈ 06 — Service Architecture

The containerized development environment is designed around these services:

| Service | Port | Purpose |
|---|:---:|---|
| FastAPI Backend | `8000` | Model inference and APIs |
| Interview Frontend | `8501` | Candidate-facing application |
| MLOps Dashboard | `8502` | Model operations and administration |
| Prometheus | `9090` | Metrics collection |
| Grafana | `3000` | Monitoring visualization |

Prometheus and Grafana are configured under the optional `monitoring` Compose profile.

## ◈ 07 — Getting Started

### Prerequisites

- Python 3.11+
- Git
- Docker Desktop with Docker Compose
- Required project datasets and model artifacts where applicable

### Clone the repository

```bash
git clone https://github.com/likith1109/MLOps.git
cd MLOps
```

### Configure environment

```bash
cp .env.example .env
```

Configure the required environment variables in `.env`. Supply valid credentials and tokens locally; never commit secrets.

### Launch the application

```bash
docker compose up --build
```

To include monitoring services:

```bash
docker compose --profile monitoring up --build
```

Check the individual service health and logs before using the application. Some model and governance capabilities depend on their required artifacts, credentials, and integrated team components.

## ◈ 08 — Documentation

| Resource | Description |
|---|---|
| [Phase 2 Handoff](docs/phase2/teammate_handoff.md) | Private model bundle and API setup |
| [Integration Specification](docs/phase3/INTEGRATION_SPEC.md) | Phase 3 API and integration contracts |
| [Dashboard & DevOps Guide](docs/phase3/dashboard_and_devops.md) | Dashboard, Docker and CI/CD |
| [Project Status](docs/PROJECT_STATUS.md) | Development progress |
| [Phase 1 Report](reports/phase1/phase1_report.md) | Dataset, experiments and evaluation |

## ◈ 09 — Engineering Principles

- **Reproducibility:** Track datasets, configurations, experiments, and model versions.
- **Modularity:** Keep model development, serving, monitoring, and dashboards independently maintainable.
- **Security:** Protect credentials, administrative endpoints, and model artifacts.
- **Automation:** Use repeatable testing, container builds, and delivery workflows.
- **Observability:** Make model and application behavior measurable.
- **Governance:** Maintain traceability for model evaluation and operational decisions.

## ◈ 10 — Academic Context

**Course:** AI252TA — Machine Learning Operations  
**Project:** AI-Based Interview Preparation Assistant  
**Repository:** [likith1109/MLOps](https://github.com/likith1109/MLOps)

The project demonstrates practical MLOps engineering through a collaborative, multi-phase implementation.

## ◈ Contributors

Built collaboratively by the project team.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&height=3&color=0:FF6B00,50:FF8C00,100:FFB366" width="100%" alt="Orange divider"/>

### BUILD. DEPLOY. MONITOR. IMPROVE.

**Engineering reliable machine learning systems, end to end.**

<sub>Developed for AI252TA · Machine Learning Operations</sub>

</div>
