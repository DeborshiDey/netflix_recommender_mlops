# Netflix-Style Hybrid Recommendation System (MLOps)

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![DVC Versioning](https://img.shields.io/badge/data_versioning-DVC-red.svg)](https://dvc.org/)
[![MLflow Tracking](https://img.shields.io/badge/experiment_tracking-MLflow-blueviolet.svg)](https://mlflow.org/)
[![FastAPI Serving](https://img.shields.io/badge/API-FastAPI-green.svg)](https://fastapi.tiangolo.com/)
[![Docker Container](https://img.shields.io/badge/container-Docker-blue.svg)](https://www.docker.com/)
[![GCP Cloud Run](https://img.shields.io/badge/deploy-GCP_Cloud_Run-orange.svg)](https://cloud.google.com/run)

A production-grade, end-to-end recommendation engine leveraging the MovieLens dataset. This system demonstrates data versioning with **DVC**, experiment tracking with **MLflow**, local API hosting via **FastAPI**, containerization using a multi-stage **Dockerfile**, and deployment automation for **Google Cloud Run**.

---

## 🏗️ Architecture & Flow

```mermaid
graph TD
    A[MovieLens Dataset] -->|DVC Tracking| B[Local DVC Remote]
    A -->|80/20 Train-Test Split| C[src/train.py]
    C -->|Fits SVD & TF-IDF| D[HybridRecommender]
    C -->|Logs Metrics & Saves Model| E[MLflow Local Store]
    F[FastAPI Server] -->|Lifespan Startup| G[Load Best Model from MLflow]
    G -->|Serve Recommendations| H[API GET /recommend]
    I[Dockerfile] -->|Multi-stage Build| J[Production Docker Container]
    J -->|GCP Cloud Build| K[Google Cloud Run]
```

---

## 🧠 Recommendation Model Architecture
The hybrid recommender combines **Collaborative Filtering** and **Content-Based Filtering** to provide robust, personalized recommendations:

1. **Collaborative Filtering (CF)**:
   - Uses Surprise's **SVD (Singular Value Decomposition)**.
   - Captures latent factor relationships between users and movies to predict movie ratings.
2. **Content-Based Filtering (CB)**:
   - Extends the traditional approach by combining movie **genres** and user-created **tags** (from `tags.csv`) into a single text metadata document.
   - Evaluates a TF-IDF matrix of this metadata and computes the cosine similarity between a target movie and movies a user rated highly ($\ge 4.0$).
3. **Hybrid Combination**:
   - Scores candidate movies using a weighted sum of the collaborative rating prediction and content similarity:
     $$\text{Hybrid Score} = \alpha \cdot \text{Rating}_{\text{SVD}} + (1 - \alpha) \cdot \text{Similarity}_{\text{Content (Scaled)}}$$
   - Addresses cold-start challenges for new/unpopular movies by falling back on content features.

---

## 📁 Repository Structure

```directory
netflix_recommender_mlops/
├── .dvc/                   # DVC configuration metadata
├── .dockerignore           # Excludes local venv and raw files from Docker context
├── .gitignore              # Ignores python cache, venv, data/, and mlruns/
├── Dockerfile              # Multi-stage optimized Docker file (python:3.11-slim)
├── README.md               # Project documentation
├── deploy.sh               # Google Cloud Build & Cloud Run script
├── requirements.txt        # Package dependencies list
├── data/
│   ├── raw.dvc             # DVC metadata tracker file for raw data
│   └── .gitignore          # Prevents raw CSVs from entering Git
├── src/
│   ├── __init__.py
│   ├── fetch_data.py       # Script to pull MovieLens zip file and extract data
│   ├── main.py            # FastAPI service loaded with dynamic best MLflow model
│   ├── recommender.py     # HybridRecommender class and MLflow wrapper
│   └── train.py           # Model training and MLflow tracking script
└── tests/
    └── test_api.py         # Automated pytest suite
```

---

## 🚀 Setup & Execution

### 1. Prerequisites
- **Git**
- **Python 3.12**
- **gcloud CLI** (if deploying to Google Cloud)

### 2. Environment Initialization
Clone the repository and install dependencies in a virtual environment:
```powershell
# Create virtual environment
py -3.12 -m venv venv
venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 3. Data Pull & DVC Versioning
Download the dataset and verify it is tracked with DVC:
```powershell
# Run the fetching script
python src/fetch_data.py

# DVC Setup (Already initialized - configure local storage if needed)
dvc remote add -d myremote ../dvc_remote
dvc pull
```

### 4. Model Training & MLflow Experiment Logging
Train the model and view logs inside MLflow:
```powershell
# Run training script
python src/train.py

# Launch local MLflow UI server to examine metrics and runs
mlflow ui
```
*Access MLflow at `http://localhost:5000` to visualize hyperparameters (epochs, learning rate) and metrics (RMSE, MAE).*

### 5. Serving the API
Start the FastAPI backend. At startup, the server dynamically retrieves the best-performing run based on the lowest validation RMSE:
```powershell
uvicorn src.main:app --port 8080 --reload
```
- **Endpoints**:
  - `GET http://localhost:8080/health`: Health status and currently active model run details.
  - `GET http://localhost:8080/recommend/{user_id}?n=10`: Return the top $N$ recommendations for a user.

### 6. Running Automated Tests
Validate local configurations and code logic:
```powershell
pytest tests/
```

---

## ☁️ Google Cloud Deployment

The project is packaged for serverless container deployment using **Google Cloud Run**. Because Google Cloud Build compiles files remotely, local Docker setups are not required.

To deploy, make sure you are logged into your GCP account, and run:
```bash
# Set Project ID and run the script
export PROJECT_ID="your-gcp-project-id"
./deploy.sh
```

The script automates:
1. Enabling Cloud Run, Cloud Build, and container APIs.
2. Compiling C-extension dependencies (such as `scikit-surprise` wheels) in a builder stage inside GCP.
3. Deploying the lightweight FastAPI container onto Google Cloud Run.
