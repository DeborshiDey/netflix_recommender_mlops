import os
import mlflow
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
import uvicorn
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_best_model()
    yield

app = FastAPI(title="Netflix-style Hybrid Recommendation API", lifespan=lifespan)

# Global variable to hold our loaded model
model = None
model_run_id = None
model_rmse = None

def load_best_model():
    global model, model_run_id, model_rmse
    try:
        # Check if the mlruns folder exists in the project root or current working dir
        mlruns_path = os.path.abspath("mlruns")
        print(f"Checking for MLflow directory at: {mlruns_path}")
        if not os.path.exists(mlruns_path):
            raise RuntimeError(f"MLflow 'mlruns' directory does not exist at {mlruns_path}. Please run model training first.")

        # Set tracking URI to local file system
        mlflow.set_tracking_uri(f"file:///{mlruns_path}".replace("\\", "/"))
        
        # Get experiment by name
        experiment = mlflow.get_experiment_by_name("Netflix_Hybrid_Recommender")
        if not experiment:
            raise RuntimeError("Experiment 'Netflix_Hybrid_Recommender' not found. Please train the model first.")
        
        # Search runs, order by metric hybrid_rmse ascending (lowest error is best)
        client = mlflow.tracking.MlflowClient()
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.hybrid_rmse ASC"],
            max_results=1
        )
        
        if not runs:
            raise RuntimeError("No runs found in the experiment 'Netflix_Hybrid_Recommender'. Please train the model.")
            
        best_run = runs[0]
        model_run_id = best_run.info.run_id
        model_rmse = best_run.data.metrics.get("hybrid_rmse")
        
        print(f"Loading best model from Run ID: {model_run_id} (RMSE: {model_rmse:.4f})")
        
        model_uri = f"runs:/{model_run_id}/model"
        model = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading best model at startup: {e}")
        # We keep model = None so the endpoint raises an HTTP 503 indicating model unavailable.

@app.get("/recommend/{user_id}")
def get_recommendations(user_id: int, n: int = 10):
    global model, model_run_id, model_rmse
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model is not available. Please verify model training has run successfully."
        )
        
    try:
        # Predict expects a dict or DataFrame
        input_data = {"user_id": user_id, "n": n}
        recommendations = model.predict(input_data)
        return {
            "user_id": user_id,
            "model_run_id": model_run_id,
            "model_rmse": round(model_rmse, 4) if model_rmse else None,
            "recommendations": recommendations
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")

@app.get("/health")
def health_check():
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_run_id": model_run_id,
        "model_rmse": model_rmse
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False)
