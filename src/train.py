import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import mlflow
import mlflow.pyfunc
from recommender import HybridRecommender, RecommenderWrapper

def train_model():
    # Load dataset
    ratings_path = os.path.join("data", "raw", "ratings.csv")
    movies_path = os.path.join("data", "raw", "movies.csv")
    tags_path = os.path.join("data", "raw", "tags.csv")

    if not all(os.path.exists(p) for p in [ratings_path, movies_path, tags_path]):
        raise FileNotFoundError("Data files not found. Ensure fetch_data.py has run and data/raw/ contains the CSV files.")

    print("Loading datasets...")
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    tags = pd.read_csv(tags_path)

    # Train/Validation split on ratings
    print("Splitting ratings data...")
    train_ratings, val_ratings = train_test_split(ratings, test_size=0.2, random_state=42)

    # Set parameters
    n_factors = 100
    n_epochs = 20
    lr_all = 0.005
    reg_all = 0.02
    alpha = 0.6  # Weight for collaborative filtering (0.6 CF, 0.4 CB)

    # Initialize MLflow experiment
    mlflow.set_experiment("Netflix_Hybrid_Recommender")

    with mlflow.start_run() as run:
        print(f"Started MLflow run: {run.info.run_id}")
        
        # Log hyperparameters
        mlflow.log_param("n_factors", n_factors)
        mlflow.log_param("n_epochs", n_epochs)
        mlflow.log_param("lr_all", lr_all)
        mlflow.log_param("reg_all", reg_all)
        mlflow.log_param("hybrid_alpha", alpha)

        # Initialize and fit recommender
        print("Fitting Hybrid Recommender on train set...")
        recommender = HybridRecommender(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            alpha=alpha
        )
        recommender.fit(train_ratings, movies, tags)

        # Evaluation
        print("Evaluating model performance on validation set...")
        val_users = val_ratings['userId'].values
        val_movies = val_ratings['movieId'].values
        val_true_ratings = val_ratings['rating'].values

        hybrid_preds = []
        svd_preds = []

        # Predict ratings for the validation set
        for u, m in zip(val_users, val_movies):
            # Hybrid prediction
            hybrid_preds.append(recommender.predict_rating(u, m))
            # Base SVD prediction (for comparison)
            svd_preds.append(recommender.svd.predict(u, m).est)

        # Compute metrics
        hybrid_rmse = float(np.sqrt(mean_squared_error(val_true_ratings, hybrid_preds)))
        hybrid_mae = float(mean_absolute_error(val_true_ratings, hybrid_preds))
        
        svd_rmse = float(np.sqrt(mean_squared_error(val_true_ratings, svd_preds)))
        svd_mae = float(mean_absolute_error(val_true_ratings, svd_preds))

        print(f"Hybrid Recommender -> RMSE: {hybrid_rmse:.4f}, MAE: {hybrid_mae:.4f}")
        print(f"Base SVD Classifier -> RMSE: {svd_rmse:.4f}, MAE: {svd_mae:.4f}")

        # Log metrics
        mlflow.log_metric("hybrid_rmse", hybrid_rmse)
        mlflow.log_metric("hybrid_mae", hybrid_mae)
        mlflow.log_metric("svd_rmse", svd_rmse)
        mlflow.log_metric("svd_mae", svd_mae)

        # Wrap the model
        wrapped_model = RecommenderWrapper(recommender)

        # Log model as custom MLflow PyFunc model
        print("Saving hybrid recommender model as MLflow artifact...")
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=wrapped_model,
            code_paths=[os.path.join("src", "recommender.py")]
        )
        print("Model saved to MLflow successfully!")

if __name__ == "__main__":
    train_model()
