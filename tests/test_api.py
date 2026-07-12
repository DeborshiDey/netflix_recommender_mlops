import os
import pytest
import pandas as pd
from fastapi.testclient import TestClient
# Add src to the python path to import modules successfully
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from recommender import HybridRecommender
from main import app

def test_data_paths():
    """Verify that dataset files were successfully downloaded and exist."""
    assert os.path.exists("data/raw/ratings.csv")
    assert os.path.exists("data/raw/movies.csv")
    assert os.path.exists("data/raw/tags.csv")

def test_hybrid_recommender_logic():
    """Test the hybrid recommendation fitting and prediction logic with a small subset."""
    ratings = pd.read_csv("data/raw/ratings.csv").head(100)
    movies = pd.read_csv("data/raw/movies.csv").head(50)
    tags = pd.read_csv("data/raw/tags.csv").head(50)
    
    # Ensure there are matches of movieId between ratings and movies
    # Create mock matching row if needed
    mock_movieId = ratings['movieId'].iloc[0]
    if mock_movieId not in movies['movieId'].values:
        movies.loc[len(movies)] = [mock_movieId, "Mock Movie (2026)", "Action|Comedy"]
        
    recommender = HybridRecommender(n_factors=10, n_epochs=5, alpha=0.5)
    recommender.fit(ratings, movies, tags)
    
    # Check that fitting initialized SVD and TF-IDF
    assert recommender.svd is not None
    assert recommender.tfidf is not None
    assert recommender.tfidf_matrix is not None
    
    # Check predictions
    user_id = ratings['userId'].iloc[0]
    movie_id = mock_movieId
    pred = recommender.predict_rating(user_id, movie_id)
    assert isinstance(pred, float)
    assert 0.5 <= pred <= 5.0
    
    # Check recommendations list
    recs = recommender.recommend(user_id, n=5)
    assert isinstance(recs, list)
    if len(recs) > 0:
        assert "movie_id" in recs[0]
        assert "title" in recs[0]
        assert "predicted_score" in recs[0]

def test_api_endpoints():
    """Test the FastAPI application endpoints using TestClient."""
    # Test client will run startup event which loads the best MLflow model
    with TestClient(app) as client:
        # Check health endpoint
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        
        # If the model is successfully loaded, we test recommendation retrieval
        if data["status"] == "healthy":
            # Call recommendations for a sample user (e.g., user_id 1)
            response = client.get("/recommend/1?n=5")
            assert response.status_code == 200
            rec_data = response.json()
            assert rec_data["user_id"] == 1
            assert "recommendations" in rec_data
            assert len(rec_data["recommendations"]) <= 5
        else:
            # If no model is loaded (e.g. before training ends in some test env), endpoint should return 503
            response = client.get("/recommend/1")
            assert response.status_code == 503
            assert "Model is not available" in response.json()["detail"]
