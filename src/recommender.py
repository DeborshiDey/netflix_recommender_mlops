import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD
import mlflow.pyfunc

class HybridRecommender:
    def __init__(self, n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02, alpha=0.5):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.alpha = alpha  # Weight for collaborative filtering vs content filtering
        self.svd = None
        self.tfidf = None
        self.tfidf_matrix = None
        self.movie_id_to_idx = {}
        self.movie_idx_to_id = {}
        self.ratings_df = None
        self.movies_df = None

    def fit(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame, tags_df: pd.DataFrame):
        """
        Train both Collaborative Filtering and Content-based models.
        """
        self.ratings_df = ratings_df.copy()
        
        # Preprocess tags: group tags by movieId and join as space-separated string
        tags_df = tags_df.copy()
        tags_df['tag'] = tags_df['tag'].fillna('').astype(str)
        grouped_tags = tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x)).reset_index()
        
        # Merge movies and tags
        self.movies_df = pd.merge(movies_df, grouped_tags, on='movieId', how='left')
        self.movies_df['tag'] = self.movies_df['tag'].fillna('')
        
        # 1. Fit Collaborative Filtering (Surprise SVD)
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(self.ratings_df[['userId', 'movieId', 'rating']], reader)
        trainset = data.build_full_trainset()
        self.svd = SVD(n_factors=self.n_factors, n_epochs=self.n_epochs, 
                       lr_all=self.lr_all, reg_all=self.reg_all)
        self.svd.fit(trainset)
        
        # 2. Fit Content-Based Filtering (TF-IDF on movie genres + user tags)
        genres_clean = self.movies_df['genres'].fillna('').str.replace('|', ' ', regex=False)
        combined_text = genres_clean + ' ' + self.movies_df['tag']
        
        self.tfidf = TfidfVectorizer(stop_words='english', min_df=1)
        self.tfidf_matrix = self.tfidf.fit_transform(combined_text)
        
        # Mapping helpers
        self.movie_id_to_idx = {row['movieId']: i for i, row in self.movies_df.iterrows()}
        self.movie_idx_to_id = {i: row['movieId'] for i, row in self.movies_df.iterrows()}

    def get_content_similarity(self, user_id: int, movie_id: int) -> float:
        """
        Compute similarity of a movie to user's highly rated movies.
        """
        if movie_id not in self.movie_id_to_idx:
            return 0.0
            
        # Get movies that the user rated highly (>= 4.0)
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        high_rated_user_movies = user_ratings[user_ratings['rating'] >= 4.0]
        
        if high_rated_user_movies.empty:
            high_rated_user_movies = user_ratings
        if high_rated_user_movies.empty:
            return 0.0
            
        target_idx = self.movie_id_to_idx[movie_id]
        target_vector = self.tfidf_matrix[target_idx]
        
        user_movie_ids = high_rated_user_movies['movieId'].tolist()
        user_movie_indices = [self.movie_id_to_idx[mid] for mid in user_movie_ids if mid in self.movie_id_to_idx]
        
        if not user_movie_indices:
            return 0.0
            
        user_vectors = self.tfidf_matrix[user_movie_indices]
        similarities = cosine_similarity(target_vector, user_vectors).flatten()
        return float(np.mean(similarities))

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """
        Predict rating using the hybrid formula.
        """
        # Collaborative filtering predicted rating (SVD)
        cf_pred = self.svd.predict(user_id, movie_id).est
        
        # Content similarity score (scaled to 0.5 - 5.0 rating scale)
        cb_sim = self.get_content_similarity(user_id, movie_id)
        cb_pred_scaled = 0.5 + 4.5 * cb_sim
        
        # Hybrid recommendation rating
        hybrid_score = self.alpha * cf_pred + (1 - self.alpha) * cb_pred_scaled
        return float(hybrid_score)

    def recommend(self, user_id: int, n: int = 10) -> list:
        """
        Generate list of movie recommendations for user.
        """
        # Check if user has rated any movies; if not, return popular movies
        user_exists = user_id in self.ratings_df['userId'].values
        if not user_exists:
            # Fallback for new user (recommend overall top-rated popular movies)
            popular_movies = self.ratings_df.groupby('movieId').agg(
                mean_rating=('rating', 'mean'),
                count=('rating', 'count')
            ).reset_index()
            # Filter movies with at least 10 ratings
            popular_movies = popular_movies[popular_movies['count'] >= 10]
            popular_movies = popular_movies.sort_values(by='mean_rating', ascending=False)
            top_n = popular_movies.head(n)['movieId'].tolist()
            
            recommendations = []
            for mid in top_n:
                row = self.movies_df[self.movies_df['movieId'] == mid].iloc[0]
                recommendations.append({
                    "movie_id": int(mid),
                    "title": str(row['title']),
                    "genres": str(row['genres']),
                    "predicted_score": round(float(row.get('mean_rating', 4.0)), 3)
                })
            return recommendations

        # Regular user recommendations
        all_movies = set(self.movies_df['movieId'])
        user_rated = set(self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'])
        unrated_movies = all_movies - user_rated
        
        if not unrated_movies:
            unrated_movies = all_movies
            
        scores = []
        for mid in unrated_movies:
            score = self.predict_rating(user_id, mid)
            scores.append((mid, score))
            
        scores.sort(key=lambda x: x[1], reverse=True)
        top_n = scores[:n]
        
        recommendations = []
        for mid, score in top_n:
            row = self.movies_df[self.movies_df['movieId'] == mid].iloc[0]
            recommendations.append({
                "movie_id": int(mid),
                "title": str(row['title']),
                "genres": str(row['genres']),
                "predicted_score": round(score, 3)
            })
        return recommendations


class RecommenderWrapper(mlflow.pyfunc.PythonModel):
    """
    MLflow custom model wrapper to enable logging and loading as PyFunc.
    """
    def __init__(self, recommender):
        self.recommender = recommender

    def predict(self, context, model_input):
        # Handle dict or dataframe inputs
        if isinstance(model_input, dict):
            user_id = int(model_input.get("user_id"))
            n = int(model_input.get("n", 10))
            return self.recommender.recommend(user_id, n)
            
        if isinstance(model_input, pd.DataFrame):
            # If multiple inputs are passed in a DataFrame
            results = []
            for _, row in model_input.iterrows():
                user_id = int(row['userId'])
                n = int(row.get('n', 10))
                results.append(self.recommender.recommend(user_id, n))
            return results
            
        raise ValueError("Invalid model input format. Expected dict or pandas DataFrame.")
