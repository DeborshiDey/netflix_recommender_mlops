#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Configuration
SERVICE_NAME="netflix-recommender"
REGION="us-central1"
IMAGE_NAME="gcr.io/PROJECT_ID/${SERVICE_NAME}:latest"

# Check if gcloud is installed
if ! command -v gcloud &> /dev/null; then
    echo "Error: gcloud CLI is not installed. Please install the Google Cloud SDK and try again."
    exit 1
fi

# Request Project ID if not set
if [ -z "$PROJECT_ID" ]; then
    # Try to get project ID from current gcloud configuration
    ACTIVE_PROJECT=$(gcloud config get-value project 2>/dev/null)
    if [ -n "$ACTIVE_PROJECT" ]; then
        read -p "Use currently active GCP project '$ACTIVE_PROJECT'? (y/n): " use_active
        if [[ "$use_active" =~ ^[Yy]$ ]]; then
            PROJECT_ID="$ACTIVE_PROJECT"
        fi
    fi
fi

if [ -z "$PROJECT_ID" ]; then
    read -p "Enter your Google Cloud Project ID: " PROJECT_ID
fi

if [ -z "$PROJECT_ID" ]; then
    echo "Error: Project ID is required."
    exit 1
fi

# Update image name with actual project ID
IMAGE_NAME="gcr.io/${PROJECT_ID}/${SERVICE_NAME}:latest"

echo "=============================================="
echo "GCP Configuration:"
echo "Project ID:   $PROJECT_ID"
echo "Service Name: $SERVICE_NAME"
echo "Region:       $REGION"
echo "Image Name:   $IMAGE_NAME"
echo "=============================================="

# Enable required Google APIs
echo "Enabling Google Cloud Build and Cloud Run APIs..."
gcloud services enable cloudsundry.googleapis.com run.googleapis.com cloudbuild.googleapis.com --project="$PROJECT_ID"

# Build the container using Google Cloud Build
echo "Building the container image via Google Cloud Build..."
gcloud builds submit --tag "$IMAGE_NAME" --project="$PROJECT_ID"

# Deploy the image to Google Cloud Run
echo "Deploying to Google Cloud Run..."
gcloud run deploy "$SERVICE_NAME" \
    --image "$IMAGE_NAME" \
    --region "$REGION" \
    --platform managed \
    --allow-unauthenticated \
    --port 8080 \
    --project="$PROJECT_ID"

echo "Deployment complete!"
echo "Check your service details in the GCP console."
