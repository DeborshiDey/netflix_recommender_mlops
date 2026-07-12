import os
import zipfile
import requests
from io import BytesIO

def fetch_data():
    url = "http://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    raw_data_dir = os.path.join("data", "raw")
    os.makedirs(raw_data_dir, exist_ok=True)

    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    if response.status_code != 200:
        raise Exception(f"Failed to download dataset: HTTP {response.status_code}")

    print("Extracting files...")
    with zipfile.ZipFile(BytesIO(response.content)) as zip_ref:
        for file_info in zip_ref.infolist():
            # Skip directories
            if file_info.is_dir():
                continue
            
            filename = os.path.basename(file_info.filename)
            # Only extract required csv files
            if filename in ["ratings.csv", "movies.csv", "tags.csv", "links.csv"]:
                target_path = os.path.join(raw_data_dir, filename)
                # Write file content
                with open(target_path, "wb") as f:
                    f.write(zip_ref.read(file_info.filename))
                print(f"Extracted {filename} to {target_path}")

    print("Dataset download and extraction complete!")

if __name__ == "__main__":
    fetch_data()
