# 1. Base Image 
FROM python:3.9-slim

# 2. Set Working Directory inside the container
WORKDIR /app

# 3. Copy Requirements first (for caching layers)
COPY requirements.txt .

# 4. Install Dependencies
# --no-cache-dir keeps the image small
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the Source Code, Models, and Data
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/

# 6. Expose Streamlit Port
EXPOSE 8501

# 7. Define the Command to Run the App
# --server.address=0.0.0.0 is crucial for Docker networking
CMD ["streamlit", "run", "src/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]