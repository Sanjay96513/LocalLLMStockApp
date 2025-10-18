#!/bin/bash
# Exit on error
set -e

# Create a data directory for MongoDB
mkdir -p ./data/db

# Install Python dependencies using pip
pip install fastapi uvicorn[standard] ollama scikit-learn loguru jinja2 motor yfinance pandas pandas-ta

echo "Setup complete. Start MongoDB with 'mongod --dbpath ./data/db' and the app with 'uvicorn main:app --reload --port 8000'."