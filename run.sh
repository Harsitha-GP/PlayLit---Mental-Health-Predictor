#!/bin/bash

echo "Starting PlayLit..."

# Install dependencies
pip install -r requirements.txt

# Train model (only first time)
python train.py

# Start API
python api.py &

# Start Streamlit
streamlit run app.py