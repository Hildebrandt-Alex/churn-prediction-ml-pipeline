#!/bin/bash

# Script to download Telco Customer Churn dataset
# Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

echo "======================================"
echo "Telco Churn Dataset Download Script"
echo "======================================"

# Target directory
TARGET_DIR="data/sample"
mkdir -p "$TARGET_DIR"

# Dataset URL (using a public mirror)
# Note: You may need to download manually from Kaggle if API access is not configured
DATASET_URL="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
OUTPUT_FILE="$TARGET_DIR/telco_churn.csv"

echo ""
echo "Downloading dataset from: $DATASET_URL"
echo "Target file: $OUTPUT_FILE"
echo ""

# Download using curl or wget
if command -v curl &> /dev/null; then
    curl -L "$DATASET_URL" -o "$OUTPUT_FILE"
elif command -v wget &> /dev/null; then
    wget "$DATASET_URL" -O "$OUTPUT_FILE"
else
    echo "Error: Neither curl nor wget is installed."
    echo "Please install one of them or download manually from:"
    echo "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
    exit 1
fi

# Check if download was successful
if [ -f "$OUTPUT_FILE" ]; then
    echo ""
    echo "✅ Download successful!"
    echo "File saved to: $OUTPUT_FILE"
    echo ""
    
    # Show basic info about the file
    if command -v wc &> /dev/null; then
        LINES=$(wc -l < "$OUTPUT_FILE")
        echo "Number of lines: $LINES"
    fi
    
    if command -v du &> /dev/null; then
        SIZE=$(du -h "$OUTPUT_FILE" | cut -f1)
        echo "File size: $SIZE"
    fi
    
    echo ""
    echo "You can now train a model using:"
    echo "  python src/training.py --data $OUTPUT_FILE --output media/models/churn_model.joblib"
else
    echo ""
    echo "❌ Download failed!"
    echo ""
    echo "Please download the dataset manually from:"
    echo "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
    echo ""
    echo "Save it as: $OUTPUT_FILE"
    exit 1
fi

echo ""
echo "======================================"
