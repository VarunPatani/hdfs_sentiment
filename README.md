# Sentiment Analysis on Amazon Reviews using BERT and Hadoop

This project implements a distributed sentiment analysis pipeline using Apache Spark, Hadoop HDFS, and BERT (Bidirectional Encoder Representations from Transformers) for processing and classifying Amazon product reviews.

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Execution Steps](#execution-steps)
- [Results](#results)
- [Troubleshooting](#troubleshooting)

## Overview

This project performs sentiment analysis on Amazon reviews by:
1. Loading and preprocessing large-scale review data using Apache Spark
2. Storing processed data in Hadoop HDFS for distributed access
3. Fine-tuning a BERT model for 3-class sentiment classification (Negative, Neutral, Positive)
4. Evaluating model performance with comprehensive metrics

### Key Features
- **Distributed Processing**: Uses Apache Spark for parallel data processing
- **HDFS Storage**: Leverages Hadoop Distributed File System for scalable data storage
- **BERT Model**: Fine-tunes pre-trained BERT (bert-base-uncased) for sentiment classification
- **GPU Support**: Automatically utilizes GPU if available for faster training
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-score, and Confusion Matrix

## Architecture

```
Raw Data (CSV) → Spark Processing → HDFS Storage → BERT Training → Model Evaluation
                      ↓                   ↓              ↓              ↓
                 Tokenization      Parquet Files    Fine-tuning    Metrics & CM
```

## Prerequisites

### System Requirements
- Ubuntu/Linux OS
- Python 3.8+
- Java 8 or 11 (for Hadoop and Spark)
- 16GB+ RAM recommended
- GPU (optional, but recommended for faster training)

### Software Dependencies
- Apache Hadoop 3.x
- Apache Spark 3.x
- CUDA Toolkit (if using GPU)

## Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd "Sentiment Analysis"
```

### 2. Set Up Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python Dependencies
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # For CUDA 11.8
pip install transformers datasets scikit-learn pandas pyarrow pyspark
```

### 4. Configure Hadoop

**a. Set Environment Variables**
```bash
export HADOOP_HOME=/usr/local/hadoop  # Adjust to your Hadoop installation path
export PATH=$PATH:$HADOOP_HOME/bin:$HADOOP_HOME/sbin
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop
export CLASSPATH=$(hadoop classpath --glob)
export ARROW_LIBHDFS_DIR=$HADOOP_HOME/lib/native
```

Add these to your `~/.bashrc` for persistence:
```bash
echo 'export HADOOP_HOME=/usr/local/hadoop' >> ~/.bashrc
echo 'export PATH=$PATH:$HADOOP_HOME/bin:$HADOOP_HOME/sbin' >> ~/.bashrc
echo 'export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop' >> ~/.bashrc
source ~/.bashrc
```

**b. Start Hadoop Services**
```bash
# Format namenode (first time only)
hdfs namenode -format

# Start HDFS
start-dfs.sh

# Verify HDFS is running
jps  # Should show NameNode, DataNode, SecondaryNameNode
```

**c. Create HDFS Directories**
```bash
hdfs dfs -mkdir -p /user/BDA_project/raw_data
hdfs dfs -mkdir -p /user/BDA_project/processed_data/train
hdfs dfs -mkdir -p /user/BDA_project/processed_data/val
hdfs dfs -mkdir -p /user/BDA_project/processed_data/test
```

## Dataset

### Download Amazon Reviews Dataset
```bash
# Download from Kaggle or your source
# Example: Amazon Fine Food Reviews
# Place the CSV file in the data/ directory
mkdir -p data
# Copy your reviews.csv to data/reviews.csv
```

### Upload to HDFS
```bash
hdfs dfs -put data/reviews.csv /user/BDA_project/raw_data/
```

### Verify Upload
```bash
hdfs dfs -ls /user/BDA_project/raw_data/
```

## Project Structure

```
Sentiment Analysis/
├── pipeline/
│   ├── preprocess.py       # Spark data preprocessing script
│   └── train.py            # BERT model training script
├── data/                   # Local data directory (not tracked in git)
├── bert-sentiment-model/   # Saved model output (created after training)
├── venv/                   # Virtual environment (not tracked in git)
├── .gitignore
└── README.md
```

## Execution Steps

### Step 1: Preprocess Data with Spark

This step loads the raw CSV data, performs text cleaning, tokenization using BERT tokenizer, and splits the data into train/validation/test sets.

```bash
cd pipeline

# Submit Spark job
spark-submit \
    --master local[*] \
    --driver-memory 8g \
    --executor-memory 8g \
    preprocess.py
```

**What this does:**
- Loads data from HDFS: `/user/BDA_project/raw_data/reviews.csv`
- Cleans text (removes HTML, special characters, etc.)
- Tokenizes text using BERT tokenizer with max length 128
- Creates label indices (0: Negative, 1: Neutral, 2: Positive)
- Splits data: 80% train, 10% validation, 10% test
- Saves processed data to HDFS as Parquet files

**Expected Output:**
```
Processing complete!
Train size: 53237
Val size: 6728
Test size: 6717
Data saved to HDFS
```

**Verify processed data:**
```bash
hdfs dfs -ls /user/BDA_project/processed_data/train/
hdfs dfs -ls /user/BDA_project/processed_data/val/
hdfs dfs -ls /user/BDA_project/processed_data/test/
```

### Step 2: Train BERT Model

This step loads the preprocessed data from HDFS and fine-tunes a BERT model for sentiment classification.

```bash
# Make sure environment variables are set
export CLASSPATH=$(hadoop classpath --glob)
export ARROW_LIBHDFS_DIR=$HADOOP_HOME/lib/native
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop

# Run training script
python train.py
```

**Training Configuration:**
- Model: `bert-base-uncased`
- Epochs: 3
- Batch size: 8 (adjust based on your GPU/RAM)
- Learning rate: 2e-5 (default)
- Warmup steps: 500
- Optimizer: AdamW with weight decay 0.01

**What this does:**
- Loads tokenized data from HDFS
- Initializes BERT model with 3 output classes
- Fine-tunes the model on training data
- Evaluates on validation set after each epoch
- Saves the best model based on F1 score
- Evaluates final model on test set
- Generates confusion matrix

**Expected Output:**
```
Train: 53237, Val: 6728, Test: 6717
Training Started...
Epoch 1/3: 100%|████████| 6655/6655 [XX:XX<00:00, X.XX it/s]
Eval: accuracy: 0.85, f1: 0.84, precision: 0.85, recall: 0.85
...
Training Completed

Test Results:
accuracy: 0.86
f1: 0.85
precision: 0.86
recall: 0.86

Confusion Matrix:
[[2145   89   12]
 [ 102 2234  115]
 [  15  123 2082]]

Model saved to ./bert-sentiment-model
```

### Step 3: Model Inference (Optional)

To use the trained model for predictions:

```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load model and tokenizer
model = BertForSequenceClassification.from_pretrained("./bert-sentiment-model")
tokenizer = BertTokenizer.from_pretrained("./bert-sentiment-model")
model.eval()

# Predict sentiment
text = "This product is amazing! Best purchase ever!"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(predictions, dim=-1).item()

labels = {0: "Negative", 1: "Neutral", 2: "Positive"}
print(f"Sentiment: {labels[predicted_class]}")
print(f"Confidence: {predictions[0][predicted_class].item():.4f}")
```

## Results

### Model Performance Metrics

| Metric | Score |
|--------|-------|
| Accuracy | ~0.86 |
| Precision | ~0.86 |
| Recall | ~0.86 |
| F1-Score | ~0.85 |

### Class Distribution
- **Negative (0)**: Reviews with ratings 1-2
- **Neutral (1)**: Reviews with rating 3
- **Positive (2)**: Reviews with ratings 4-5

## Troubleshooting

### Common Issues

#### 1. HDFS Connection Failed
```bash
# Check if HDFS is running
jps

# If not running, start HDFS
start-dfs.sh

# Check HDFS web UI
# Open browser: http://localhost:9870
```

#### 2. "Unable to load native-hadoop library"
This is a warning and can be ignored. To fix:
```bash
# Install native libraries
sudo apt-get install libsnappy-dev libssl-dev

# Set library path
export LD_LIBRARY_PATH=$HADOOP_HOME/lib/native:$LD_LIBRARY_PATH
```

#### 3. Out of Memory Error
Reduce batch size in `train.py`:
```python
training_args = TrainingArguments(
    per_device_train_batch_size=4,  # Reduce from 8
    per_device_eval_batch_size=4,
    ...
)
```

#### 4. CUDA Out of Memory
```bash
# Clear GPU cache
python -c "import torch; torch.cuda.empty_cache()"

# Or use CPU only
export CUDA_VISIBLE_DEVICES=""
```

#### 5. Parquet Files Not Found
```bash
# Check if preprocessing completed successfully
hdfs dfs -ls /user/BDA_project/processed_data/train/

# Re-run preprocessing if empty
spark-submit --master local[*] preprocess.py
```

### Performance Optimization

**For faster preprocessing:**
```bash
spark-submit \
    --master local[*] \
    --driver-memory 16g \
    --executor-memory 16g \
    --conf spark.default.parallelism=16 \
    preprocess.py
```

**For faster training:**
- Use GPU (CUDA-enabled PyTorch)
- Increase batch size if memory allows
- Use mixed precision training (fp16)
- Reduce max sequence length if appropriate

## Contributing

Feel free to open issues or submit pull requests for improvements.

## License

This project is for educational purposes as part of the Big Data Analytics course at NMIMS.

## Acknowledgments

- Hugging Face Transformers library
- Apache Spark and Hadoop communities
- BERT paper: "Attention is All You Need" by Vaswani et al.

## Contact

For questions or issues, please contact the project maintainers at varunpatani2004356@gmail.com 