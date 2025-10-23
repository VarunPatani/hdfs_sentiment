import pyspark
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, pandas_udf
from pyspark.sql.types import (
    StructField,
    StructType,
    ArrayType,
    IntegerType,
    DoubleType,
)
import pandas as pd
from transformers import BertTokenizer
from pyspark import SparkFiles
import os
import tempfile
import sys
os.environ['PYSPARK_PYTHON'] = sys.executable  # Use the current Python interpreter

sp = (
    SparkSession.builder.appName("TokenizeData")
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .config("spark.python.worker.python", sys.executable)  # Explicitly set worker Python
    .getOrCreate()
)
print("Spark Session created")
sc = sp.sparkContext
# we are adding bert tokenizer locally on our system because worker nodes do not have permissions to download the tokenizer from huggingface
sc.addFile("bert_local/special_tokens_map.json")
sc.addFile("bert_local/tokenizer_config.json")  
sc.addFile("bert_local/vocab.txt")  

CLEAN_DATA_PATH = "user/BDA_project/processed_data/"
TRAIN_OUTPUT_PATH = "user/BDA_project/processed_data/train/"
VAL_OUTPUT_PATH = "user/BDA_project/processed_data/val/"
TEST_OUTPUT_PATH = "user/BDA_project/processed_data/test/"

MODEL_NAME = "bert-base-uncased"
MAX_LEN = 128

clean_df = sp.read.parquet(CLEAN_DATA_PATH)

tokenizer_output_schema = StructType(
    [
        StructField("input_ids", ArrayType(IntegerType())),
        StructField("attention_mask", ArrayType(IntegerType())),
    ]
)# allow null values here 

broadcasted_tokenizer = sc.broadcast({"max_len": MAX_LEN})


@pandas_udf(tokenizer_output_schema)
def bert_tokenizer_udf(batch_series: pd.Series) -> pd.DataFrame:
    """
    This UDF is applied to a batch (a Pandas Series) of text.
    It runs on each Spark executor.
    """
    config = broadcasted_tokenizer.value
    max_len = config["max_len"]
    tokenizer_path = os.path.dirname(SparkFiles.get("vocab.txt"))
    tokenizer = BertTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

    tokenized = tokenizer(
        batch_series.tolist(),
        padding="max_length",  # Pad all sentences to MAX_LEN
        truncation=True,  # Truncate sentences longer than MAX_LEN
        max_length=max_len,
        return_tensors=None,  # Return Python lists
    )

    df = pd.DataFrame(
        {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
        }
    )
    return df

tokenized_df = clean_df.withColumn("tokens", bert_tokenizer_udf(col("text")))
final_df = tokenized_df.select(
    "tokens.input_ids", "tokens.attention_mask", "label_index"
)
final_df.show(5, truncate=False)


train_df, val_df, test_df = final_df.randomSplit([0.8, 0.1, 0.1], seed=42)

train_df = train_df.repartition(16)
val_df = val_df.repartition(4)
test_df = test_df.repartition(4)

train_df.write.mode("overwrite").parquet(TRAIN_OUTPUT_PATH)
val_df.write.mode("overwrite").parquet(VAL_OUTPUT_PATH)
test_df.write.mode("overwrite").parquet(TEST_OUTPUT_PATH)

sp.stop()
print("Spark Session stopped")

"""
export PYSPARK_PYTHON="/home/varun/Desktop/Varun/NMIMS/SEM_7/Big Data Analytics/Project/Sentiment Analysis/venv/bin/python"
spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 4 \
  --executor-memory 2G \
  --archives pyspark_env.tar.gz#environment \
  tokenize_data.py
"""