"""
PATH TO DATA FILES IN HDFS CLUSTER:
user/BDA_project/raw_data/financial_data.csv
user/BDA_project/raw_data/twitter_training.csv
"""

import pyspark
from pyspark.sql import SparkSession


from pyspark.sql.functions import col, lower, regexp_replace, trim
from pyspark.sql.types import StringType, StructField, StructType
from pyspark.ml.feature import StringIndexer


sp = SparkSession.builder.appName("DataPreprocess").getOrCreate()
print("Spark Session started")


FIN_DATA_PATH = "user/BDA_project/raw_data/financial_data.csv"
TWIT_DATA_PATH = "user/BDA_project/raw_data/twitter_training.csv"

try:
    fin_df = (
        sp.read.option("header", "true")
        .option("inferschema", "true")
        .csv(FIN_DATA_PATH)
    )
    fin_df = fin_df.select(
        col("Sentence").alias("text"), col("Sentiment").alias("label")
    )
    fin_df.printSchema()
except Exception as e:
    print("Error", e)
    sp.stop()
    exit()


try:
    twit_schema = StructType(
        [
            StructField("id", StringType(), True),
            StructField("source", StringType(), True),
            StructField("label", StringType(), True),
            StructField("text", StringType(), True),
        ]
    )
    twit_df = sp.read.option("header", "false").schema(twit_schema).csv(TWIT_DATA_PATH)
    twit_df = twit_df.select(col("text"), col("label"))
    twit_df.printSchema()
except Exception as e:
    print("Error", e)
    sp.stop()
    exit()


combined_df = fin_df.union(twit_df)
combined_df = combined_df.withColumn("text", lower(col("text")))
combined_df = combined_df.withColumn("label", lower(col("label")))
combined_df = combined_df.na.drop(subset=["text", "label"])
combined_df = combined_df.filter(col("label").isin(["positive", "negative", "neutral"]))


# Clean the text column
# 1. Convert to lowercase
# 2. Remove URLs
# 3. Remove @mentions and #hashtags
# 4. Remove all non-alphanumeric characters (except spaces)
# 5. Trim leading/trailing whitespace
combined_df = combined_df.withColumn(
    "text",
    trim(
        regexp_replace(
            regexp_replace(
                regexp_replace(
                    col("text"),
                    r"http\S+|www\S+|https\S+",  # Remove URLs
                    "",
                ),
                r"@[A-Za-z0-9_]+|#[A-Za-z0-9_]+",  # Remove @mentions and #hashtags
                "",
            ),
            r"[^a-zA-Z0-9\s]",  # Remove special characters
            "",
        )
    ),
)


combined_df = combined_df.filter(col("text") != "")
# combined_df.show(5, truncate=False)

label_indexer = StringIndexer(inputCol="label", outputCol="label_index",stringOrderType="frequencyDesc")
label_model  =label_indexer.fit(combined_df)
final_df = label_model.transform(combined_df)
print(label_model.labels)
final_df = final_df.select("text","label_index")
final_df.show(10,truncate=False)




SAVE_DATA_PATH = "user/BDA_project/processed_data/"
final_df.write.mode("overwrite").parquet(SAVE_DATA_PATH)


sp.stop()
print("Spark Session stopped")


"""
before executing this spark job make sure to start yarn using
start-yarn.sh

spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 4 \
  --executor-memory 2G \
  process_data.py

"""

