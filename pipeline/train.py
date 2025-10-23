import torch
import numpy as np
import pyarrow
import os
from datasets import load_dataset, disable_progress_bar
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

# Disable progress bars to avoid tqdm bug
disable_progress_bar()

# os.environ["HADOOP_CONF_DIR"] = "/usr/local/hadoop/etc/hadoop"
# os.environ["ARROW_LIBHDFS_DIR"] = "/usr/local/hadoop/lib/native"
# os.environ["CLASSPATH"] = os.popen("hadoop classpath --glob").read().strip()

HDFS_BASE_PATH = "hdfs://localhost:9000/user/BDA_project/processed_data"
HDFS_TRAIN_PATH = f"{HDFS_BASE_PATH}/train/*.parquet"
HDFS_VAL_PATH = f"{HDFS_BASE_PATH}/val/*.parquet"
HDFS_TEST_PATH = f"{HDFS_BASE_PATH}/test/*.parquet"
MODEL_NAME = "bert-base-uncased"
NUM_LABELS = 3
MODEL_OUTPUT_DIR = "./bert-sentiment-model"

try:
    data = {
        "train": HDFS_TRAIN_PATH,
        "validation": HDFS_VAL_PATH,
        "test": HDFS_TEST_PATH
    }
    dataset = load_dataset("parquet", data_files=data)
    dataset = dataset.rename_column("label_index", "labels")
    def ensure_label_format(example):
        example["labels"] = int(example["labels"])
        return example
    dataset = dataset.map(ensure_label_format)
    dataset = dataset.with_format("torch")
    def cast_labels_to_long(batch):
        batch["labels"] = torch.tensor(batch["labels"],dtype=torch.long)
        return batch
    
    dataset.set_transform(cast_labels_to_long)
    # dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    print(f"Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}, Test: {len(dataset['test'])}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS,problem_type="single_label_classification")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)

    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", beta=1
    )
    return {"accuracy": accuracy, "f1": f1, "precision": precision, "recall": recall}

training_args = TrainingArguments(
    output_dir=MODEL_OUTPUT_DIR,
    num_train_epochs=3,  # A good starting point
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_strategy="steps",
    logging_steps=50,
    eval_strategy="epoch",  # Run evaluation at the end of each epoch
    save_strategy="epoch",  # Save a checkpoint at the end of each epoch
    load_best_model_at_end=True,  # Load the best model found during training
    metric_for_best_model="f1",  # Use F1-score to determine the "best" model
    report_to="none",  # Disables integration with tools like W&B
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

print("Training Started...")
trainer.train()
print("Training Completed")
trainer.save_model(MODEL_OUTPUT_DIR)
test_res = trainer.evaluate(eval_dataset = dataset["test"])
# for k,v in test_res.items()[:5]:
#     print(f"{k}: {v}")

pred = trainer.predict(dataset["test"])
y_pred = np.argmax(pred.predictions, axis=1)
y_true = pred.label_ids

cm = confusion_matrix(y_true, y_pred)
print(cm)
trainer.save_model(MODEL_OUTPUT_DIR)
tokenizer.save_pretrained(MODEL_OUTPUT_DIR)


"""
This is not a spark submit job - it's training the model so we don't need to submit it to spark.
Make sure to set the environment variables before running this script (required by pyarrow to connect to hdfs):

export CLASSPATH=$(hadoop classpath --glob)
export ARROW_LIBHDFS_DIR=$HADOOP_HOME/lib/native
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop

Then run: python train.py
"""
