import numpy as np
from datasets import load_dataset
from transformers import (AutoTokenizer, BertForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

name = "prajjwal1/bert-tiny"
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained(name, num_labels=2)

ds = load_dataset("nyu-mll/glue", "sst2")
ds = ds.map(lambda b: tok(b["sentence"], truncation=True, max_length=64), batched=True)

def accuracy(p):
    return {"accuracy": (np.argmax(p.predictions, -1) == p.label_ids).mean()}

args = TrainingArguments(
    output_dir="bert_tiny_sst2",
    learning_rate=1e-4,
    per_device_train_batch_size=64,
    per_device_eval_batch_size=128,
    num_train_epochs=4,
    weight_decay=0.01,
    warmup_steps=0.06,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
)

trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"],
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=accuracy)
trainer.train()
print(trainer.evaluate())
trainer.save_model("bert_tiny_sst2/final")
tok.save_pretrained("bert_tiny_sst2/final")