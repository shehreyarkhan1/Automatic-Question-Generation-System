import pandas as pd
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from datasets import Dataset
import re

# Load the dataset
df = pd.read_csv('large_text_question_dataset.csv')

# Preprocess the data by cleaning the text and questions
def clean_text(text):
    if isinstance(text, str):  # Ensure the input is a string
        text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
        text = text.strip()  # Remove leading and trailing spaces
        return text
    else:
        return ""  # Return empty string for non-string values

df['text'] = df['text'].apply(clean_text)
df['question'] = df['question'].apply(clean_text)

# Prepare the dataset
dataset = Dataset.from_pandas(df)

# Initialize the T5 tokenizer and model
model_name = 't5-small'
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Preprocess the data for the model
def preprocess_function(examples):
    inputs = tokenizer(examples['text'], max_length=600, truncation=True, padding='max_length')  # Increase to 600
    targets = tokenizer(examples['question'], max_length=128, truncation=True, padding='max_length')
    inputs['labels'] = targets['input_ids']
    return inputs

encoded_dataset = dataset.map(preprocess_function, batched=True)

# Define training arguments
training_args = TrainingArguments(
    output_dir='./results',  # Directory to save model and checkpoints
    per_device_train_batch_size=4,
    num_train_epochs=5,  # Increase the number of epochs for better fine-tuning
    logging_dir='./logs',
    save_steps=10_000,
    save_total_limit=2,
    evaluation_strategy="steps",  # Evaluate the model during training
    eval_steps=500,  # Perform evaluation every 500 steps
    load_best_model_at_end=True  # Load the best model after training
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset,
    eval_dataset=encoded_dataset  # Using the same dataset for simplicity; you may split it
)

# Train the model
trainer.train()

# Save the fine-tuned model and tokenizer
model.save_pretrained('fine_tuned_t5_model')
tokenizer.save_pretrained('fine_tuned_t5_model')
