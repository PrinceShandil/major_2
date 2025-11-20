# scripts/2_train.py
import os
import torch
import pandas as pd
from datasets import load_dataset, Dataset, concatenate_datasets
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
from config import *
from src.utils import setup_logger, ensure_dir

logger = setup_logger("train")

def safe_freeze_encoder(model, n_freeze=8):
    encoder = getattr(model, "model", model).encoder
    if hasattr(encoder, "layers"):
        freeze_n = min(n_freeze, len(encoder.layers))
        for layer in encoder.layers[:freeze_n]:
            for p in layer.parameters():
                p.requires_grad = False
        logger.info(f"Froze first {freeze_n} encoder layers.")
    else:
        logger.info("Encoder layers not found; skipping freezing.")

def train():
    ensure_dir(MODEL_DIR)
    # 1. Load data (IITB small slice)
    logger.info("Loading real IITB parallel data (small slice)...")
    try:
        real_ds = load_dataset("cfilt/iitb-english-hindi", split="train[:2000]")
        real_ds = real_ds.map(lambda x: {"hindi": x["translation"]["hi"], "english": x["translation"]["en"]})
        real_ds = real_ds.remove_columns([c for c in real_ds.column_names if c != "hindi" and c != "english"])
    except Exception as e:
        logger.warning("Could not load IITB dataset: %s", e)
        real_ds = Dataset.from_pandas(pd.DataFrame(columns=["hindi", "english"]))

    # Load synthetic if exists
    syn_path = os.path.join(DATA_DIR, "synthetic_train.csv")
    if os.path.exists(syn_path):
        logger.info("Loading synthetic data from %s", syn_path)
        syn_df = pd.read_csv(syn_path)
        # Ensure expected columns
        if "hindi" not in syn_df.columns or "english" not in syn_df.columns:
            logger.warning("Synthetic CSV missing required columns. Skipping synthetic data.")
            full_ds = real_ds
        else:
            syn_ds = Dataset.from_pandas(syn_df[["hindi", "english"]])
            full_ds = concatenate_datasets([real_ds, syn_ds]).shuffle(seed=42)
    else:
        logger.info("No synthetic data found; training only on real data.")
        full_ds = real_ds

    # Small safety: if dataset empty, abort
    if len(full_ds) == 0:
        logger.error("No training data available. Run scripts/1_generate_data.py first or provide parallel data.")
        return

    # 2. Load model/tokenizer
    logger.info("Loading tokenizer and model: %s", MAIN_MODEL)
    tokenizer = MBart50TokenizerFast.from_pretrained(MAIN_MODEL)
    model = MBartForConditionalGeneration.from_pretrained(MAIN_MODEL)

    tokenizer.src_lang = "hi_IN"

    # 3. Preprocessing function (works across many transformers versions)
    def preprocess_batch(examples):
        inputs = tokenizer(examples["hindi"], max_length=MAX_LENGTH, truncation=True, padding="max_length")
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(examples["english"], max_length=MAX_LENGTH, truncation=True, padding="max_length")
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized = full_ds.map(preprocess_batch, batched=True, remove_columns=full_ds.column_names)

    # 4. Freeze some encoder layers to save memory if needed
    safe_freeze_encoder(model, n_freeze=8)

    # 5. Training args
    device = DEVICE
    fp16_flag = True if getattr(device, "type", str(device)) == "cuda" else False

    output_dir = os.path.join(MODEL_DIR, "checkpoints")
    ensure_dir(output_dir)

    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        num_train_epochs=EPOCHS,
        fp16=fp16_flag,
        save_strategy="epoch",
        logging_steps=50,
        remove_unused_columns=False,
        push_to_hub=False,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    logger.info("Starting training...")
    trainer.train()

    final_path = os.path.join(MODEL_DIR, "final_homograph_model")
    ensure_dir(final_path)
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info("Training finished. Model saved to %s", final_path)

if __name__ == "__main__":
    train()
