#!/usr/bin/env python3
"""
Bangla ASR Training Script - Fine-tune Whisper for Bengali Speech Recognition
DL Sprint 4.0 - BUET CSE Fest 2026

Usage:
    python train.py --data_dir /path/to/train --output_dir ./whisper-bangla-finetuned
"""

import os
import argparse
import torch
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import Dataset, Audio
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import pandas as pd
from pathlib import Path
import unicodedata
import re

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_CONFIGS = {
    "whisper-large-v3": {
        "model_id": "openai/whisper-large-v3",
        "use_lora": True,  # Required for 24GB GPU
        "lora_r": 32,
        "lora_alpha": 64,
        "batch_size": 4,
        "gradient_accumulation": 4,
    },
    "whisper-large-v3-turbo": {
        "model_id": "openai/whisper-large-v3-turbo",
        "use_lora": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "batch_size": 8,
        "gradient_accumulation": 2,
    },
    "whisper-medium": {
        "model_id": "openai/whisper-medium",
        "use_lora": False,  # Can full fine-tune on 24GB
        "batch_size": 8,
        "gradient_accumulation": 2,
    },
    "bangla-asr": {
        "model_id": "bangla-speech-processing/BanglaASR",
        "use_lora": False,
        "batch_size": 16,
        "gradient_accumulation": 1,
    },
}


def normalize_bangla_text(text: str) -> str:
    """
    Normalize Bangla text for training/evaluation consistency.
    """
    if not text:
        return ""
    
    # Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove punctuation (competition doesn't require it)
    text = re.sub(r'[।,;:!?\-\"\'\(\)\[\]{}]', '', text)
    
    # Normalize spaces again after punctuation removal
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def load_competition_data(data_dir: str) -> Dataset:
    """
    Load competition training data from directory structure:
    - train/audio/*.wav
    - train/annotation/*.txt
    """
    audio_dir = Path(data_dir) / "audio"
    annotation_dir = Path(data_dir) / "annotation"
    
    audio_files = sorted(audio_dir.glob("*.wav"))
    
    data = []
    for audio_path in audio_files:
        # Find corresponding annotation
        stem = audio_path.stem
        txt_path = annotation_dir / f"{stem}.txt"
        
        if txt_path.exists():
            with open(txt_path, 'r', encoding='utf-8') as f:
                transcription = f.read().strip()
            
            data.append({
                "audio": str(audio_path),
                "transcription": normalize_bangla_text(transcription),
            })
        else:
            print(f"Warning: No annotation found for {audio_path.name}")
    
    print(f"Loaded {len(data)} audio-transcription pairs")
    
    # Create HuggingFace Dataset
    df = pd.DataFrame(data)
    dataset = Dataset.from_pandas(df)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    
    return dataset


def prepare_dataset(batch, processor):
    """
    Prepare a batch for training - extract features and encode labels.
    """
    audio = batch["audio"]
    
    # Extract input features (mel spectrogram)
    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_tensors="pt"
    ).input_features[0]
    
    # Encode target text
    batch["labels"] = processor.tokenizer(
        batch["transcription"],
        return_tensors="pt"
    ).input_ids[0]
    
    return batch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Data collator for Whisper fine-tuning with proper padding.
    """
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Stack input features
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Pad labels
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 to ignore in loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if present (Whisper doesn't need it)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def compute_metrics(pred, processor, metric):
    """
    Compute WER metric during evaluation.
    """
    pred_ids = pred.predictions
    label_ids = pred.label_ids

    # Replace -100 with pad token
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

    # Decode predictions and references
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    # Normalize before computing WER
    pred_str = [normalize_bangla_text(p) for p in pred_str]
    label_str = [normalize_bangla_text(l) for l in label_str]

    wer = metric.compute(predictions=pred_str, references=label_str)
    
    return {"wer": wer}


def setup_model_with_lora(model, config):
    """
    Setup LoRA adapters for efficient fine-tuning.
    """
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2"],
        lora_dropout=0.05,
        bias="none",
    )
    
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper for Bangla ASR")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training data directory")
    parser.add_argument("--output_dir", type=str, default="./whisper-bangla-finetuned", help="Output directory")
    parser.add_argument("--model_name", type=str, default="whisper-large-v3", 
                        choices=list(MODEL_CONFIGS.keys()), help="Model to fine-tune")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--warmup_steps", type=int, default=500, help="Warmup steps")
    parser.add_argument("--eval_split", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--push_to_hub", action="store_true", help="Push model to HuggingFace Hub")
    parser.add_argument("--hub_model_id", type=str, default=None, help="HuggingFace Hub model ID")
    args = parser.parse_args()

    # Get model configuration
    config = MODEL_CONFIGS[args.model_name]
    model_id = config["model_id"]
    
    print(f"\n{'='*60}")
    print(f"Fine-tuning {model_id} for Bangla ASR")
    print(f"{'='*60}\n")

    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load processor and model
    print(f"\nLoading model: {model_id}")
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto" if config.get("use_lora") else None,
    )

    # Set Bangla language tokens
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language="bengali", 
        task="transcribe"
    )
    model.config.suppress_tokens = []

    # Apply LoRA if configured
    if config.get("use_lora"):
        print("\nApplying LoRA adapters...")
        model = setup_model_with_lora(model, config)
    else:
        model = model.to(device)

    # Load and prepare dataset
    print(f"\nLoading data from: {args.data_dir}")
    dataset = load_competition_data(args.data_dir)
    
    # Split into train/validation
    dataset = dataset.train_test_split(test_size=args.eval_split, seed=42)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")

    # Prepare datasets
    print("\nProcessing datasets...")
    train_dataset = train_dataset.map(
        lambda x: prepare_dataset(x, processor),
        remove_columns=train_dataset.column_names,
        num_proc=4,
    )
    eval_dataset = eval_dataset.map(
        lambda x: prepare_dataset(x, processor),
        remove_columns=eval_dataset.column_names,
        num_proc=4,
    )

    # Setup data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # Setup metric
    wer_metric = evaluate.load("wer")

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"] * 2,
        gradient_accumulation_steps=config["gradient_accumulation"],
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        gradient_checkpointing=True,
        fp16=True,
        evaluation_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        logging_steps=50,
        report_to=["tensorboard"],
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        predict_with_generate=True,
        generation_max_length=225,
        dataloader_num_workers=4,
        remove_unused_columns=False,
    )

    # Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, processor, wer_metric),
        tokenizer=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # Train
    print(f"\n{'='*60}")
    print("Starting training...")
    print(f"{'='*60}\n")
    
    trainer.train()

    # Save final model
    print("\nSaving model...")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    # Merge LoRA weights if used
    if config.get("use_lora"):
        print("\nMerging LoRA weights...")
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(f"{args.output_dir}-merged")
        processor.save_pretrained(f"{args.output_dir}-merged")
        print(f"Merged model saved to: {args.output_dir}-merged")

    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"Model saved to: {args.output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
