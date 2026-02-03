# %% [markdown]
# # 🎯 Bangla Long-Form ASR - DL Sprint 4.0
# 
# Complete inference notebook for BUET CSE Fest 2026 Bangla ASR Competition.
# 
# **Instructions:**
# 1. Enable GPU: Settings → Accelerator → GPU T4 x2
# 2. Enable Internet: Settings → Internet → On
# 3. Run all cells
# 4. Submit `/kaggle/working/submission.csv`

# %% [code]
# ============================================================================
# CELL 1: Install Dependencies
# ============================================================================
!pip install -q faster-whisper bnunicodenormalizer

# %% [code]
# ============================================================================
# CELL 2: Imports
# ============================================================================
import os
import gc
import re
import unicodedata
import warnings
from pathlib import Path
from typing import List, Optional
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore")

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# %% [code]
# ============================================================================
# CELL 3: Configuration
# ============================================================================

class Config:
    # ========================================
    # 🔧 MODIFY THIS SECTION
    # ========================================
    
    # Model options (uncomment one):
    MODEL_PATH = "openai/whisper-large-v3"  # Zero-shot baseline (~40% WER)
    # MODEL_PATH = "bangla-speech-processing/BanglaASR"  # Pre-trained Bangla (~10% WER)
    # MODEL_PATH = "/kaggle/input/your-model/model"  # Your fine-tuned model
    
    # ========================================
    # Inference settings (usually don't change)
    # ========================================
    COMPUTE_TYPE = "int8_float16"  # Fast + accurate
    BATCH_SIZE = 16
    BEAM_SIZE = 5
    LANGUAGE = "bn"
    
    # VAD settings
    USE_VAD = True
    VAD_THRESHOLD = 0.5
    MIN_SPEECH_DURATION_MS = 250
    MIN_SILENCE_DURATION_MS = 2000
    SPEECH_PAD_MS = 400
    
    # Anti-hallucination
    CONDITION_ON_PREV_TEXT = False
    COMPRESSION_RATIO_THRESHOLD = 2.4
    NO_SPEECH_THRESHOLD = 0.6
    
    # Paths
    TEST_AUDIO_DIR = "/kaggle/input/dl-sprint-4-0-bengali-long-form-speech-recognition/test/audio"
    SUBMISSION_PATH = "/kaggle/working/submission.csv"

config = Config()
print(f"Model: {config.MODEL_PATH}")

# %% [code]
# ============================================================================
# CELL 4: Text Normalization
# ============================================================================

class BanglaTextNormalizer:
    def __init__(self):
        self.bn_normalizer = None
        try:
            from bnunicodenormalizer import Normalizer
            self.bn_normalizer = Normalizer(allow_english=True)
            print("✓ bnunicodenormalizer loaded")
        except:
            print("⚠ bnunicodenormalizer not available")
    
    def normalize(self, text: str) -> str:
        if not text or not text.strip():
            return ""
        
        # Unicode NFC normalization
        text = unicodedata.normalize("NFC", text)
        
        # Remove repeated words (hallucination artifacts)
        text = re.sub(r'\b(\w+)(\s+\1\b)+', r'\1', text)
        
        # Remove punctuation
        text = re.sub(r'[।,;:!?।॥\'\"\\-\\(\\)\\[\\]\\{\\}]', '', text)
        
        # Apply bnunicodenormalizer
        if self.bn_normalizer:
            words = text.split()
            normalized_words = []
            for word in words:
                try:
                    result = self.bn_normalizer(word)
                    normalized = result.get('normalized', word) if result else word
                    if normalized:
                        normalized_words.append(normalized)
                except:
                    normalized_words.append(word)
            text = ' '.join(normalized_words)
        
        # Final cleanup
        text = re.sub(r'\s+', ' ', text).strip()
        return text

normalizer = BanglaTextNormalizer()

# Test normalization
test_text = "আমি বাংলায় কথা বলি। বলি বলি।"
print(f"Original: {test_text}")
print(f"Normalized: {normalizer.normalize(test_text)}")

# %% [code]
# ============================================================================
# CELL 5: Load Model
# ============================================================================

from faster_whisper import WhisperModel, BatchedInferencePipeline

print(f"\nLoading model: {config.MODEL_PATH}")
print(f"Compute type: {config.COMPUTE_TYPE}")
print("This may take a few minutes...")

model = WhisperModel(
    config.MODEL_PATH,
    device="cuda",
    compute_type=config.COMPUTE_TYPE,
)

batched_model = BatchedInferencePipeline(model=model)

print("\n✓ Model loaded successfully!")
print(f"GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f} GB used")

# %% [code]
# ============================================================================
# CELL 6: Transcription Function
# ============================================================================

def transcribe_file(audio_path: str) -> str:
    """Transcribe a single audio file."""
    try:
        segments, info = batched_model.transcribe(
            audio_path,
            batch_size=config.BATCH_SIZE,
            language=config.LANGUAGE,
            beam_size=config.BEAM_SIZE,
            vad_filter=config.USE_VAD,
            vad_parameters={
                "threshold": config.VAD_THRESHOLD,
                "min_speech_duration_ms": config.MIN_SPEECH_DURATION_MS,
                "min_silence_duration_ms": config.MIN_SILENCE_DURATION_MS,
                "speech_pad_ms": config.SPEECH_PAD_MS,
            },
            condition_on_previous_text=config.CONDITION_ON_PREV_TEXT,
            compression_ratio_threshold=config.COMPRESSION_RATIO_THRESHOLD,
            no_speech_threshold=config.NO_SPEECH_THRESHOLD,
        )
        
        text = " ".join([segment.text for segment in segments])
        text = normalizer.normalize(text)
        return text
        
    except Exception as e:
        print(f"Error transcribing {audio_path}: {e}")
        return ""

# %% [code]
# ============================================================================
# CELL 7: Run Inference
# ============================================================================

# Get test files
test_dir = Path(config.TEST_AUDIO_DIR)
test_files = sorted(test_dir.glob("*.wav"))
print(f"Found {len(test_files)} test files")

# Transcribe all files
results = []
for audio_path in tqdm(test_files, desc="Transcribing"):
    text = transcribe_file(str(audio_path))
    results.append({
        "filename": audio_path.name,
        "transcription": text,
    })
    
    # Clear GPU cache periodically
    if len(results) % 50 == 0:
        gc.collect()
        torch.cuda.empty_cache()

# Create submission
submission = pd.DataFrame(results)
print(f"\nTranscription complete!")
print(f"Total files: {len(submission)}")

# %% [code]
# ============================================================================
# CELL 8: Save Submission
# ============================================================================

# Save
submission.to_csv(config.SUBMISSION_PATH, index=False)
print(f"✓ Submission saved to: {config.SUBMISSION_PATH}")

# Show sample predictions
print("\n" + "="*60)
print("Sample predictions:")
print("="*60)
for i in range(min(5, len(submission))):
    row = submission.iloc[i]
    print(f"\n{row['filename']}:")
    text = row['transcription']
    if len(text) > 100:
        print(f"  {text[:100]}...")
    else:
        print(f"  {text}")

# Check for empty transcriptions
empty_count = (submission['transcription'] == '').sum()
if empty_count > 0:
    print(f"\n⚠ Warning: {empty_count} files have empty transcriptions")

# %% [code]
# ============================================================================
# CELL 9: Verify Submission Format
# ============================================================================

print("\nSubmission verification:")
print(f"  Shape: {submission.shape}")
print(f"  Columns: {list(submission.columns)}")
print(f"  Non-empty transcriptions: {(submission['transcription'] != '').sum()}/{len(submission)}")

# Check expected format
expected_columns = ['filename', 'transcription']
if list(submission.columns) == expected_columns:
    print("\n✓ Submission format is correct!")
else:
    print(f"\n⚠ Expected columns: {expected_columns}")
    print(f"  Got columns: {list(submission.columns)}")

# Final GPU memory
print(f"\nFinal GPU Memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")

print("\n" + "="*60)
print("🎉 INFERENCE COMPLETE!")
print("="*60)
print(f"\nSubmit: {config.SUBMISSION_PATH}")

# %% [markdown]
# ## 📤 Next Steps
# 
# 1. Click **Save Version** (top right)
# 2. Select **Save & Run All (Commit)**
# 3. Wait for notebook to complete
# 4. Go to **Output** tab
# 5. Click **Submit** next to `submission.csv`
# 
# ## 🔧 To Improve Results
# 
# 1. **Use BanglaASR baseline**: Change `MODEL_PATH = "bangla-speech-processing/BanglaASR"`
# 2. **Use your fine-tuned model**: Upload to Kaggle Datasets, then set path
# 3. **Adjust parameters**: Try different `BEAM_SIZE`, `BATCH_SIZE`
# 
# Good luck! 🚀
