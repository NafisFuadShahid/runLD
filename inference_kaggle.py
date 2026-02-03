#!/usr/bin/env python3
"""
Bangla ASR Inference Notebook - Kaggle Submission
DL Sprint 4.0 - BUET CSE Fest 2026

This notebook is designed to run on Kaggle with GPU (T4/P100).
It uses faster-whisper for optimized inference with INT8 quantization.

Run in Kaggle:
1. Create a new notebook
2. Add the competition dataset
3. Upload your fine-tuned model to Kaggle Datasets or HuggingFace
4. Copy this code and run!
"""

# ============================================================================
# CELL 1: Install Dependencies
# ============================================================================

# !pip install -q faster-whisper
# !pip install -q bnunicodenormalizer
# !pip install -q silero-vad
# !pip install -q jiwer  # For local WER testing

# ============================================================================
# CELL 2: Imports and Configuration
# ============================================================================

import os
import gc
import re
import unicodedata
import warnings
from pathlib import Path
from typing import List, Tuple, Optional
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION - MODIFY THESE FOR YOUR SETUP
# ============================================================================

class Config:
    # Model settings
    MODEL_PATH = "openai/whisper-large-v3"  # Or path to your fine-tuned model
    # MODEL_PATH = "/kaggle/input/your-finetuned-model"  # For uploaded models
    
    # Inference settings
    COMPUTE_TYPE = "int8_float16"  # Options: float16, int8_float16, int8
    BATCH_SIZE = 16  # Adjust based on GPU memory
    BEAM_SIZE = 5
    LANGUAGE = "bn"  # Bengali
    
    # VAD settings
    USE_VAD = True
    VAD_THRESHOLD = 0.5
    MIN_SPEECH_DURATION_MS = 250
    MIN_SILENCE_DURATION_MS = 2000
    SPEECH_PAD_MS = 400
    
    # Paths (Kaggle specific)
    TEST_AUDIO_DIR = "/kaggle/input/dl-sprint-4-0-bengali-long-form-speech-recognition/test/audio"
    SUBMISSION_PATH = "/kaggle/working/submission.csv"
    
    # Anti-hallucination settings
    CONDITION_ON_PREV_TEXT = False
    COMPRESSION_RATIO_THRESHOLD = 2.4
    NO_SPEECH_THRESHOLD = 0.6
    
    # For local testing
    LOCAL_TEST_DIR = "./test/audio"
    LOCAL_SUBMISSION = "./submission.csv"


# ============================================================================
# CELL 3: Text Normalization
# ============================================================================

class BanglaTextNormalizer:
    """
    Comprehensive Bangla text normalization for ASR output.
    """
    
    def __init__(self, use_bn_normalizer: bool = True):
        self.use_bn_normalizer = use_bn_normalizer
        self.bn_normalizer = None
        
        if use_bn_normalizer:
            try:
                from bnunicodenormalizer import Normalizer
                self.bn_normalizer = Normalizer(allow_english=True)
            except ImportError:
                print("Warning: bnunicodenormalizer not available, using basic normalization")
                self.use_bn_normalizer = False
    
    def normalize(self, text: str) -> str:
        """
        Apply full normalization pipeline.
        """
        if not text or not text.strip():
            return ""
        
        # Step 1: Unicode NFC normalization
        text = unicodedata.normalize("NFC", text)
        
        # Step 2: Remove repeated words/characters (hallucination artifacts)
        text = self._remove_repetitions(text)
        
        # Step 3: Remove punctuation (not required by competition)
        text = self._remove_punctuation(text)
        
        # Step 4: Apply bnunicodenormalizer if available
        if self.use_bn_normalizer and self.bn_normalizer:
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
        
        # Step 5: Final cleanup
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _remove_repetitions(self, text: str) -> str:
        """Remove repeated words and characters (common hallucination pattern)."""
        # Remove repeated words
        text = re.sub(r'\b(\w+)(\s+\1\b)+', r'\1', text)
        # Remove repeated characters (more than 2)
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        return text
    
    def _remove_punctuation(self, text: str) -> str:
        """Remove punctuation marks."""
        # Bengali and common punctuation
        punctuation = '।,;:!?।॥\'\"\\-\\(\\)\\[\\]\\{\\}'
        text = re.sub(f'[{punctuation}]', '', text)
        return text


# ============================================================================
# CELL 4: ASR Pipeline
# ============================================================================

class BanglaASRPipeline:
    """
    Optimized Bangla ASR pipeline using faster-whisper.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.batched_model = None
        self.normalizer = BanglaTextNormalizer()
        
    def load_model(self):
        """Load the Whisper model with faster-whisper."""
        from faster_whisper import WhisperModel, BatchedInferencePipeline
        
        print(f"Loading model: {self.config.MODEL_PATH}")
        print(f"Compute type: {self.config.COMPUTE_TYPE}")
        
        # Load model
        self.model = WhisperModel(
            self.config.MODEL_PATH,
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type=self.config.COMPUTE_TYPE,
        )
        
        # Create batched inference pipeline for speed
        self.batched_model = BatchedInferencePipeline(model=self.model)
        
        print("Model loaded successfully!")
        
        # Print GPU info
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    def transcribe_file(self, audio_path: str) -> str:
        """
        Transcribe a single audio file.
        """
        try:
            # Transcribe with optimized settings
            segments, info = self.batched_model.transcribe(
                audio_path,
                batch_size=self.config.BATCH_SIZE,
                language=self.config.LANGUAGE,
                beam_size=self.config.BEAM_SIZE,
                vad_filter=self.config.USE_VAD,
                vad_parameters={
                    "threshold": self.config.VAD_THRESHOLD,
                    "min_speech_duration_ms": self.config.MIN_SPEECH_DURATION_MS,
                    "min_silence_duration_ms": self.config.MIN_SILENCE_DURATION_MS,
                    "speech_pad_ms": self.config.SPEECH_PAD_MS,
                },
                condition_on_previous_text=self.config.CONDITION_ON_PREV_TEXT,
                compression_ratio_threshold=self.config.COMPRESSION_RATIO_THRESHOLD,
                no_speech_threshold=self.config.NO_SPEECH_THRESHOLD,
            )
            
            # Combine all segments
            text = " ".join([segment.text for segment in segments])
            
            # Normalize
            text = self.normalizer.normalize(text)
            
            return text
            
        except Exception as e:
            print(f"Error transcribing {audio_path}: {e}")
            return ""
    
    def transcribe_batch(self, audio_paths: List[str], show_progress: bool = True) -> List[str]:
        """
        Transcribe multiple audio files.
        """
        results = []
        
        iterator = tqdm(audio_paths, desc="Transcribing") if show_progress else audio_paths
        
        for audio_path in iterator:
            text = self.transcribe_file(audio_path)
            results.append(text)
            
            # Clear GPU cache periodically
            if len(results) % 50 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        return results


# ============================================================================
# CELL 5: Alternative Pipeline with Standard Transformers (Backup)
# ============================================================================

class BanglaASRPipelineTransformers:
    """
    Backup pipeline using standard transformers (if faster-whisper fails).
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self.processor = None
        self.normalizer = BanglaTextNormalizer()
        
    def load_model(self):
        """Load model using transformers."""
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        import torch
        
        print(f"Loading model: {self.config.MODEL_PATH}")
        
        self.processor = WhisperProcessor.from_pretrained(self.config.MODEL_PATH)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.config.MODEL_PATH,
            torch_dtype=torch.float16,
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        
        # Set language
        self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language="bengali",
            task="transcribe"
        )
        
        print("Model loaded successfully!")
    
    def transcribe_file(self, audio_path: str) -> str:
        """Transcribe using transformers pipeline."""
        import librosa
        
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # Process
            input_features = self.processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt"
            ).input_features.to(self.model.device, dtype=torch.float16)
            
            # Generate
            with torch.no_grad():
                predicted_ids = self.model.generate(
                    input_features,
                    max_length=448,
                    num_beams=self.config.BEAM_SIZE,
                )
            
            # Decode
            text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            text = self.normalizer.normalize(text)
            
            return text
            
        except Exception as e:
            print(f"Error transcribing {audio_path}: {e}")
            return ""
    
    def transcribe_batch(self, audio_paths: List[str], show_progress: bool = True) -> List[str]:
        """Transcribe multiple files."""
        results = []
        iterator = tqdm(audio_paths, desc="Transcribing") if show_progress else audio_paths
        
        for audio_path in iterator:
            text = self.transcribe_file(audio_path)
            results.append(text)
            
            if len(results) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
        
        return results


# ============================================================================
# CELL 6: Main Inference Function
# ============================================================================

def run_inference(config: Config, use_faster_whisper: bool = True):
    """
    Run inference on test set and generate submission.
    """
    # Check paths
    if os.path.exists(config.TEST_AUDIO_DIR):
        test_dir = config.TEST_AUDIO_DIR
        submission_path = config.SUBMISSION_PATH
    elif os.path.exists(config.LOCAL_TEST_DIR):
        test_dir = config.LOCAL_TEST_DIR
        submission_path = config.LOCAL_SUBMISSION
    else:
        raise FileNotFoundError(f"Test directory not found. Tried:\n{config.TEST_AUDIO_DIR}\n{config.LOCAL_TEST_DIR}")
    
    print(f"Test directory: {test_dir}")
    print(f"Submission path: {submission_path}")
    
    # Get test files
    test_files = sorted(Path(test_dir).glob("*.wav"))
    print(f"Found {len(test_files)} test files")
    
    if len(test_files) == 0:
        raise ValueError("No test files found!")
    
    # Initialize pipeline
    if use_faster_whisper:
        try:
            pipeline = BanglaASRPipeline(config)
            pipeline.load_model()
        except Exception as e:
            print(f"faster-whisper failed: {e}")
            print("Falling back to transformers...")
            pipeline = BanglaASRPipelineTransformers(config)
            pipeline.load_model()
    else:
        pipeline = BanglaASRPipelineTransformers(config)
        pipeline.load_model()
    
    # Run inference
    print("\n" + "="*60)
    print("Starting inference...")
    print("="*60 + "\n")
    
    audio_paths = [str(f) for f in test_files]
    transcriptions = pipeline.transcribe_batch(audio_paths)
    
    # Create submission
    filenames = [f.name for f in test_files]
    
    submission = pd.DataFrame({
        "filename": filenames,
        "transcription": transcriptions,
    })
    
    # Save submission
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")
    print(f"Total samples: {len(submission)}")
    
    # Show sample predictions
    print("\n" + "="*60)
    print("Sample predictions:")
    print("="*60)
    for i in range(min(5, len(submission))):
        print(f"\n{submission.iloc[i]['filename']}:")
        print(f"  {submission.iloc[i]['transcription'][:100]}...")
    
    return submission


# ============================================================================
# CELL 7: Run Inference
# ============================================================================

if __name__ == "__main__":
    # Initialize config
    config = Config()
    
    # ========================================
    # OPTION 1: Use pre-trained whisper-large-v3 (baseline)
    # ========================================
    config.MODEL_PATH = "openai/whisper-large-v3"
    
    # ========================================
    # OPTION 2: Use BanglaASR (fine-tuned, recommended baseline)
    # ========================================
    # config.MODEL_PATH = "bangla-speech-processing/BanglaASR"
    
    # ========================================
    # OPTION 3: Use your fine-tuned model
    # ========================================
    # config.MODEL_PATH = "/kaggle/input/your-model-dataset/whisper-bangla-finetuned"
    
    # ========================================
    # OPTION 4: Use HuggingFace Hub model
    # ========================================
    # config.MODEL_PATH = "your-username/whisper-bangla-finetuned"
    
    # Run inference
    submission = run_inference(config, use_faster_whisper=True)
    
    print("\n" + "="*60)
    print("INFERENCE COMPLETE!")
    print("="*60)


# ============================================================================
# CELL 8: Post-processing Enhancement (Optional)
# ============================================================================

def apply_language_model_rescoring(submission_df: pd.DataFrame, lm_path: Optional[str] = None) -> pd.DataFrame:
    """
    Optional: Apply KenLM rescoring for improved accuracy.
    Requires a trained Bangla language model.
    """
    if lm_path is None:
        print("No language model provided, skipping rescoring")
        return submission_df
    
    try:
        import kenlm
        model = kenlm.Model(lm_path)
        
        # This is a placeholder - full implementation would require:
        # 1. Generate N-best hypotheses from ASR
        # 2. Score each with LM
        # 3. Combine AM and LM scores
        # 4. Select best hypothesis
        
        print("Language model rescoring not fully implemented")
        return submission_df
        
    except ImportError:
        print("kenlm not installed, skipping rescoring")
        return submission_df


# ============================================================================
# CELL 9: Local Testing Utilities
# ============================================================================

def test_single_file(audio_path: str, config: Optional[Config] = None):
    """
    Test transcription on a single file.
    """
    if config is None:
        config = Config()
    
    pipeline = BanglaASRPipeline(config)
    pipeline.load_model()
    
    text = pipeline.transcribe_file(audio_path)
    print(f"\nFile: {audio_path}")
    print(f"Transcription: {text}")
    
    return text


def calculate_wer(predictions: List[str], references: List[str]) -> float:
    """
    Calculate Word Error Rate.
    """
    try:
        import jiwer
        
        # Normalize both
        normalizer = BanglaTextNormalizer()
        predictions = [normalizer.normalize(p) for p in predictions]
        references = [normalizer.normalize(r) for r in references]
        
        wer = jiwer.wer(references, predictions)
        return wer
        
    except ImportError:
        print("jiwer not installed")
        return -1


# ============================================================================
# KAGGLE NOTEBOOK INSTRUCTIONS
# ============================================================================
"""
KAGGLE NOTEBOOK SETUP:

1. Create new notebook from competition page
2. Enable GPU (Settings > Accelerator > GPU T4 x2 or P100)
3. Enable Internet (Settings > Internet > On)

4. Install dependencies:
   !pip install -q faster-whisper bnunicodenormalizer

5. Import and run:
   - Copy cells 2-7 into notebook
   - Modify Config.MODEL_PATH as needed
   - Run all cells

6. For fine-tuned models:
   - Option A: Upload model to Kaggle Datasets, reference as /kaggle/input/...
   - Option B: Upload to HuggingFace Hub, reference as username/model-name
   - Option C: Use CTranslate2 converted model for faster inference

7. Submit submission.csv from /kaggle/working/

INFERENCE TIME OPTIMIZATION:
- Use COMPUTE_TYPE = "int8_float16" for 2x speedup with minimal accuracy loss
- Use USE_VAD = True to skip silent regions
- Adjust BATCH_SIZE based on available VRAM (16 for T4, 32 for A100)
- Use smaller model (whisper-medium, whisper-small) if time-limited

EXPECTED PERFORMANCE:
- whisper-large-v3 zero-shot: ~40-50% WER
- bangla-speech-processing/BanglaASR: ~10-15% WER
- Fine-tuned whisper-large-v3: ~5-10% WER
"""
