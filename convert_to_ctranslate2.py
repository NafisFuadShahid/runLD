#!/usr/bin/env python3
"""
Convert fine-tuned Whisper model to CTranslate2 format for faster inference.
This provides 4x speedup with INT8 quantization.

Usage:
    python convert_to_ctranslate2.py --model_path ./whisper-bangla-finetuned --output_dir ./whisper-bangla-ct2
"""

import argparse
import subprocess
import os
from pathlib import Path


def convert_model(model_path: str, output_dir: str, quantization: str = "int8_float16"):
    """
    Convert HuggingFace Whisper model to CTranslate2 format.
    
    Args:
        model_path: Path to fine-tuned model or HuggingFace model ID
        output_dir: Output directory for converted model
        quantization: Quantization type (float16, int8_float16, int8)
    """
    print(f"Converting model: {model_path}")
    print(f"Output directory: {output_dir}")
    print(f"Quantization: {quantization}")
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Run conversion
    cmd = [
        "ct2-transformers-converter",
        "--model", model_path,
        "--output_dir", output_dir,
        "--quantization", quantization,
        "--copy_files", "tokenizer.json", "preprocessor_config.json",
    ]
    
    print(f"\nRunning: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        raise RuntimeError("Conversion failed")
    
    print(result.stdout)
    print(f"\nModel converted successfully to: {output_dir}")
    
    # Verify output
    expected_files = ["model.bin", "config.json", "vocabulary.json"]
    for f in expected_files:
        if not (Path(output_dir) / f).exists():
            print(f"Warning: Expected file not found: {f}")
    
    return output_dir


def test_converted_model(model_dir: str, test_audio: str = None):
    """
    Test the converted model.
    """
    from faster_whisper import WhisperModel
    
    print(f"\nTesting converted model from: {model_dir}")
    
    model = WhisperModel(model_dir, device="cuda", compute_type="int8_float16")
    
    if test_audio and os.path.exists(test_audio):
        segments, info = model.transcribe(test_audio, language="bn")
        text = " ".join([s.text for s in segments])
        print(f"\nTest transcription: {text}")
    else:
        print("Model loaded successfully! (No test audio provided)")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Convert Whisper model to CTranslate2")
    parser.add_argument("--model_path", type=str, required=True, 
                        help="Path to fine-tuned model or HuggingFace model ID")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for converted model")
    parser.add_argument("--quantization", type=str, default="int8_float16",
                        choices=["float16", "float32", "int8_float16", "int8"],
                        help="Quantization type")
    parser.add_argument("--test_audio", type=str, default=None,
                        help="Optional test audio file")
    args = parser.parse_args()
    
    # Convert
    convert_model(args.model_path, args.output_dir, args.quantization)
    
    # Test
    if args.test_audio:
        test_converted_model(args.output_dir, args.test_audio)


if __name__ == "__main__":
    main()
