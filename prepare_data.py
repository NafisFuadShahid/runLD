#!/usr/bin/env python3
"""
Data Preparation Script for Bangla ASR
Downloads and prepares additional training data from various sources.

Usage:
    python prepare_data.py --output_dir ./data
"""

import os
import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from tqdm import tqdm
import unicodedata
import re


def normalize_text(text: str) -> str:
    """Normalize Bangla text."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove punctuation (competition doesn't require it)
    text = re.sub(r'[।,;:!?\-\"\'\(\)\[\]{}]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def prepare_competition_data(data_dir: str, output_dir: str) -> Dict:
    """
    Prepare competition data into unified format.
    """
    train_dir = Path(data_dir) / "train"
    audio_dir = train_dir / "audio"
    annotation_dir = train_dir / "annotation"
    
    if not audio_dir.exists():
        print(f"Competition data not found at {train_dir}")
        return {}
    
    output_path = Path(output_dir) / "competition"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process files
    audio_files = sorted(audio_dir.glob("*.wav"))
    
    manifest = []
    for audio_path in tqdm(audio_files, desc="Processing competition data"):
        txt_path = annotation_dir / f"{audio_path.stem}.txt"
        
        if txt_path.exists():
            with open(txt_path, 'r', encoding='utf-8') as f:
                transcription = f.read().strip()
            
            # Copy audio file
            dest_audio = output_path / "audio" / audio_path.name
            dest_audio.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(audio_path, dest_audio)
            
            manifest.append({
                "audio_path": str(dest_audio),
                "transcription": normalize_text(transcription),
                "source": "competition",
            })
    
    # Save manifest
    manifest_path = output_path / "manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Processed {len(manifest)} competition samples")
    return {"competition": manifest}


def prepare_commonvoice_data(cv_dir: str, output_dir: str, max_samples: int = None) -> Dict:
    """
    Prepare Mozilla Common Voice Bengali data.
    
    Download from: https://commonvoice.mozilla.org/en/datasets
    Extract to cv_dir with structure: cv_dir/validated.tsv, cv_dir/clips/
    """
    cv_path = Path(cv_dir)
    
    if not cv_path.exists():
        print(f"Common Voice data not found at {cv_dir}")
        print("Download from: https://commonvoice.mozilla.org/en/datasets")
        return {}
    
    tsv_file = cv_path / "validated.tsv"
    clips_dir = cv_path / "clips"
    
    if not tsv_file.exists() or not clips_dir.exists():
        print(f"Expected validated.tsv and clips/ in {cv_dir}")
        return {}
    
    output_path = Path(output_dir) / "commonvoice"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Read TSV
    df = pd.read_csv(tsv_file, sep='\t')
    
    if max_samples:
        df = df.head(max_samples)
    
    manifest = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Common Voice"):
        audio_file = clips_dir / row['path']
        
        if audio_file.exists():
            # Copy audio
            dest_audio = output_path / "audio" / audio_file.name
            dest_audio.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(audio_file, dest_audio)
            
            manifest.append({
                "audio_path": str(dest_audio),
                "transcription": normalize_text(row['sentence']),
                "source": "commonvoice",
            })
    
    # Save manifest
    manifest_path = output_path / "manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Processed {len(manifest)} Common Voice samples")
    return {"commonvoice": manifest}


def prepare_openslr_data(slr_dir: str, output_dir: str) -> Dict:
    """
    Prepare OpenSLR Bengali data.
    
    Download from: https://www.openslr.org/53/
    """
    slr_path = Path(slr_dir)
    
    if not slr_path.exists():
        print(f"OpenSLR data not found at {slr_dir}")
        print("Download from: https://www.openslr.org/53/")
        return {}
    
    output_path = Path(output_dir) / "openslr"
    output_path.mkdir(parents=True, exist_ok=True)
    
    manifest = []
    
    # Process each subset
    for subset_dir in slr_path.iterdir():
        if not subset_dir.is_dir():
            continue
        
        # OpenSLR structure: subset/asr_bengali/data/
        data_dir = subset_dir / "asr_bengali" / "data"
        if not data_dir.exists():
            data_dir = subset_dir  # Try direct structure
        
        # Find transcription files
        for txt_file in data_dir.glob("**/*.txt"):
            if "transcription" not in txt_file.name.lower():
                continue
            
            with open(txt_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        audio_id, transcription = parts[0], parts[1]
                        
                        # Find corresponding audio
                        audio_file = None
                        for ext in ['.wav', '.flac', '.mp3']:
                            potential = txt_file.parent / f"{audio_id}{ext}"
                            if potential.exists():
                                audio_file = potential
                                break
                        
                        if audio_file:
                            dest_audio = output_path / "audio" / audio_file.name
                            dest_audio.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(audio_file, dest_audio)
                            
                            manifest.append({
                                "audio_path": str(dest_audio),
                                "transcription": normalize_text(transcription),
                                "source": "openslr",
                            })
    
    # Save manifest
    manifest_path = output_path / "manifest.json"
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Processed {len(manifest)} OpenSLR samples")
    return {"openslr": manifest}


def merge_manifests(output_dir: str) -> List[Dict]:
    """
    Merge all manifests into a single training file.
    """
    output_path = Path(output_dir)
    
    all_samples = []
    
    for manifest_file in output_path.glob("*/manifest.json"):
        with open(manifest_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)
            all_samples.extend(samples)
            print(f"  Added {len(samples)} samples from {manifest_file.parent.name}")
    
    # Save merged manifest
    merged_path = output_path / "merged_manifest.json"
    with open(merged_path, 'w', encoding='utf-8') as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Total samples: {len(all_samples)}")
    print(f"✓ Merged manifest saved to: {merged_path}")
    
    # Print statistics
    sources = {}
    for sample in all_samples:
        src = sample.get('source', 'unknown')
        sources[src] = sources.get(src, 0) + 1
    
    print("\nDataset breakdown:")
    for src, count in sorted(sources.items()):
        print(f"  {src}: {count:,} samples")
    
    return all_samples


def create_hf_dataset(manifest_path: str, output_dir: str):
    """
    Convert manifest to HuggingFace Dataset format.
    """
    from datasets import Dataset, Audio
    
    with open(manifest_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    # Create DataFrame
    df = pd.DataFrame(samples)
    df = df.rename(columns={"audio_path": "audio"})
    
    # Create Dataset
    dataset = Dataset.from_pandas(df)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    
    # Save
    save_path = Path(output_dir) / "hf_dataset"
    dataset.save_to_disk(str(save_path))
    
    print(f"✓ HuggingFace dataset saved to: {save_path}")
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Prepare Bangla ASR training data")
    parser.add_argument("--output_dir", type=str, default="./data/prepared",
                        help="Output directory for prepared data")
    parser.add_argument("--competition_dir", type=str, default="./data",
                        help="Competition data directory")
    parser.add_argument("--commonvoice_dir", type=str, default=None,
                        help="Common Voice data directory")
    parser.add_argument("--openslr_dir", type=str, default=None,
                        help="OpenSLR data directory")
    parser.add_argument("--cv_max_samples", type=int, default=None,
                        help="Maximum Common Voice samples to use")
    parser.add_argument("--create_hf", action="store_true",
                        help="Create HuggingFace dataset")
    args = parser.parse_args()
    
    output_dir = args.output_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("Preparing Bangla ASR Training Data")
    print("="*60)
    
    # Prepare each data source
    all_data = {}
    
    # Competition data (always include)
    if args.competition_dir:
        data = prepare_competition_data(args.competition_dir, output_dir)
        all_data.update(data)
    
    # Common Voice (optional)
    if args.commonvoice_dir:
        data = prepare_commonvoice_data(
            args.commonvoice_dir, output_dir, args.cv_max_samples
        )
        all_data.update(data)
    
    # OpenSLR (optional)
    if args.openslr_dir:
        data = prepare_openslr_data(args.openslr_dir, output_dir)
        all_data.update(data)
    
    # Merge all
    print("\n" + "="*60)
    print("Merging datasets...")
    print("="*60)
    merge_manifests(output_dir)
    
    # Create HF dataset if requested
    if args.create_hf:
        print("\n" + "="*60)
        print("Creating HuggingFace dataset...")
        print("="*60)
        create_hf_dataset(
            f"{output_dir}/merged_manifest.json",
            output_dir
        )
    
    print("\n" + "="*60)
    print("Data preparation complete!")
    print("="*60)
    print(f"\nOutput directory: {output_dir}")
    print("\nNext steps:")
    print("  1. Run training: python train.py --data_dir <output_dir>")
    print("  2. Or use the merged_manifest.json directly")


if __name__ == "__main__":
    main()
