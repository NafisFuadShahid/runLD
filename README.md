# 🎯 Bangla Long-Form ASR - DL Sprint 4.0

Complete solution for BUET CSE Fest 2026 Bangla ASR Competition.

## 📊 Expected Results

| Approach | Expected WER | Leaderboard Score |
|----------|--------------|-------------------|
| whisper-large-v3 zero-shot | 40-50% | 0.50-0.60 |
| bangla-speech-processing/BanglaASR | 10-15% | 0.85-0.90 |
| Fine-tuned whisper-large-v3 | 5-10% | 0.90-0.95 |
| Fine-tuned + LM rescoring | 3-7% | 0.93-0.97 |

**Current leaderboard leader: 0.38 WER (62% accuracy)**

---

## 🚀 Quick Start (Get a Baseline in 30 Minutes)

### Step 1: Set Up Kaggle Notebook

1. Go to competition page → **Code** → **New Notebook**
2. Settings:
   - **Accelerator**: GPU T4 x2
   - **Internet**: On
   - **Persistence**: Files only

### Step 2: Install Dependencies

```python
!pip install -q faster-whisper bnunicodenormalizer
```

### Step 3: Copy Inference Code

Copy the contents of `inference_kaggle.py` into your notebook.

### Step 4: Run with Pre-trained Model

```python
# Use the best available pre-trained Bangla model
config = Config()
config.MODEL_PATH = "bangla-speech-processing/BanglaASR"

submission = run_inference(config, use_faster_whisper=True)
```

This should give you a WER around **10-15%** (leaderboard score ~0.85-0.90).

---

## 🔧 Full Training Pipeline (Win the Competition)

### Prerequisites

- **GPU**: 24GB VRAM (RTX 4090, A5000, etc.) for training
- **RAM**: 32GB recommended
- **Storage**: ~50GB for datasets and models
- **OS**: Linux (Ubuntu 22.04+) recommended

### Step 1: Environment Setup

```bash
# Create conda environment
conda create -n bangla-asr python=3.10 -y
conda activate bangla-asr

# Install PyTorch with CUDA
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download Competition Data

```bash
# Install Kaggle CLI
pip install kaggle

# Configure API (put kaggle.json in ~/.kaggle/)
chmod 600 ~/.kaggle/kaggle.json

# Download competition data
kaggle competitions download -c dl-sprint-4-0-bengali-long-form-speech-recognition
unzip dl-sprint-4-0-bengali-long-form-speech-recognition.zip -d ./data/
```

### Step 3: Download Additional Training Data (Optional but Recommended)

```bash
# Mozilla Common Voice Bengali (399 hours)
# Download from: https://commonvoice.mozilla.org/en/datasets

# OpenSLR Bengali (200+ hours)
wget https://www.openslr.org/resources/53/bn_bd_female.zip
wget https://www.openslr.org/resources/53/bn_bd_male.zip
wget https://www.openslr.org/resources/53/bn_in_female.zip
wget https://www.openslr.org/resources/53/bn_in_male.zip

# Bengali.AI Speech Dataset
# Download from: https://bengaliai.github.io/asr
```

### Step 4: Fine-tune the Model

```bash
# Option 1: Fine-tune whisper-large-v3 with LoRA (recommended for 24GB GPU)
python train.py \
    --data_dir ./data/train \
    --output_dir ./models/whisper-large-v3-bangla \
    --model_name whisper-large-v3 \
    --epochs 10 \
    --learning_rate 1e-4 \
    --warmup_steps 500

# Option 2: Full fine-tune whisper-medium (faster, slightly lower accuracy)
python train.py \
    --data_dir ./data/train \
    --output_dir ./models/whisper-medium-bangla \
    --model_name whisper-medium \
    --epochs 15 \
    --learning_rate 1e-5

# Option 3: Fine-tune from BanglaASR (already adapted to Bangla)
python train.py \
    --data_dir ./data/train \
    --output_dir ./models/bangla-asr-finetuned \
    --model_name bangla-asr \
    --epochs 5 \
    --learning_rate 5e-5
```

### Step 5: Convert to CTranslate2 (4x Faster Inference)

```bash
python convert_to_ctranslate2.py \
    --model_path ./models/whisper-large-v3-bangla-merged \
    --output_dir ./models/whisper-large-v3-bangla-ct2 \
    --quantization int8_float16
```

### Step 6: Upload Model to Kaggle

**Option A: Upload to Kaggle Datasets**
```bash
# Create dataset metadata
mkdir -p kaggle-model
cp -r ./models/whisper-large-v3-bangla-ct2/* kaggle-model/

# Create dataset-metadata.json
cat > kaggle-model/dataset-metadata.json << EOF
{
  "title": "Whisper Bangla ASR Fine-tuned",
  "id": "YOUR_USERNAME/whisper-bangla-asr",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

# Upload
kaggle datasets create -p kaggle-model
```

**Option B: Upload to HuggingFace Hub**
```bash
huggingface-cli login
huggingface-cli upload YOUR_USERNAME/whisper-bangla-asr ./models/whisper-large-v3-bangla-merged
```

### Step 7: Create Kaggle Submission Notebook

```python
# In Kaggle notebook
!pip install -q faster-whisper bnunicodenormalizer

from inference_kaggle import Config, run_inference

config = Config()
config.MODEL_PATH = "/kaggle/input/whisper-bangla-asr"  # Your uploaded model
# OR
config.MODEL_PATH = "YOUR_USERNAME/whisper-bangla-asr"  # HuggingFace

submission = run_inference(config)
```

---

## 📈 Advanced Techniques (For Top 5 Finish)

### 1. Data Augmentation

Add to training for robustness:

```python
import torchaudio.transforms as T

# Speed perturbation (0.9x, 1.0x, 1.1x)
speed_perturb = T.SpeedPerturbation(16000, [0.9, 1.0, 1.1])

# SpecAugment
spec_augment = torch.nn.Sequential(
    T.FrequencyMasking(freq_mask_param=27),
    T.TimeMasking(time_mask_param=100),
)
```

### 2. Language Model Rescoring

Train a KenLM model on Bangla text:

```bash
# Download Bangla Wikipedia
wget https://dumps.wikimedia.org/bnwiki/latest/bnwiki-latest-pages-articles.xml.bz2

# Extract text (use WikiExtractor)
python -m wikiextractor.WikiExtractor bnwiki-latest-pages-articles.xml.bz2 -o wiki_text

# Train 5-gram LM
cat wiki_text/*/* > bangla_corpus.txt
./kenlm/bin/lmplz -o 5 < bangla_corpus.txt > bangla_5gram.arpa
./kenlm/bin/build_binary trie bangla_5gram.arpa bangla_5gram.bin
```

### 3. Ensemble Multiple Models

```python
# ROVER-style combination
from asr_evaluation import ROVER

models = [
    "openai/whisper-large-v3",
    "bangla-speech-processing/BanglaASR",
    "your-finetuned-model",
]

hypotheses = [transcribe_with_model(m, audio) for m in models]
combined = ROVER(hypotheses)  # Voting at word level
```

### 4. Domain-Specific Fine-tuning

The competition has multiple domains (lectures, interviews, etc.). Consider:

```python
# Add domain tokens to training
def add_domain_token(example):
    domain = example['domain']  # lecture, interview, etc.
    example['transcription'] = f"[{domain}] " + example['transcription']
    return example
```

---

## 🏆 Competition Strategy

### Week 1: Baseline (Target: Top 50%)
- [x] Set up Kaggle notebook
- [x] Run BanglaASR baseline
- [x] Submit and verify pipeline works

### Week 2: Fine-tuning (Target: Top 20%)
- [ ] Download additional training data
- [ ] Fine-tune whisper-large-v3 with LoRA
- [ ] Convert to CTranslate2
- [ ] Submit fine-tuned model

### Week 3: Optimization (Target: Top 10%)
- [ ] Add data augmentation
- [ ] Train language model
- [ ] Implement LM rescoring
- [ ] Optimize inference time (RTF)

### Final Week: Polish (Target: Top 5%)
- [ ] Ensemble multiple models
- [ ] Fine-tune on competition data only (domain adaptation)
- [ ] Write research paper
- [ ] Prepare presentation

---

## 📁 Project Structure

```
bangla-asr/
├── train.py                    # Training script
├── inference_kaggle.py         # Kaggle inference notebook
├── convert_to_ctranslate2.py   # Model conversion for faster inference
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── data/                       # Competition data (download separately)
│   ├── train/
│   │   ├── audio/
│   │   └── annotation/
│   └── test/
│       └── audio/
│
├── models/                     # Trained models
│   ├── whisper-large-v3-bangla/
│   └── whisper-large-v3-bangla-ct2/
│
└── submissions/                # Submission CSVs
    └── submission.csv
```

---

## 🐛 Troubleshooting

### Out of Memory (OOM)

```python
# Reduce batch size
config.BATCH_SIZE = 8  # or 4

# Use smaller model
config.MODEL_PATH = "openai/whisper-medium"

# Enable gradient checkpointing in training
gradient_checkpointing=True
```

### Slow Inference

```python
# Use INT8 quantization
config.COMPUTE_TYPE = "int8"

# Enable VAD to skip silence
config.USE_VAD = True

# Reduce beam size
config.BEAM_SIZE = 3
```

### Hallucinations (Repeated Text)

```python
# Disable conditioning on previous text
config.CONDITION_ON_PREV_TEXT = False

# Lower compression ratio threshold
config.COMPRESSION_RATIO_THRESHOLD = 2.0

# Increase no-speech threshold
config.NO_SPEECH_THRESHOLD = 0.7
```

### Unicode Issues

```python
# Always normalize before comparison
import unicodedata
text = unicodedata.normalize("NFC", text)
```

---

## 📚 Resources

- [Whisper Paper](https://arxiv.org/abs/2212.04356)
- [Faster Whisper](https://github.com/SYSTRAN/faster-whisper)
- [bnUnicodeNormalizer](https://github.com/mnansary/bnUnicodeNormalizer)
- [Bengali.AI ASR Dataset](https://bengaliai.github.io/asr)
- [HuggingFace Whisper Fine-tuning Guide](https://huggingface.co/blog/fine-tune-whisper)

---

## 📧 Contact

For questions about this solution, refer to the competition discussion forums.

Good luck! 🚀
