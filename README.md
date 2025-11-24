# Music Transformer Training Guide

Simple guide to training the Music Transformer model.

## Quick Start

### 1. Test Your Setup (Tiny Model)
```bash
cd training
python train.py --config tiny
```

This will:
- Train a **tiny model** (2 layers, 128d)
- Use only **5 pieces** from 2018
- Train for **5 epochs**

**Perfect for:** Testing your setup, debugging code, making sure everything works.

### 2. Train a Good Model (Medium)
```bash
python train.py --config medium
```

This will:
- Train a **medium model** (4 layers, 256d)
- Use **2017-2018 data** (~200 pieces)
- Train for **50 epochs**

**Perfect for:** Getting good results without using too much compute.

### 3. Reproduce Google's Paper (Full)
```bash
python train.py --config full
```

This will:
- Train the **exact Google model** (6 layers, 512d)
- Use **all MAESTRO data** (~1200 pieces)
- Train for **100 epochs**

**Perfect for:** Replicating the paper's results, getting the best quality.

## Configuration Details

### Tiny Config
```
Model: 2 layers, 128d, 4 heads
Data: 2018 only, 5 pieces max
Sequence: 256 tokens
Batch: 4 (effective: 4)
Epochs: 5
```

### Medium Config
```
Model: 4 layers, 256d, 8 heads
Data: 2017-2018, all pieces
Sequence: 1024 tokens
Batch: 4 (effective: 16)
Epochs: 50
```

### Full Config (Google's Paper)
```
Model: 6 layers, 512d, 8 heads
Data: All years, all pieces
Sequence: 2048 tokens
Batch: 2 (effective: 16)
Epochs: 100
```

## Advanced Usage

### Resume Training
```bash
# Tiny model
python train.py --config tiny --resume checkpoints/tiny_test/latest_checkpoint.pt

# Medium model
python train.py --config medium --resume checkpoints/medium_model/latest_checkpoint.pt

# Full model
python train.py --config full --resume checkpoints/full_music_transformer/latest_checkpoint.pt
```

### Custom Data Directory
```bash
python train.py --config tiny --data_dir /path/to/maestro
```

### Disable TensorBoard
```bash
python train.py --config medium --no_tensorboard
```

### Enable Weights & Biases
```bash
python train.py --config full --use_wandb
```

### Custom Experiment Name
```bash
python train.py --config medium --experiment_name my_cool_experiment
```

## What Gets Created

When you run training, these directories are created (separated by experiment):

```
training/
├── checkpoints/
│   ├── tiny_test/       # Tiny model checkpoints
│   │   ├── checkpoint_step_100.pt
│   │   ├── best_model.pt
│   │   └── latest_checkpoint.pt
│   ├── medium_model/    # Medium model checkpoints
│   │   └── ...
│   └── full_music_transformer/  # Full model checkpoints
│       └── ...
├── outputs/
│   ├── tiny_test/       # Tiny model outputs
│   │   ├── samples/
│   │   └── training_info.json
│   ├── medium_model/    # Medium model outputs
│   └── full_music_transformer/
└── logs/
    ├── tiny_test/       # Tiny model TensorBoard logs
    ├── medium_model/    # Medium model logs
    └── full_music_transformer/
```

**This means you can train multiple configs without overwriting checkpoints!**

## Monitoring Training

### TensorBoard (Recommended)
```bash
# View all experiments at once
tensorboard --logdir training/logs

# OR view specific experiment
tensorboard --logdir training/logs/tiny_test
tensorboard --logdir training/logs/medium_model

# Remove "training/" if you're in the training directory!!
```

Then open http://localhost:6006 in your browser.

### Console Output
Training progress is printed to console:
```
Step 100 [train] loss: 3.2451 | perplexity: 25.67 | accuracy: 0.3421
Step 500 [val] loss: 3.1234 | perplexity: 22.76 | accuracy: 0.3678
```

## Evaluation

After training, evaluate your model:
```bash
# Tiny model
python evaluate.py --checkpoint checkpoints/tiny_test/best_model.pt --split test

# Medium model
python evaluate.py --checkpoint checkpoints/medium_model/best_model.pt --split test

# Full model
python evaluate.py --checkpoint checkpoints/full_music_transformer_paper/best_model.pt --split test
```

Generate samples:
```bash
python evaluate.py \
    --checkpoint checkpoints/medium_model/best_model.pt \
    --generate_samples 10 \
    --temperature 1.0 \
    --top_p 0.9
```

## Troubleshooting

### Out of Memory
- Use smaller config (tiny instead of medium)
- Reduce batch_size in config.py
- Reduce seq_length in config.py
- Disable mixed_precision in config.py

### Training Too Slow
- Make sure you're using GPU (check device: should be "cuda" or "mps")
- Increase batch_size if you have memory
- Use smaller dataset (years=['2018'])
- Reduce seq_length

### MAESTRO Dataset Not Found
Make sure your MAESTRO dataset is at:
```
v5/DataFiles/MAESTRO/
├── maestro-v3.0.0.json
├── 2004/
├── 2006/
├── ...
└── 2018/
```

Download from: https://magenta.tensorflow.org/datasets/maestro

## Model Architecture

This is a faithful recreation of Google's Music Transformer:

- **Relative Position-based Attention** (instead of absolute positional encoding)
- **Transformer Decoder** (causal/autoregressive)
- **Pre-Layer Normalization**
- **Weight Tying** (input embeddings = output projection)
- **Transformer Learning Rate Schedule** with warmup

## Paper Reference

Huang, C. Z. A., Vaswani, A., Uszkoreit, J., Shazeer, N., Simon, I., Hawthorne, C., ... & Eck, D. (2018). 
*Music Transformer: Generating Music with Long-Term Structure*. 
arXiv preprint arXiv:1809.04281.

## Questions?

Check the code comments in:
- `config.py` - Configuration options
- `trainer.py` - Training loop details
- `model/transformer.py` - Model architecture
- `data/maestro.py` - Data loading

