# Training Scripts

This directory contains scripts for training weather forecasting models to improve mining performance.

## Quick Start

### Train All Variables (Recommended)

```bash
# With GPU
python scripts/train_model.py --variable all --epochs 50 --device cuda

# CPU only (slower)
python scripts/train_model.py --variable all --epochs 30 --device cpu
```

### Train Specific Variable

```bash
# Train only temperature model
python scripts/train_model.py --variable 2m_temperature --epochs 100

# Train only precipitation
python scripts/train_model.py --variable total_precipitation --model_type standard --epochs 75
```

## Command Line Options

```bash
python scripts/train_model.py --help
```

**Options:**

- `--variable`: Variable to train on
  - Options: `2m_temperature`, `total_precipitation`, `100m_u_component_of_wind`, `100m_v_component_of_wind`, `2m_dewpoint_temperature`, `surface_pressure`, `all`
  - Default: `2m_temperature`

- `--model_type`: Model architecture
  - Options: `standard`, `fast`, `ensemble`
  - Default: `fast` (recommended for speed)

- `--epochs`: Number of training epochs
  - Default: `50`
  - Recommended: 30-50 for quick results, 100+ for best accuracy

- `--batch_size`: Training batch size
  - Default: `32`
  - Increase if you have more GPU memory

- `--lr`: Learning rate
  - Default: `1e-3`
  - Decrease for more stable training, increase for faster convergence

- `--num_samples`: Number of training samples
  - Default: `10000`
  - More samples = better generalization (but slower training)

- `--device`: Training device
  - Options: `auto`, `cuda`, `cpu`
  - Default: `auto` (uses GPU if available)

## Model Types

### Fast Model (Recommended)
```bash
python scripts/train_model.py --model_type fast
```

**Characteristics:**
- Shallow architecture for speed
- Inference time: <0.3s
- Best for maximizing efficiency score
- Trade-off: ~5-10% lower accuracy than standard

### Standard Model
```bash
python scripts/train_model.py --model_type standard
```

**Characteristics:**
- ConvLSTM + U-Net architecture
- Better accuracy, slower inference
- Inference time: 0.4-0.7s
- Good for quality-focused mining

### Ensemble Model
```bash
python scripts/train_model.py --model_type ensemble
```

**Characteristics:**
- Combines fast and standard models
- Best accuracy, slowest inference
- Inference time: 0.6-1.0s
- Use only if you have powerful GPU

## Training Data

### Current Implementation: Synthetic Data

The default training script generates synthetic weather patterns for demonstration purposes.

**Pros:**
- Quick to get started
- No API keys needed
- Good for testing

**Cons:**
- Limited accuracy improvement
- May not generalize well to real weather

### Recommended: Real ERA5 Data

For competitive mining, train on real ERA5 historical data:

1. **Get CDS API Access:**
   ```bash
   # Register at: https://cds.climate.copernicus.eu/
   # Create ~/.cdsapirc with your API key
   ```

2. **Download Historical Data:**
   ```bash
   # Example download script
   python scripts/download_era5_data.py --years 2023,2024
   ```

3. **Train on Real Data:**
   ```bash
   # Modify train_model.py to load real ERA5 NetCDF files
   # Then train:
   python scripts/train_model.py --variable all --real_data --epochs 100
   ```

## Model Storage

Trained models are saved to:
```
~/.cache/zeus/models/
```

**Files:**
- `2m_temperature_model.pt`
- `total_precipitation_model.pt`
- `100m_u_component_of_wind_model.pt`
- `100m_v_component_of_wind_model.pt`
- `2m_dewpoint_temperature_model.pt`
- `surface_pressure_model.pt`

## Training Examples

### Quick Test (5 minutes)
```bash
python scripts/train_model.py --variable 2m_temperature --epochs 10 --num_samples 1000
```

### Production Training (2-4 hours)
```bash
python scripts/train_model.py --variable all --epochs 50 --num_samples 10000 --device cuda
```

### High-Quality Training (6-12 hours)
```bash
python scripts/train_model.py --variable all --model_type standard --epochs 100 --num_samples 20000 --device cuda
```

## Monitoring Training

Training progress is logged with:
- Loss curves (train and validation)
- Learning rate updates
- Best model checkpoints

Example output:
```
Epoch 1/50 | Train Loss: 0.125643 | Val Loss: 0.098234 | LR: 0.001000
Saved best model to ~/.cache/zeus/models/2m_temperature_model.pt (val_loss: 0.098234)
Epoch 2/50 | Train Loss: 0.087234 | Val Loss: 0.076543 | LR: 0.001000
...
```

## After Training

Once models are trained:

1. **Restart your miner:**
   ```bash
   ./start_miner.sh
   ```

2. **Verify models loaded:**
   ```bash
   # Check miner logs
   tail -f ~/.pm2/logs/miner-out.log

   # Should see:
   # "Loaded model for 2m_temperature"
   # "Loaded model for total_precipitation"
   # ...
   ```

3. **Monitor performance:**
   ```bash
   # Check inference times
   grep "Inference time" ~/.pm2/logs/miner-out.log

   # Target: <0.4s for optimal efficiency score
   ```

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python scripts/train_model.py --batch_size 16

# Or use CPU
python scripts/train_model.py --device cpu
```

### Training is Too Slow
```bash
# Reduce epochs and samples
python scripts/train_model.py --epochs 20 --num_samples 5000

# Use fast model
python scripts/train_model.py --model_type fast
```

### Model Not Loading in Miner

Check:
1. Model file exists: `ls ~/.cache/zeus/models/`
2. File permissions: `chmod 644 ~/.cache/zeus/models/*.pt`
3. PyTorch version matches: `pip list | grep torch`

## Performance Expectations

### Synthetic Data Training

| Model Type | Training Time (GPU) | Inference Time | Improvement over OpenMeteo |
|-----------|---------------------|----------------|---------------------------|
| Fast      | 1-2 hours           | 0.2-0.3s       | +5-15% RMSE              |
| Standard  | 2-4 hours           | 0.4-0.6s       | +10-20% RMSE             |
| Ensemble  | 3-6 hours           | 0.6-0.9s       | +15-25% RMSE             |

### Real ERA5 Data Training

| Model Type | Training Time (GPU) | Inference Time | Improvement over OpenMeteo |
|-----------|---------------------|----------------|---------------------------|
| Fast      | 4-8 hours           | 0.2-0.3s       | +20-30% RMSE              |
| Standard  | 8-16 hours          | 0.4-0.6s       | +30-50% RMSE              |
| Ensemble  | 12-24 hours         | 0.6-0.9s       | +40-60% RMSE              |

*Note: Improvements are estimates and vary by variable and region*

## Next Steps

1. ✅ Train models with synthetic data (quick start)
2. ✅ Deploy and test on testnet (netuid=301)
3. ✅ Monitor performance and rewards
4. ⚙️ Download real ERA5 data
5. ⚙️ Retrain on real data (for competitive edge)
6. ⚙️ Deploy to mainnet (netuid=18)
7. ⚙️ Continuously retrain with latest data

## Additional Resources

- [Competitive Mining Guide](../docs/Competitive_Mining_Guide.md)
- [Mining Documentation](../docs/Mining.md)
- [Model Architecture](../zeus/models/weather_model.py)

---

For questions or issues, please open an issue on GitHub or ask in the Bittensor Discord.
