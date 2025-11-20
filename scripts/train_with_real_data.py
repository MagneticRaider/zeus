#!/usr/bin/env python3
# The MIT License (MIT)
# Copyright © 2025 Ørpheus A.I.

"""
Train weather forecasting models using real ERA5 data.

This script trains on downloaded ERA5 NetCDF files for maximum accuracy.

Prerequisites:
1. Download ERA5 data using: python scripts/download_era5_data.py
2. Ensure data is in ~/.cache/zeus/training_data/

Usage:
    python scripts/train_with_real_data.py --variable all --epochs 100
    python scripts/train_with_real_data.py --variable 2m_temperature --epochs 50
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import bittensor as bt
import xarray as xr

from zeus.models import create_weather_model
from zeus.validator.constants import ERA5_DATA_VARS


class RealERA5Dataset(Dataset):
    """
    Dataset loader for real ERA5 NetCDF files.
    """

    def __init__(
        self,
        variable: str,
        data_dir: Path,
        num_samples: int = 10000,
        grid_size: tuple = (8, 8),
        predict_hours: int = 12,
    ):
        """
        Initialize real ERA5 dataset.

        Args:
            variable: ERA5 variable name
            data_dir: Directory containing ERA5 .nc files
            num_samples: Number of samples to generate
            grid_size: Spatial grid size for training
            predict_hours: Number of hours to predict ahead
        """
        self.variable = variable
        self.data_dir = data_dir
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.predict_hours = predict_hours

        # Load ERA5 data files
        self.data_files = list(data_dir.glob(f"era5_{variable}_*.nc"))

        if not self.data_files:
            raise FileNotFoundError(
                f"No ERA5 data files found for {variable} in {data_dir}\n"
                f"Please download data first using: python scripts/download_era5_data.py"
            )

        bt.logging.info(f"Found {len(self.data_files)} data files for {variable}")

        # Load datasets
        bt.logging.info("Loading ERA5 datasets (this may take a few minutes)...")
        self.datasets = []
        for file in self.data_files:
            try:
                ds = xr.open_dataset(file)
                self.datasets.append(ds)
                bt.logging.info(f"Loaded: {file.name}")
            except Exception as e:
                bt.logging.warning(f"Failed to load {file.name}: {e}")

        if not self.datasets:
            raise ValueError("No valid ERA5 datasets loaded!")

        bt.logging.success(f"Successfully loaded {len(self.datasets)} datasets")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        Generate a training sample from real ERA5 data.

        Returns:
            dict with 'input' and 'target' tensors
        """
        # Randomly select a dataset
        ds = np.random.choice(self.datasets)

        # Get variable data
        # ERA5 variables are named differently in NetCDF
        var_mapping = {
            "2m_temperature": "t2m",
            "total_precipitation": "tp",
            "100m_u_component_of_wind": "u100",
            "100m_v_component_of_wind": "v100",
            "2m_dewpoint_temperature": "d2m",
            "surface_pressure": "sp",
        }

        era5_var_name = var_mapping.get(self.variable, self.variable)

        if era5_var_name not in ds.data_vars:
            bt.logging.warning(f"Variable {era5_var_name} not found in dataset, trying alternatives...")
            # Try to find the variable with different naming conventions
            possible_names = [self.variable, era5_var_name, self.variable.upper(), era5_var_name.upper()]
            for name in possible_names:
                if name in ds.data_vars:
                    era5_var_name = name
                    break
            else:
                bt.logging.error(f"Could not find variable. Available: {list(ds.data_vars)}")
                raise KeyError(f"Variable {self.variable} not found in dataset")

        data = ds[era5_var_name]

        # Get spatial and temporal dimensions
        lat_dim = "latitude" if "latitude" in ds.dims else "lat"
        lon_dim = "longitude" if "longitude" in ds.dims else "lon"
        time_dim = "time" if "time" in ds.dims else "valid_time"

        n_times = len(ds[time_dim])
        n_lats = len(ds[lat_dim])
        n_lons = len(ds[lon_dim])

        # Randomly sample a spatiotemporal window
        # Ensure we have enough time steps for prediction
        if n_times < self.predict_hours + 5:
            bt.logging.warning(f"Not enough time steps in dataset: {n_times}")
            # Return synthetic sample as fallback
            return self._generate_fallback_sample()

        # Random time start (leave room for prediction horizon)
        t_start = np.random.randint(0, n_times - self.predict_hours - 1)

        # Random spatial window
        if n_lats < self.grid_size[0] or n_lons < self.grid_size[1]:
            lat_start = 0
            lon_start = 0
            lat_end = min(n_lats, self.grid_size[0])
            lon_end = min(n_lons, self.grid_size[1])
        else:
            lat_start = np.random.randint(0, n_lats - self.grid_size[0])
            lon_start = np.random.randint(0, n_lons - self.grid_size[1])
            lat_end = lat_start + self.grid_size[0]
            lon_end = lon_start + self.grid_size[1]

        # Extract data window
        try:
            # Current conditions (input)
            current_data = data.isel({
                time_dim: t_start,
                lat_dim: slice(lat_start, lat_end),
                lon_dim: slice(lon_start, lon_end),
            }).values

            # Future conditions (target)
            future_data = []
            for h in range(1, self.predict_hours + 1):
                future = data.isel({
                    time_dim: t_start + h,
                    lat_dim: slice(lat_start, lat_end),
                    lon_dim: slice(lon_start, lon_end),
                }).values
                future_data.append(future)

            future_data = np.stack(future_data, axis=0)

        except Exception as e:
            bt.logging.warning(f"Failed to extract data window: {e}")
            return self._generate_fallback_sample()

        # Normalize input: create coordinate features
        lats = ds[lat_dim].isel({lat_dim: slice(lat_start, lat_end)}).values
        lons = ds[lon_dim].isel({lon_dim: slice(lon_start, lon_end)}).values

        # Create meshgrid
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing='ij')

        # Normalize coordinates
        lat_norm = lat_grid / 90.0
        lon_norm = lon_grid / 180.0

        # Stack as input features (2 channels: lat, lon)
        input_features = np.stack([lat_norm, lon_norm], axis=0)

        # Convert to tensors
        input_tensor = torch.FloatTensor(input_features)
        target_tensor = torch.FloatTensor(future_data)

        # Ensure correct shapes
        if target_tensor.shape[-2:] != self.grid_size:
            # Resize if needed
            target_tensor = torch.nn.functional.interpolate(
                target_tensor.unsqueeze(0),
                size=self.grid_size,
                mode='bilinear',
                align_corners=True
            ).squeeze(0)

        return {
            'input': input_tensor,
            'target': target_tensor
        }

    def _generate_fallback_sample(self):
        """Generate synthetic sample if real data extraction fails."""
        # Simple synthetic data as fallback
        lat_norm = torch.randn(1, *self.grid_size) * 0.5
        lon_norm = torch.randn(1, *self.grid_size) * 0.5
        input_features = torch.cat([lat_norm, lon_norm], dim=0)

        targets = torch.randn(self.predict_hours, *self.grid_size)

        return {'input': input_features, 'target': targets}


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    save_path: Path = None
):
    """Train model on real ERA5 data."""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')

    bt.logging.info(f"Training on {device} for {epochs} epochs with REAL ERA5 data")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0

        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]") as pbar:
            for batch in pbar:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)

                optimizer.zero_grad()
                outputs = model(inputs)

                # Match output hours to target
                if outputs.shape[1] > targets.shape[1]:
                    outputs = outputs[:, :targets.shape[1], :, :]

                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

        train_loss /= len(train_loader)

        # Validation phase
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)

                outputs = model(inputs)

                if outputs.shape[1] > targets.shape[1]:
                    outputs = outputs[:, :targets.shape[1], :, :]

                loss = criterion(outputs, targets)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        bt.logging.info(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_path:
                torch.save(model.state_dict(), save_path)
                bt.logging.success(f"✅ Saved best model (val_loss: {val_loss:.6f})")

    bt.logging.success(f"🎉 Training completed! Best validation loss: {best_val_loss:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Train with real ERA5 data")
    parser.add_argument('--variable', type=str, default='all', help='Variable to train')
    parser.add_argument('--model_type', type=str, default='fast', choices=['standard', 'fast', 'ensemble'])
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_samples', type=int, default=20000, help='Training samples')
    parser.add_argument('--data_dir', type=str, default=None, help='ERA5 data directory')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])

    args = parser.parse_args()

    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    bt.logging.info(f"Using device: {device}")

    # Data directory
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = Path.home() / ".cache" / "zeus" / "training_data"

    if not data_dir.exists():
        bt.logging.error(f"Data directory not found: {data_dir}")
        bt.logging.error("Please download ERA5 data first using: python scripts/download_era5_data.py")
        return

    # Model directory
    model_dir = Path.home() / ".cache" / "zeus" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Determine variables
    if args.variable == 'all':
        variables = list(ERA5_DATA_VARS.keys())
    else:
        variables = [args.variable]

    # Train each variable
    for variable in variables:
        bt.logging.info(f"\n{'='*60}")
        bt.logging.info(f"Training model for: {variable}")
        bt.logging.info(f"{'='*60}\n")

        try:
            # Create datasets
            train_dataset = RealERA5Dataset(
                variable=variable,
                data_dir=data_dir,
                num_samples=args.num_samples,
                grid_size=(8, 8),
                predict_hours=12,
            )

            val_dataset = RealERA5Dataset(
                variable=variable,
                data_dir=data_dir,
                num_samples=args.num_samples // 5,
                grid_size=(8, 8),
                predict_hours=12,
            )

            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

            # Create model
            model = create_weather_model(model_type=args.model_type, output_hours=25, input_channels=2)

            # Train
            save_path = model_dir / f"{variable}_model.pt"
            train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                epochs=args.epochs,
                lr=args.lr,
                save_path=save_path
            )

        except Exception as e:
            bt.logging.error(f"Failed to train {variable}: {e}")
            import traceback
            traceback.print_exc()
            continue

    bt.logging.success("\n🎉 All training complete!")
    bt.logging.info(f"Models saved to: {model_dir}")


if __name__ == "__main__":
    main()
