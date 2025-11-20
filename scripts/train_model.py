#!/usr/bin/env python3
# The MIT License (MIT)
# Copyright © 2025 Ørpheus A.I.

"""
Training script for weather forecasting models.

This script trains neural network models on ERA5 historical data
to improve performance over the OpenMeteo baseline.

Usage:
    python scripts/train_model.py --variable 2m_temperature --epochs 50
    python scripts/train_model.py --variable all --model_type fast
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

from zeus.models import create_weather_model
from zeus.validator.constants import ERA5_DATA_VARS
from zeus.data.converter import get_converter


class ERA5Dataset(Dataset):
    """
    Dataset for training weather prediction models.

    In production, this should load real ERA5 data from Copernicus CDS.
    This is a synthetic example showing the structure.
    """

    def __init__(self, variable: str, num_samples: int = 10000, grid_size: tuple = (8, 8)):
        """
        Initialize dataset.

        Args:
            variable: ERA5 variable to train on
            num_samples: Number of training samples to generate
            grid_size: Spatial grid size (lat, lon)
        """
        self.variable = variable
        self.num_samples = num_samples
        self.grid_size = grid_size

        # In production, load real ERA5 data here
        # For now, generate synthetic data for demonstration
        bt.logging.info(f"Generating {num_samples} synthetic samples for {variable}")
        self.samples = self._generate_synthetic_data()

    def _generate_synthetic_data(self):
        """
        Generate synthetic weather data for training.

        In production, replace this with real ERA5 data loading:
        1. Use zeus.data.loaders.era5_cds to download historical data
        2. Extract variable-specific patterns
        3. Create input-output pairs for supervised learning
        """
        samples = []

        for _ in range(self.num_samples):
            # Generate random spatial features
            lat_center = np.random.uniform(-60, 60)
            lon_center = np.random.uniform(-150, 150)

            # Create coordinate grid
            lat_grid = np.linspace(lat_center - 2, lat_center + 2, self.grid_size[0])
            lon_grid = np.linspace(lon_center - 2, lon_center + 2, self.grid_size[1])

            # Generate synthetic weather patterns based on location
            # In reality, use actual ERA5 measurements
            if "temperature" in self.variable:
                # Temperature: higher near equator, lower near poles
                base_value = 273.15 + 15 - 0.5 * abs(lat_center)
                pattern = base_value + np.random.randn(*self.grid_size) * 5
            elif "precipitation" in self.variable:
                # Precipitation: more variable, patchy
                pattern = np.abs(np.random.randn(*self.grid_size) * 0.005)
            elif "wind" in self.variable:
                # Wind: stronger at high latitudes
                base_value = 5 + 0.3 * abs(lat_center)
                pattern = base_value + np.random.randn(*self.grid_size) * 3
            elif "pressure" in self.variable:
                # Pressure: relatively stable around 101325 Pa
                pattern = 101325 + np.random.randn(*self.grid_size) * 1000
            else:
                pattern = np.random.randn(*self.grid_size)

            # Create input (current conditions) and target (future predictions)
            # Input: normalized coordinates
            input_lats = (lat_grid[:, None] / 90.0).repeat(self.grid_size[1], axis=1)
            input_lons = (lon_grid[None, :] / 180.0).repeat(self.grid_size[0], axis=0)
            input_features = np.stack([input_lats, input_lons], axis=0)

            # Target: future weather for multiple hours
            # Simulate temporal evolution with small random walk
            targets = []
            current_pattern = pattern
            for hour in range(25):  # Predict up to 25 hours
                # Add temporal drift
                drift = np.random.randn(*self.grid_size) * 0.5
                current_pattern = current_pattern + drift
                targets.append(current_pattern.copy())

            targets = np.stack(targets, axis=0)

            samples.append({
                'input': torch.FloatTensor(input_features),
                'target': torch.FloatTensor(targets)
            })

        return samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.samples[idx]


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    save_path: Path = None
):
    """
    Train weather forecasting model.

    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to train on
        epochs: Number of training epochs
        lr: Learning rate
        save_path: Path to save best model
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')

    bt.logging.info(f"Training on {device} for {epochs} epochs")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0

        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]") as pbar:
            for batch in pbar:
                inputs = batch['input'].to(device)
                targets = batch['target'].to(device)

                # Forward pass
                optimizer.zero_grad()
                outputs = model(inputs)

                # Compute loss
                loss = criterion(outputs, targets)

                # Backward pass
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
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        # Learning rate scheduling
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
                bt.logging.success(f"Saved best model to {save_path} (val_loss: {val_loss:.6f})")

    bt.logging.info(f"Training completed! Best validation loss: {best_val_loss:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Train weather forecasting models")
    parser.add_argument(
        '--variable',
        type=str,
        default='2m_temperature',
        choices=list(ERA5_DATA_VARS.keys()) + ['all'],
        help='ERA5 variable to train on (or "all" for all variables)'
    )
    parser.add_argument(
        '--model_type',
        type=str,
        default='fast',
        choices=['standard', 'fast', 'ensemble'],
        help='Type of model architecture'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-3,
        help='Learning rate'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=10000,
        help='Number of training samples (synthetic)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cuda', 'cpu'],
        help='Device to train on'
    )

    args = parser.parse_args()

    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    bt.logging.info(f"Using device: {device}")

    # Setup model directory
    model_dir = Path.home() / ".cache" / "zeus" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Determine which variables to train
    if args.variable == 'all':
        variables = list(ERA5_DATA_VARS.keys())
    else:
        variables = [args.variable]

    # Train models for each variable
    for variable in variables:
        bt.logging.info(f"\n{'='*60}")
        bt.logging.info(f"Training model for: {variable}")
        bt.logging.info(f"{'='*60}\n")

        # Create datasets
        train_dataset = ERA5Dataset(
            variable=variable,
            num_samples=args.num_samples,
            grid_size=(8, 8)
        )
        val_dataset = ERA5Dataset(
            variable=variable,
            num_samples=args.num_samples // 5,
            grid_size=(8, 8)
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0
        )

        # Create model
        model = create_weather_model(
            model_type=args.model_type,
            output_hours=25,
            input_channels=2  # lat, lon coordinates
        )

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

    bt.logging.success("\n🎉 All training complete!")
    bt.logging.info(f"Models saved to: {model_dir}")
    bt.logging.info("\nTo use trained models, restart your miner.")


if __name__ == "__main__":
    main()
