# The MIT License (MIT)
# Copyright © 2025 Ørpheus A.I.

"""
Weather Forecasting Neural Network Models

This module contains optimized neural network architectures for weather prediction
that can outperform baseline OpenMeteo predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class ConvLSTMCell(nn.Module):
    """
    Convolutional LSTM cell for spatiotemporal forecasting.
    Processes spatial features while maintaining temporal dependencies.
    """

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3):
        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        # Gates: input, forget, cell, output
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=True
        )

    def forward(self, x: torch.Tensor, hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        """
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            hidden_state: Tuple of (h, c) where both have shape (batch, hidden_dim, height, width)
        """
        batch_size, _, height, width = x.size()

        # Initialize hidden state if not provided
        if hidden_state is None:
            h = torch.zeros(batch_size, self.hidden_dim, height, width, device=x.device)
            c = torch.zeros(batch_size, self.hidden_dim, height, width, device=x.device)
        else:
            h, c = hidden_state

        # Concatenate input and hidden state
        combined = torch.cat([x, h], dim=1)

        # Compute gates
        gates = self.conv(combined)
        i, f, o, g = torch.split(gates, self.hidden_dim, dim=1)

        # Apply activations
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        # Update cell state
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, (h_next, c_next)


class UNetBlock(nn.Module):
    """U-Net style encoder/decoder block for spatial feature extraction."""

    def __init__(self, in_channels: int, out_channels: int, downsample: bool = True):
        super(UNetBlock, self).__init__()

        self.downsample = downsample

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if downsample:
            self.pool = nn.MaxPool2d(2)
        else:
            self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        if self.downsample:
            return self.pool(x)
        else:
            return self.upsample(x)


class WeatherForecastNet(nn.Module):
    """
    Advanced weather forecasting network combining ConvLSTM and U-Net architecture.

    This model:
    - Handles variable-sized spatial grids
    - Processes temporal sequences efficiently
    - Extracts multi-scale spatial features
    - Optimized for fast inference (<0.4s target)
    """

    def __init__(
        self,
        input_channels: int = 1,
        hidden_dims: list = [32, 64, 96],
        output_hours: int = 25,
        use_attention: bool = True
    ):
        super(WeatherForecastNet, self).__init__()

        self.input_channels = input_channels
        self.hidden_dims = hidden_dims
        self.output_hours = output_hours

        # Initial feature extraction
        self.input_conv = nn.Sequential(
            nn.Conv2d(input_channels, hidden_dims[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dims[0]),
            nn.ReLU(inplace=True)
        )

        # ConvLSTM for temporal modeling
        self.convlstm = ConvLSTMCell(hidden_dims[0], hidden_dims[1])

        # Spatial feature extraction with U-Net style
        self.encoder1 = UNetBlock(hidden_dims[1], hidden_dims[1], downsample=True)
        self.encoder2 = UNetBlock(hidden_dims[1], hidden_dims[2], downsample=True)

        # Attention mechanism for important features
        if use_attention:
            self.attention = nn.Sequential(
                nn.Conv2d(hidden_dims[2], hidden_dims[2] // 4, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dims[2] // 4, hidden_dims[2], kernel_size=1),
                nn.Sigmoid()
            )
        else:
            self.attention = None

        # Decoder
        self.decoder1 = UNetBlock(hidden_dims[2], hidden_dims[1], downsample=False)
        self.decoder2 = UNetBlock(hidden_dims[1], hidden_dims[0], downsample=False)

        # Output projection for multiple hours
        self.output_conv = nn.Conv2d(hidden_dims[0], output_hours, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, height, width)
               For single timestep input, channels=1 (the variable being predicted)

        Returns:
            Output tensor of shape (batch, output_hours, height, width)
        """
        # Initial feature extraction
        features = self.input_conv(x)  # (B, H0, H, W)

        # Temporal modeling with ConvLSTM
        h, _ = self.convlstm(features)  # (B, H1, H, W)

        # Store original size for skip connections
        h_orig = h

        # Encode spatial features
        h = self.encoder1(h)  # (B, H1, H/2, W/2)
        h = self.encoder2(h)  # (B, H2, H/4, W/4)

        # Apply attention
        if self.attention is not None:
            attention_weights = self.attention(h)
            h = h * attention_weights

        # Decode back to original size
        h = self.decoder1(h)  # (B, H1, H/2, W/2)
        h = self.decoder2(h)  # (B, H0, H, W)

        # Ensure output matches input spatial dimensions
        if h.shape[-2:] != h_orig.shape[-2:]:
            h = F.interpolate(h, size=h_orig.shape[-2:], mode='bilinear', align_corners=True)

        # Project to output hours
        output = self.output_conv(h)  # (B, output_hours, H, W)

        return output


class FastWeatherPredictor(nn.Module):
    """
    Lightweight weather predictor optimized for ultra-fast inference.
    Sacrifices some accuracy for speed to maximize efficiency score.
    """

    def __init__(self, input_channels: int = 1, output_hours: int = 25):
        super(FastWeatherPredictor, self).__init__()

        # Shallow network for speed
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.temporal_proj = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, output_hours, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fast forward pass optimized for speed."""
        h = self.encoder(x)
        output = self.temporal_proj(h)
        return output


class EnsembleWeatherModel(nn.Module):
    """
    Ensemble model combining multiple predictors with learned weights.
    Provides robust predictions by averaging different model approaches.
    """

    def __init__(self, output_hours: int = 25):
        super(EnsembleWeatherModel, self).__init__()

        self.model1 = WeatherForecastNet(output_hours=output_hours)
        self.model2 = FastWeatherPredictor(output_hours=output_hours)

        # Learnable ensemble weights
        self.ensemble_weights = nn.Parameter(torch.tensor([0.7, 0.3]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ensemble."""
        out1 = self.model1(x)
        out2 = self.model2(x)

        # Normalize weights
        weights = F.softmax(self.ensemble_weights, dim=0)

        # Weighted average
        output = weights[0] * out1 + weights[1] * out2
        return output


def create_weather_model(
    model_type: str = "standard",
    output_hours: int = 25,
    **kwargs
) -> nn.Module:
    """
    Factory function to create weather forecasting models.

    Args:
        model_type: One of ['standard', 'fast', 'ensemble']
        output_hours: Maximum number of hours to predict
        **kwargs: Additional model-specific arguments

    Returns:
        Weather forecasting model
    """
    if model_type == "standard":
        return WeatherForecastNet(output_hours=output_hours, **kwargs)
    elif model_type == "fast":
        return FastWeatherPredictor(output_hours=output_hours, **kwargs)
    elif model_type == "ensemble":
        return EnsembleWeatherModel(output_hours=output_hours, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
