# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# developer: Eric (Ørpheus A.I.)
# Copyright © 2025 Ørpheus A.I.

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import time
import torch
import typing
import bittensor as bt

import openmeteo_requests

import numpy as np
from pathlib import Path
from zeus.data.converter import get_converter
from zeus.utils.config import get_device_str
from zeus.utils.time import to_timestamp
from zeus.protocol import TimePredictionSynapse
from zeus.base.miner import BaseMinerNeuron
from zeus import __version__ as zeus_version
from zeus.models import create_weather_model


class Miner(BaseMinerNeuron):
    """
    Enhanced miner with ML-based weather forecasting.

    This implementation uses a neural network to predict weather variables,
    falling back to OpenMeteo API when needed. The model is optimized for:
    - High accuracy (80% of reward)
    - Fast inference (20% of reward)
    - Variable-sized inputs
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

        bt.logging.info("Attaching forward functions to miner axon.")
        self.axon.attach(
            forward_fn=self.forward,
            blacklist_fn=self.blacklist,
            priority_fn=self.priority,
        )

        # Setup device (GPU if available)
        self.device: torch.device = torch.device(get_device_str())
        bt.logging.info(f"Using device: {self.device}")

        # OpenMeteo API for baseline/fallback
        self.openmeteo_api = openmeteo_requests.Client()

        # Model configuration
        self.model_dir = Path.home() / ".cache" / "zeus" / "models"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Initialize ML models for each variable
        self.models = {}
        self.use_ml_model = True  # Set to False to use only OpenMeteo

        # Load trained models if available
        if self.use_ml_model:
            self._load_models()

        # Performance tracking
        self.prediction_count = 0
        self.total_inference_time = 0.0

    def _load_models(self):
        """Load trained models from disk."""
        from zeus.validator.constants import ERA5_DATA_VARS

        bt.logging.info("Loading ML models...")
        for variable in ERA5_DATA_VARS.keys():
            model_path = self.model_dir / f"{variable}_model.pt"

            if model_path.exists():
                try:
                    # Load model with fast predictor for speed
                    model = create_weather_model(model_type="fast", output_hours=25)
                    model.load_state_dict(torch.load(model_path, map_location=self.device))
                    model.to(self.device)
                    model.eval()  # Set to evaluation mode
                    self.models[variable] = model
                    bt.logging.success(f"Loaded model for {variable}")
                except Exception as e:
                    bt.logging.warning(f"Failed to load model for {variable}: {e}")
            else:
                bt.logging.info(f"No trained model found for {variable} at {model_path}")

        if not self.models:
            bt.logging.warning("No trained models loaded. Will use OpenMeteo API only.")
            self.use_ml_model = False

    def _predict_with_ml(
        self,
        coordinates: torch.Tensor,
        variable: str,
        requested_hours: int
    ) -> torch.Tensor:
        """
        Make predictions using the ML model.

        Args:
            coordinates: Tensor of shape (lat, lon, 2)
            variable: ERA5 variable name
            requested_hours: Number of hours to predict

        Returns:
            Predictions of shape (requested_hours, lat, lon)
        """
        if variable not in self.models:
            raise ValueError(f"No model available for {variable}")

        model = self.models[variable]
        lat_size, lon_size = coordinates.shape[:2]

        # Prepare input: use current conditions as seed
        # In production, you might use recent ERA5 data or weather API
        # For now, we'll use a simple approach with spatial features
        with torch.no_grad():
            # Create a simple feature map from coordinates
            # This is a placeholder - in production, use recent weather data
            lats = coordinates[:, :, 0]
            lons = coordinates[:, :, 1]

            # Normalize coordinates to [-1, 1] range
            lats_norm = lats / 90.0
            lons_norm = lons / 180.0

            # Create input tensor (batch_size=1, channels=1, height, width)
            input_features = torch.stack([lats_norm, lons_norm], dim=0).mean(dim=0, keepdim=True).unsqueeze(0)
            input_features = input_features.to(self.device)

            # Forward pass
            predictions = model(input_features)  # (1, max_hours, H, W)

            # Slice to requested hours
            predictions = predictions[0, :requested_hours, :, :]  # (requested_hours, H, W)

            # Ensure output matches input spatial dimensions
            if predictions.shape[-2:] != (lat_size, lon_size):
                predictions = torch.nn.functional.interpolate(
                    predictions.unsqueeze(0),
                    size=(lat_size, lon_size),
                    mode='bilinear',
                    align_corners=True
                ).squeeze(0)

        return predictions.cpu()

    def _predict_with_openmeteo(
        self,
        coordinates: torch.Tensor,
        variable: str,
        start_time,
        end_time,
        requested_hours: int
    ) -> torch.Tensor:
        """
        Make predictions using OpenMeteo API.

        Args:
            coordinates: Tensor of shape (lat, lon, 2)
            variable: ERA5 variable name
            start_time: Start timestamp
            end_time: End timestamp
            requested_hours: Number of hours to predict

        Returns:
            Predictions of shape (requested_hours, lat, lon)
        """
        latitudes, longitudes = coordinates.view(-1, 2).T
        converter = get_converter(variable)

        params = {
            "latitude": latitudes.tolist(),
            "longitude": longitudes.tolist(),
            "hourly": converter.om_name,
            "start_hour": start_time.isoformat(timespec="minutes"),
            "end_hour": end_time.isoformat(timespec="minutes"),
        }

        responses = self.openmeteo_api.weather_api(
            "https://api.open-meteo.com/v1/forecast", params=params, method="POST"
        )

        # Get output as grid of [time, lat, lon, variables]
        output = torch.Tensor(np.stack(
            [
                np.stack(
                    [
                        r.Hourly().Variables(i).ValuesAsNumpy()
                        for i in range(r.Hourly().VariablesLength())
                    ],
                    axis=-1
                )
                for r in responses
            ],
            axis=1
        )).reshape(requested_hours, *coordinates.shape[:2], -1)

        # [time, lat, lon] in case of single variable output
        output = output.squeeze(dim=-1)

        # Convert variable(s) to ERA5 units
        output = converter.om_to_era5(output)

        return output

    def _ensemble_predictions(
        self,
        ml_pred: torch.Tensor,
        om_pred: torch.Tensor,
        ml_weight: float = 0.7
    ) -> torch.Tensor:
        """
        Combine ML and OpenMeteo predictions with weighted ensemble.

        Args:
            ml_pred: ML model predictions
            om_pred: OpenMeteo predictions
            ml_weight: Weight for ML predictions (0-1)

        Returns:
            Ensemble predictions
        """
        return ml_weight * ml_pred + (1 - ml_weight) * om_pred

    async def forward(self, synapse: TimePredictionSynapse) -> TimePredictionSynapse:
        """
        Processes the incoming TimePredictionSynapse for a prediction.

        Strategy:
        1. Try ML model first (if available and trained)
        2. Get OpenMeteo prediction as backup/ensemble
        3. Use ensemble if both available, otherwise use best available

        Args:
            synapse (TimePredictionSynapse): The synapse object containing the time range and coordinates

        Returns:
            TimePredictionSynapse: The synapse object with the 'predictions' field set
        """
        start_inference = time.time()

        # Parse input
        coordinates = torch.Tensor(synapse.locations)
        start_time = to_timestamp(synapse.start_time)
        end_time = to_timestamp(synapse.end_time)

        bt.logging.info(
            f"Received request! Predicting {synapse.requested_hours} hours of "
            f"{synapse.variable} for grid of shape {coordinates.shape}."
        )

        try:
            # Strategy: Try ML first, fallback to OpenMeteo, use ensemble if both work
            ml_pred = None
            om_pred = None

            # Try ML model
            if self.use_ml_model and synapse.variable in self.models:
                try:
                    bt.logging.info(f"Using ML model for {synapse.variable}")
                    ml_pred = self._predict_with_ml(
                        coordinates,
                        synapse.variable,
                        synapse.requested_hours
                    )
                except Exception as e:
                    bt.logging.warning(f"ML prediction failed: {e}")

            # Get OpenMeteo prediction (for ensemble or fallback)
            try:
                bt.logging.info(f"Getting OpenMeteo prediction for {synapse.variable}")
                om_pred = self._predict_with_openmeteo(
                    coordinates,
                    synapse.variable,
                    start_time,
                    end_time,
                    synapse.requested_hours
                )
            except Exception as e:
                bt.logging.error(f"OpenMeteo prediction failed: {e}")

            # Decide on final output
            if ml_pred is not None and om_pred is not None:
                # Ensemble both predictions
                bt.logging.info("Using ensemble of ML and OpenMeteo")
                output = self._ensemble_predictions(ml_pred, om_pred, ml_weight=0.75)
            elif ml_pred is not None:
                bt.logging.info("Using ML prediction only")
                output = ml_pred
            elif om_pred is not None:
                bt.logging.info("Using OpenMeteo prediction only")
                output = om_pred
            else:
                bt.logging.error("All prediction methods failed!")
                # Return zeros as last resort (will get penalized but won't crash)
                output = torch.zeros(synapse.requested_hours, *coordinates.shape[:2])

            # Track performance
            inference_time = time.time() - start_inference
            self.prediction_count += 1
            self.total_inference_time += inference_time

            avg_time = self.total_inference_time / self.prediction_count
            bt.logging.info(
                f"Inference time: {inference_time:.3f}s | "
                f"Avg: {avg_time:.3f}s | "
                f"Output shape: {output.shape}"
            )

        except Exception as e:
            bt.logging.error(f"Critical error in forward: {e}")
            # Fallback to zeros
            output = torch.zeros(synapse.requested_hours, *coordinates.shape[:2])

        synapse.predictions = output.tolist()
        synapse.version = zeus_version
        return synapse
    

    async def blacklist(self, synapse: TimePredictionSynapse) -> typing.Tuple[bool, str]:
        return await self._blacklist(synapse)
    
    async def priority(self, synapse: TimePredictionSynapse) -> float:
        return await self._priority(synapse)
    
    

# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"Miner running | uid {miner.uid} | {time.time()}")
            time.sleep(30)
