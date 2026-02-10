"""Base classes and configuration for model conversion."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ConversionConfig:
    """Configuration for model conversion to TensorRT.

    Attributes:
        input_path: Path to the source model file.
        output_path: Path to save the converted TensorRT engine.
        precision: Target precision mode (fp32, fp16, or int8).
        max_batch_size: Maximum batch size the engine should support.
        dynamic_shapes: Optional dict mapping input names to dicts with
            'min', 'opt', and 'max' shape tuples for dynamic dimensions.
        calibration_data_path: Path to calibration data directory (required for INT8).
        optimization_level: TensorRT builder optimization level (0-5).
        workspace_size_gb: Maximum GPU workspace memory in gigabytes.
        timing_cache_path: Optional path for the builder timing cache file.
    """

    input_path: str
    output_path: str
    precision: str = "fp16"
    max_batch_size: int = 32
    dynamic_shapes: Optional[dict] = field(default=None)
    calibration_data_path: Optional[str] = None
    optimization_level: int = 3
    workspace_size_gb: int = 4
    timing_cache_path: Optional[str] = None


class ModelConverter(ABC):
    """Abstract base class for model converters."""

    @abstractmethod
    def convert(self, config: ConversionConfig) -> str:
        """Convert a model to TensorRT engine format.

        Args:
            config: Conversion configuration parameters.

        Returns:
            Path to the converted TensorRT engine file.
        """

    @abstractmethod
    def validate(self, model_path: str) -> bool:
        """Validate that a model file is well-formed and loadable.

        Args:
            model_path: Path to the model file to validate.

        Returns:
            True if the model is valid, False otherwise.
        """

    @abstractmethod
    def get_metadata(self, model_path: str) -> dict:
        """Extract metadata from a model file.

        Args:
            model_path: Path to the model file.

        Returns:
            Dictionary containing model metadata such as input/output
            names, shapes, and data types.
        """
