"""quantlab: pipeline de research cuantitativo que integra arch, tick, PySR y MAPIE."""
from .config import PipelineConfig
from .pipeline import ResearchPipeline, ResearchResults

__all__ = ["PipelineConfig", "ResearchPipeline", "ResearchResults"]
__version__ = "0.1.0"
