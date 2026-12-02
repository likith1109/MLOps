"""Person 2 Milestone 1: backend-callable metadata logging and lexical features.

Importing this package opens no DB, reads no dataset and imports no API/model,
Streamlit, ML, monitoring-vendor or transcription dependency.
"""

from src.monitoring.config import MonitoringSettings, load_settings
from src.monitoring.features import FixedVocabulary, build_vocabulary, extract_monitoring_features
from src.monitoring.schemas import MonitoringFeatures, PredictionEvent
from src.monitoring.service import MonitoringService

__all__ = [
    "FixedVocabulary",
    "MonitoringFeatures",
    "MonitoringService",
    "MonitoringSettings",
    "PredictionEvent",
    "build_vocabulary",
    "extract_monitoring_features",
    "load_settings",
]
