"""Unified frozen pathology & vision foundation model patch feature extractors."""

from .extract import SUPPORTED_ENCODERS, extract_slide_embeddings

__all__ = ["SUPPORTED_ENCODERS", "extract_slide_embeddings"]
