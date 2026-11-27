"""Vector (polyline) map head: MapTR-style decoder over an existing BEV grid."""
from .vector_head import VectorMapHead, points_to_norm, sample_features

__all__ = ["VectorMapHead", "points_to_norm", "sample_features"]
