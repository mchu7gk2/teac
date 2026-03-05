"""
Perceptually-Driven Speaker Tuning Pipeline

A staged approach to closed-loop DSP correction using perceptual metrics
as optimisation targets. See perceptual_speaker_tuning_pipeline.docx for
the full architecture document.

Stages:
    1. Low-Frequency / Bass Management
    2. Tonal Correction (Frequency Response Equalisation)
    3. Temporal and Phase Correction
    4. Room Interaction and Early Reflections
    5. Dynamic Range and Loudness Management
"""

__version__ = "0.1.0"
