"""Predictive maintenance: healthy-behaviour model, anomaly detection, diagnosis, prognosis.

Everything in this package works from *observable* data only (telemetry frames and timing),
never from the hidden fault ground truth - except the offline training script, which uses
the truth of its own synthetic training runs, exactly like a team learning from past failures.
"""
