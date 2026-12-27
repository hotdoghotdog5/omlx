# SPDX-License-Identifier: MIT
"""Offline, unit-tested UP-5 Track II training pipelines (UP5-P7 .. UP5-P10).

HARD HOLD: No cloud, Colab, or GPU training may launch until the winning
Sparrow model from Herdr Tab 36 is explicitly confirmed.
"""
from __future__ import annotations

CAMPAIGN_STATUS = "READY_FOR_SPARROW_TAB36_WINNER"
HARD_HOLD_REASON = (
    "HARD_HOLD: READY_FOR_SPARROW_TAB36_WINNER — cloud/Colab/GPU training "
    "launch is locked until explicit confirmation of the winning Sparrow model "
    "from Herdr Tab 36."
)

__all__ = [
    "CAMPAIGN_STATUS",
    "HARD_HOLD_REASON",
]
