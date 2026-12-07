import importlib.util
import unittest
from pathlib import Path

import pandas as pd

MODULE_PATH = Path(__file__).with_name("intraday_scanner.py")
spec = importlib.util.spec_from_file_location("intraday_scanner", MODULE_PATH)
scanner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanner)


def sample_frame():
    idx = pd.date_range("2026-12-01 10:00", periods=60, freq="5min", tz="Europe/Istanbul")
    frame = pd.DataFrame({
        "Open": [100.0] * 60,
        "High": [100.5] * 60,
        "Low": [99.8] * 60,
        "Close": [100.2] * 60,
        "Volume": [1000.0] * 60,
    }, index=idx)
    # Three separate, confirmed local lows forming one horizontal support zone.
    for j in (10, 20, 30):
        frame.iloc[j, frame.columns.get_loc("Low")] = 99.5
    return frame


class SupportDetectionTests(unittest.TestCase):
    def test_early_warning_detects_price_approaching_retested_support(self):
        frame = sample_frame()
        frame.iloc[-2, frame.columns.get_loc("Close")] = 101.1
        frame.iloc[-1, frame.columns.get_loc("Close")] = 100.9
        frame.iloc[-1, frame.columns.get_loc("Low")] = 100.7
        result = scanner.detect_support_approach(
            frame, atr_value=0.5, volume_ratio=1.1, rsi_value=55.0
        )
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["touches"], 2)
        self.assertLessEqual(result["distance_pct"], 1.5)

    def test_support_reaction_detects_bounce_without_vwap_as_hard_gate(self):
        frame = sample_frame()
        frame.iloc[-1, frame.columns.get_loc("Open")] = 99.7
        frame.iloc[-1, frame.columns.get_loc("High")] = 100.3
        frame.iloc[-1, frame.columns.get_loc("Low")] = 99.5
        frame.iloc[-1, frame.columns.get_loc("Close")] = 100.2
        result = scanner.detect_support_retest(
            frame, atr_value=0.5, vwap_value=100.3,
            rsi_value=55.0, volume_ratio=1.2
        )
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["touches"], 2)
        self.assertGreater(result["target"], 100.2)

    def test_broken_support_does_not_generate_early_warning(self):
        frame = sample_frame()
        frame.iloc[-1, frame.columns.get_loc("Close")] = 98.9
        frame.iloc[-1, frame.columns.get_loc("Low")] = 98.7
        result = scanner.detect_support_approach(
            frame, atr_value=0.5, volume_ratio=1.4, rsi_value=48.0
        )
        self.assertIsNone(result)

    def test_high_volume_range_breakout_is_detected(self):
        idx = pd.date_range("2026-12-01 10:00", periods=30, freq="5min", tz="Europe/Istanbul")
        frame = pd.DataFrame({
            "Open": [100.0] * 30,
            "High": [100.3] * 30,
            "Low": [99.7] * 30,
            "Close": [100.0] * 30,
            "Volume": [1000.0] * 30,
        }, index=idx)
        frame.iloc[-1, frame.columns.get_loc("Open")] = 100.2
        frame.iloc[-1, frame.columns.get_loc("High")] = 101.4
        frame.iloc[-1, frame.columns.get_loc("Low")] = 100.1
        frame.iloc[-1, frame.columns.get_loc("Close")] = 101.2
        result = scanner.detect_range_breakout(
            frame, atr_value=0.5, vwap_value=100.0,
            rsi_value=68.0, volume_ratio=2.2
        )
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["range_high"], 100.3)

    def test_range_breakout_rejects_low_volume_move(self):
        idx = pd.date_range("2026-12-01 10:00", periods=30, freq="5min", tz="Europe/Istanbul")
        frame = pd.DataFrame({
            "Open": [100.0] * 30, "High": [100.3] * 30,
            "Low": [99.7] * 30, "Close": [100.0] * 30,
            "Volume": [1000.0] * 30,
        }, index=idx)
        frame.iloc[-1, frame.columns.get_loc("Open")] = 100.2
        frame.iloc[-1, frame.columns.get_loc("High")] = 101.4
        frame.iloc[-1, frame.columns.get_loc("Low")] = 100.1
        frame.iloc[-1, frame.columns.get_loc("Close")] = 101.2
        result = scanner.detect_range_breakout(
            frame, atr_value=0.5, vwap_value=100.0,
            rsi_value=68.0, volume_ratio=1.1
        )
        self.assertIsNone(result)

    def test_rank_score_is_bounded(self):
        signal = {
            "rsi": 58.0, "volume_ratio": 1.8,
            "flow": {"flow_score": 65.0},
            "support": None, "entry": 100.0, "stop": 98.0,
            "target": 104.0, "signal_type": "DESTEK_YAKLASIM",
        }
        score = scanner.rank_signal(signal)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
