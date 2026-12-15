import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class StubModel:
    """Deterministic stand-in with the sklearn predict_proba interface.

    Routes by keyword so API/policy tests do not need a trained model.
    """

    classes_ = np.array(
        ["card_arrival", "exchange_rate", "lost_or_stolen_card"]
    )

    def predict_proba(self, texts):
        rows = []
        for text in texts:
            lowered = text.lower()
            if "stolen" in lowered or "lost my card" in lowered:
                rows.append([0.05, 0.05, 0.90])
            elif "exchange" in lowered:
                rows.append([0.05, 0.90, 0.05])
            elif "vague" in lowered:
                rows.append([0.40, 0.35, 0.25])
            else:
                rows.append([0.90, 0.05, 0.05])
        return np.array(rows)


@pytest.fixture
def stub_model():
    return StubModel()
