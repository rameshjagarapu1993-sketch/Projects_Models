import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from churn_analysis import clean_and_engineer, load_data, run_analysis


def make_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    row_count = 100
    data = {
        "customer_id": [f"CU{i:04d}" for i in range(row_count)],
        "industry": rng.choice(["Retail", "EdTech", "Unknown"], row_count).tolist(),
        "company_size": rng.choice(["1-50", "51-200"], row_count).tolist(),
        "plan_type": rng.choice(["Starter", "Growth", "Enterprise"], row_count).tolist(),
        "contract_type": rng.choice(["Monthly", "Annual"], row_count).tolist(),
        "tenure_months": rng.integers(1, 60, row_count),
        "monthly_bill_inr": rng.integers(5000, 120000, row_count),
        "active_users": rng.integers(1, 100, row_count),
        "logins_last_30d": rng.integers(5, 100, row_count).astype(float),
        "bot_conversations_last_30d": rng.integers(50, 900, row_count),
        "features_used": rng.integers(1, 10, row_count),
        "support_tickets_last_90d": rng.integers(0, 8, row_count),
        "avg_csat": rng.uniform(2.0, 5.0, row_count),
        "nps_score": rng.integers(-100, 100, row_count).astype(float),
        "payment_delays_last_6m": rng.integers(0, 5, row_count),
        "has_integrations": rng.choice(["Y", "N"], row_count).tolist(),
        "onboarding_completed": rng.choice(["Y", "N"], row_count).tolist(),
        "dedicated_csm": rng.choice(["Y", "N"], row_count).tolist(),
        "refund_issued": rng.choice(["Y", "N"], row_count).tolist(),
        "churned_next_quarter": rng.integers(0, 2, row_count),
    }
    frame = pd.DataFrame(data)
    frame.loc[0, "industry"] = np.nan
    frame.loc[0, "logins_last_30d"] = np.nan
    return frame


class ChurnAnalysisTests(unittest.TestCase):
    def test_clean_and_engineer(self):
        frame = clean_and_engineer(make_dataset())
        self.assertEqual(frame["industry"].isna().sum(), 0)
        self.assertEqual(frame["logins_last_30d"].isna().sum(), 0)
        self.assertIn("logins_per_active_user", frame.columns)

    def test_load_data_requires_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.csv"
            pd.DataFrame({"customer_id": ["CU0001"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "churned_next_quarter"):
                load_data(path)

    def test_run_analysis_writes_outputs(self):
        frame = make_dataset()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "data.csv"
            output_path = root / "output"
            frame.to_csv(input_path, index=False)

            results = run_analysis(input_path, output_path)

            self.assertIn("XGBoost", results["cv_results"].index)
            self.assertTrue((output_path / "Customer_Churn_Analysis.xlsx").exists())
            self.assertTrue((output_path / "confusion_matrix.png").exists())


if __name__ == "__main__":
    unittest.main()
