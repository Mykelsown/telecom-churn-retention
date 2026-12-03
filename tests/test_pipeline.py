import json

from churn.__main__ import main


def test_full_pipeline_on_synthetic_data(joined, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    from make_synthetic_data import CLIENT_COLUMNS, RECORD_COLUMNS

    joined[CLIENT_COLUMNS].to_csv(data / "Client.csv", index=False)
    joined[RECORD_COLUMNS].to_csv(data / "Record.csv", index=False)

    res = main(["--data-dir", str(data), "--out-dir", str(tmp_path / "out"), "--any-size"])

    saved = json.loads((tmp_path / "out" / "results.json").read_text())
    assert saved["n_rows"] == len(joined)
    assert 0.5 < res["auc_lgbm"] <= 1 and 0.5 < res["auc_logit"] <= 1
    assert len(res["decile_churn_rate"]) == 10
    assert res["business"]["lift_in_breakeven"] > 1
    figs = {p.name for p in (tmp_path / "out" / "fig").iterdir()}
    assert {"model_roc.png", "model_deciles.png", "business_profit.png", "business_sensitivity.png"} <= figs
