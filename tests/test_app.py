"""Exercise the committed dashboard through Streamlit's in-process runner."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src/riskbridge/app.py"


def _app() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not app.exception and not app.error
    return app


def _metrics(app: AppTest) -> dict:
    assert not app.exception and not app.error
    return {metric.label: metric.value for metric in app.metric}


def test_executive_to_policy_lab_and_back() -> None:
    app = _app()
    assert _metrics(app)["Approval rate"] == "73.4%"
    app.button[0].click().run()
    metrics = _metrics(app)
    assert metrics["Auto-approve"] == "75,831"
    assert metrics["Manual review"] == "5,588"
    assert metrics["Decline"] == "21,852"
    assert metrics["Observed charge-off rate"] == "0.33%"
    assert metrics["Profit after review costs"] == "$778.71M"
    app.number_input(key="lab_review_cost").set_value(100.0).run()
    assert _metrics(app)["Profit after review costs"] == "$778.15M"
    app.slider(key="lab_targets").set_range(70, 70).run()
    assert _metrics(app)["Manual review"] == "0"
    assert _metrics(app)["Profit after review costs"] == "$778.71M"
    app.selectbox(key="lab_model").select("Scorecard (WOE logistic)").run()
    assert _metrics(app)["Auto-approve"] == "74,262"
    for view in ["Model quality", "Segment access", "Method & data", "Policy lab"]:
        app.radio(key="view").set_value(view).run()
        assert not app.exception and not app.error
    assert _metrics(app)["Auto-approve"] == "74,262"
    app.button[0].click().run()
    assert _metrics(app)["Manual review"] == "5,588"
    assert app.number_input(key="lab_review_cost").value == 0


def test_lab_segments_case_filters_and_outcome_reveal() -> None:
    app = _app()
    app.radio(key="view").set_value("Policy lab").run()
    app.segmented_control(key="lab_section").set_value("Segment access").run()
    assert not app.exception and len(app.dataframe[0].value) == 5
    app.selectbox(key="lab_segment").select("Fiscal year").run()
    assert not app.exception and len(app.dataframe[0].value) == 2
    app.segmented_control(key="lab_section").set_value("Case review").run()
    assert not app.exception and not app.error
    cases = app.dataframe[0].value
    assert len(cases) == 5588 and "target" not in cases.columns
    loan_id = cases["Loan ID"].iloc[1]
    app.text_input(key="lab_search").set_value(loan_id.lower()).run()
    assert not app.exception and len(app.dataframe[0].value) == 1
    assert loan_id in app.subheader[-1].value
    assert not app.toggle[0].value
    app.toggle[0].set_value(True).run()
    assert not app.exception and app.info[-1].value in {"Charged off", "Paid in full"}
    app.text_input(key="lab_search").set_value("no-match").run()
    assert not app.exception and not app.dataframe
    assert "No matching" in app.info[-1].value
    app.text_input(key="lab_search").set_value("").run()
    app.selectbox(key="lab_term").select("<=3 years").run()
    assert not app.exception and len(app.dataframe[0].value) == 334
    assert _metrics(app)["Manual review"] == "5,588"
