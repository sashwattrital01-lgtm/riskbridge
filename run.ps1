param(
    [Parameter(Position = 0)]
    [ValidateSet("data", "pipeline", "report", "all", "app", "test", "lint")]
    [string]$Command = "all"
)

$env:PYTHONPATH = "src"

switch ($Command) {
    "data"     { python -m riskbridge.data.load --config configs/base.yaml }
    "pipeline" { python -m riskbridge.pipeline --config configs/base.yaml }
    "report"   { python -m riskbridge.reporting --config configs/base.yaml }
    "all"      {
        python -m riskbridge.data.load --config configs/base.yaml
        python -m riskbridge.pipeline --config configs/base.yaml
        python -m riskbridge.reporting --config configs/base.yaml
    }
    "app"      { python -m streamlit run src/riskbridge/app.py }
    "test"     { python -m pytest -q }
    "lint"     { python -m ruff check src tests }
}
