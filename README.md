# World Cup Eras: Blowouts

Layer-2 experiment lane for the World Cup Surprising Truths campaign.

Hypothesis: despite World Cup expansion, modern tournaments have fewer 3+ goal
blowouts than the early World Cup era.

## Reproduce

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python src/era_blowouts.py
```

Input: `martj42_results.csv`, copied from the campaign catalog R2 checkout of
Kaggle dataset `martj42/intl-results`.

Outputs:

- `artifacts/hero_era_blowouts.png`
- `artifacts/hero_era_blowouts.svg`
- `artifacts/era_blowout_metrics.json`
- `artifacts/era_blowout_summary.csv`

