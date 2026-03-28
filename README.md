# DevInsight AI

Analyze any GitHub user's productivity, commit patterns, and burnout risk.

## Setup

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Flask backend
```bash
python app.py
```
Backend runs at: http://localhost:5000

### 3. Open the frontend
Open `index.html` in your browser directly (double-click or `open index.html`),
or serve it with any static server:
```bash
python -m http.server 8080
# then open http://localhost:8080
```

## Features

- **30-day commit analysis** — fetches data across all public repos
- **Productivity Score (0–100)** — weighted blend of consistency, regularity, volume, and streak
- **Burnout Risk (Low/Medium/High)** — detects gap-burst patterns, Z-score spikes, and recent overactivity
- **Activity Heatmap** — color-coded day-by-day view
- **Commit Frequency Chart** — bar chart with spike highlighting
- **Top Repos** — ranked by commit count with visual bars
- **AI Insight** — generated natural language summary

## ML Scoring Model

The productivity score is a weighted composite:
- **Consistency** (35%) — fraction of days with at least 1 commit
- **Regularity** (25%) — inverse of coefficient of variation among active days
- **Volume** (25%) — log-normalized total commit count
- **Streak** (15%) — longest consecutive active-day streak

Burnout risk uses:
- Z-score spike detection (days > 2σ above personal mean)
- Gap-burst pattern detection (silence followed by overwork)
- Recency ratio (recent week vs rolling average)

## Notes

- Uses unauthenticated GitHub API (60 req/hour limit)
- For higher limits, add a GitHub token to `HEADERS` in `app.py`
- Analyzes only public repos and commits authored by the user
