from flask import Flask, jsonify, request
from flask_cors import CORS
from datetime import datetime, timedelta
import requests
import math
import statistics

app = Flask(__name__)
CORS(app)

GITHUB_API = "https://api.github.com"
HEADERS = {"Accept": "application/vnd.github.v3+json"}


def fetch_user(username):
    r = requests.get(f"{GITHUB_API}/users/{username}", headers=HEADERS)
    if r.status_code == 404:
        return None, "User not found"
    if r.status_code != 200:
        return None, f"GitHub API error: {r.status_code}"
    return r.json(), None


def fetch_repos(username):
    repos = []
    page = 1
    while True:
        r = requests.get(
            f"{GITHUB_API}/users/{username}/repos",
            headers=HEADERS,
            params={"per_page": 100, "page": page, "sort": "updated"},
        )
        if r.status_code != 200 or not r.json():
            break
        batch = r.json()
        repos.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return repos


def fetch_commits_for_repo(username, repo_name, since_iso):
    commits = []
    page = 1
    while True:
        r = requests.get(
            f"{GITHUB_API}/repos/{username}/{repo_name}/commits",
            headers=HEADERS,
            params={"author": username, "since": since_iso, "per_page": 100, "page": page},
        )
        if r.status_code != 200:
            break
        batch = r.json()
        if not isinstance(batch, list) or not batch:
            break
        commits.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return commits


def build_commit_timeline(username, repos, days=30):
    since = datetime.utcnow() - timedelta(days=days)
    since_iso = since.isoformat() + "Z"

    daily_counts = {(since + timedelta(days=i)).strftime("%Y-%m-%d"): 0 for i in range(days + 1)}
    repo_commit_counts = {}
    total = 0

    active_repos = [r for r in repos if not r.get("fork", False)][:20]  # limit API calls

    for repo in active_repos:
        commits = fetch_commits_for_repo(username, repo["name"], since_iso)
        count = 0
        for c in commits:
            try:
                date_str = c["commit"]["author"]["date"][:10]
                if date_str in daily_counts:
                    daily_counts[date_str] += 1
                    count += 1
                    total += 1
            except (KeyError, TypeError):
                pass
        if count > 0:
            repo_commit_counts[repo["name"]] = count

    return daily_counts, repo_commit_counts, total


# --- ML Model (Isolation Forest-style heuristic + statistical scoring) ---

def compute_productivity_score(daily_counts):
    values = list(daily_counts.values())
    active_days = sum(1 for v in values if v > 0)
    total_days = len(values)
    total_commits = sum(values)

    if total_commits == 0:
        return 0, []

    # 1. Consistency score (what fraction of days had activity)
    consistency = active_days / total_days  # 0–1

    # 2. Regularity score (inverse of coefficient of variation among active days)
    active_vals = [v for v in values if v > 0]
    if len(active_vals) > 1:
        cv = statistics.stdev(active_vals) / (statistics.mean(active_vals) + 1e-9)
        regularity = max(0, 1 - cv / 3)  # normalize
    else:
        regularity = 0.3

    # 3. Volume score (log-normalized)
    volume = min(1.0, math.log1p(total_commits) / math.log1p(150))

    # 4. Streak score
    streak = compute_longest_streak(values)
    streak_score = min(1.0, streak / 14)

    score = (
        consistency * 35 +
        regularity * 25 +
        volume * 25 +
        streak_score * 15
    )
    return round(score), active_vals


def compute_longest_streak(values):
    best = current = 0
    for v in values:
        if v > 0:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def compute_burnout_risk(daily_counts, active_vals):
    values = list(daily_counts.values())
    total_commits = sum(values)

    if total_commits == 0:
        return "Low", 0.0

    # Detect spikes relative to personal baseline
    if len(active_vals) < 3:
        return "Low", 0.1

    mean = statistics.mean(active_vals)
    stdev = statistics.stdev(active_vals) if len(active_vals) > 1 else 0

    # Z-scores for each day
    z_scores = [(v - mean) / (stdev + 1e-9) for v in values]
    spike_days = sum(1 for z in z_scores if z > 2.0)
    max_z = max(z_scores) if z_scores else 0

    # Check for gaps followed by bursts (classic burnout pattern)
    gap_burst_events = 0
    i = 0
    while i < len(values) - 3:
        if values[i] == 0 and values[i + 1] == 0:
            # gap of 2+ days
            burst = max(values[i + 2:i + 5]) if i + 5 <= len(values) else max(values[i + 2:])
            if burst > mean * 2:
                gap_burst_events += 1
        i += 1

    # Recent week activity vs prior weeks
    recent_week = sum(values[-7:])
    prior_weeks = sum(values[:-7]) / max(1, (len(values) - 7) / 7)
    recency_ratio = recent_week / (prior_weeks + 1e-9)

    # Compute risk score (0–1)
    risk_score = (
        min(1.0, spike_days / 5) * 0.3 +
        min(1.0, max_z / 4) * 0.25 +
        min(1.0, gap_burst_events / 3) * 0.25 +
        min(1.0, max(0, recency_ratio - 1.5) / 3) * 0.2
    )

    if risk_score < 0.25:
        label = "Low"
    elif risk_score < 0.55:
        label = "Medium"
    else:
        label = "High"

    return label, round(risk_score, 2)


def generate_ai_insight(score, burnout_risk, active_days, total_commits, streak, repo_count):
    insights = []

    if total_commits == 0:
        return "No commit activity detected in the last 30 days. This account may be inactive or primarily contributes to private repositories."

    # Productivity commentary
    if score >= 80:
        insights.append("You demonstrate exceptional coding consistency and high output volume")
    elif score >= 60:
        insights.append("Your productivity profile shows solid, reliable development habits")
    elif score >= 40:
        insights.append("Your activity shows moderate engagement with room for improvement")
    else:
        insights.append("Activity levels are relatively low over the past 30 days")

    # Streak insight
    if streak >= 14:
        insights.append(f"an impressive {streak}-day commit streak highlights strong discipline")
    elif streak >= 7:
        insights.append(f"a {streak}-day streak shows good momentum")

    # Burnout insight
    if burnout_risk == "High":
        insights.append("however, irregular spikes and gap-burst patterns strongly indicate burnout risk — consider pacing your work more evenly")
    elif burnout_risk == "Medium":
        insights.append("some activity spikes suggest occasional overworking; monitor your work-life balance")
    else:
        insights.append("and your activity pattern is well-balanced with minimal burnout indicators")

    # Breadth insight
    if repo_count >= 5:
        insights.append(f"spread across {repo_count} active repositories, indicating broad project engagement")
    elif repo_count >= 2:
        insights.append(f"focused across {repo_count} repositories")

    return ". ".join(s.capitalize() for s in insights) + "."


@app.route("/api/analyze", methods=["GET"])
def analyze():
    username = request.args.get("username", "").strip()
    if not username:
        return jsonify({"error": "Username is required"}), 400

    user, err = fetch_user(username)
    if err:
        return jsonify({"error": err}), 404

    repos = fetch_repos(username)
    daily_counts, repo_commit_counts, total_commits = build_commit_timeline(username, repos)

    score, active_vals = compute_productivity_score(daily_counts)
    active_days = sum(1 for v in daily_counts.values() if v > 0)
    streak = compute_longest_streak(list(daily_counts.values()))
    burnout_risk, burnout_score = compute_burnout_risk(daily_counts, active_vals)

    insight = generate_ai_insight(
        score, burnout_risk, active_days, total_commits,
        streak, len(repo_commit_counts)
    )

    top_repos = sorted(repo_commit_counts.items(), key=lambda x: x[1], reverse=True)[:8]

    return jsonify({
        "username": username,
        "name": user.get("name") or username,
        "avatar": user.get("avatar_url"),
        "bio": user.get("bio"),
        "followers": user.get("followers", 0),
        "public_repos": user.get("public_repos", 0),
        "total_commits": total_commits,
        "active_days": active_days,
        "longest_streak": streak,
        "productivity_score": score,
        "burnout_risk": burnout_risk,
        "burnout_score": burnout_score,
        "ai_insight": insight,
        "daily_commits": daily_counts,
        "top_repos": [{"name": n, "commits": c} for n, c in top_repos],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
