"""Python mirror of cluster/team_config.sh — single source of truth for the
team's leaderboard credentials so submission scripts don't each hardcode the
key. Keep in sync with team_config.sh if either changes."""

CISPA_TEAM_NAME = "SeeWeedZ"
CISPA_TEAM_NUMBER = 99
CISPA_API_KEY = "caac62a03f5091035fbc36d13f1e6e7c"  # from Adam Dziedzic/Franziska Boenisch, 2026-07-02
CISPA_LEADERBOARD_URL = "http://35.192.205.84"  # same host for all 3 tasks

TASK_IDS = {
    1: "30-watermark-localization",
    2: "29-mgi",
    3: "21-fl-audit",
}
