#!/bin/bash
# Shared CISPA European Championship (Finals) config.
# Source this from any script/session that needs to submit or reach team storage:
#   source cluster/team_config.sh
#
# This is a private repo and the team decided the API key can live here
# directly (2026-07-02) instead of behind a gitignored secret file — do not
# make this repo public without pulling the key first.

export CISPA_TEAM_NAME="SeeWeedZ"
export CISPA_TEAM_NUMBER=99                             # venue table number
export CISPA_API_KEY="caac62a03f5091035fbc36d13f1e6e7c"  # from Adam Dziedzic/Franziska Boenisch, 2026-07-02 — do not share outside the team
export CISPA_LEADERBOARD_URL="http://35.192.205.84"      # same host for all 3 tasks; see CLUSTER.md for per-task submission format

export JURECA_PROJECT="training2625"
export JURECA_SCRATCH="/p/scratch/${JURECA_PROJECT}"

# Owner setup ran 2026-07-02: upadhyay2 owns the shared team folder, ACLs
# restrict it to exactly these four JuDoor usernames (group/other = ---).
export JURECA_TEAM_OWNER="upadhyay2"
export JURECA_TEAM_FOLDER="${CISPA_TEAM_NAME}"
export JURECA_TEAM_DIR="${JURECA_SCRATCH}/${JURECA_TEAM_OWNER}/${JURECA_TEAM_FOLDER}"
export JURECA_TEAMMATES="grover4 nordqvist1 yu18"
