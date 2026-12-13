#!/usr/bin/env bash
# Neural Chess launcher for Linux. Run:  bash play.sh
# The first run sets up a private Python environment in the .venv folder.
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/setup-done ]; then
  echo "First run: setting up Neural Chess."
  echo "This downloads about 300 MB and takes a few minutes. Later starts are quick."
  echo
  if ! python3 -m venv .venv; then
    echo
    echo "Could not create a Python environment. Run this, then try again:"
    echo "    sudo apt install python3-venv python3-pip"
    exit 1
  fi
  if .venv/bin/python -m pip install --upgrade pip &&
     .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu &&
     .venv/bin/python -m pip install -r requirements-play.txt; then
    touch .venv/setup-done
  else
    echo
    echo "Setup did not finish. Check your internet connection and run play.sh again."
    echo "If it keeps failing, see \"Troubleshooting\" in the user's guide."
    exit 1
  fi
fi
echo "Starting Neural Chess. Your browser will open in a moment."
echo "Keep this window open while you play. Press Ctrl+C here to stop the game."
exec .venv/bin/python -m neuralchess.server "$@"
