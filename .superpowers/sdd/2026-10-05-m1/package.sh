#!/usr/bin/env bash
# review-package plus the full commit messages (the trailers are a plan constraint).
set -euo pipefail
SK=/home/LAIN/.claude/plugins/cache/claude-plugins-official/superpowers/6.4.1/skills/subagent-driven-development
out=$(bash $SK/scripts/review-package docs/superpowers/plans/2026-10-05-m1.md "$1" "$2")
echo "$out"
file=$(echo "$out" | sed "s/^wrote //; s/: [0-9]* commit.*//")
{ echo; echo "## Full commit messages"; git log --format='%h%n%B' "$1..$2"; } >> "$file"
