# Task 10 report

Files: created docs/vast.md; docs/kaggle.md +1 pointer line (after the Budgeting section's last paragraph). No code/config/workflow/test changes. pytest: 804 passed, 1 skipped.

## Sections
Intro; One-time setup (5 steps); Queueing a batch (entry example, hours formula, spend guard + worked example, global-names ruling 24); Watching (incl. ruling 30, emails list); Stopping everything (ruling 23, last resort); What a run costs (ruling 31); The hardware rule.

## Commands and providers
- `gh secret set VAST_API_KEY / HF_HOST_TOKEN`: workflow env, vast.yml:56-61 (tick.py main requires them).
- `vastai create api-key --permission_file`: docs/vast-spike.md "Restricted keys".
- `gh workflow run mirror-data.yml`: mirror-data.yml (inputs kaggle, hf, scratch, defaults as stated); needs KAGGLE_*, HF_TOKEN.
- `gh workflow run vast.yml -f command=tick|resume|halt`: vast.yml:20-26; tick.py --command choices.
- `gh workflow run export.yml`: export.yml workflow_dispatch.
- `vastai destroy instance <id> -y`, `vastai show instances`: spike V3, V9/destroy confirmation.
- Cron minutes 7,37: vast.yml:17. Master-only: vast.yml `if`.
- Entry fields: queue.py REQUIRED/DEFAULTS, runs.yaml header. Guard: step.affordable, tick._launch (all or none, message text). limit_hours = 2*hours: step.start. Trainer stops 20 min early: tick DEADLINE_MARGIN_MINUTES; slack 30: vast.yaml slack_minutes.
- Emails: step.halt_run/NO_GPU max_wrong_gpu 3, low_balance 1.0, MAX_API_ERRORS 6 (chain/step.py:30), tick destroy-not-confirmed/queue-load fails, step.start row 2.
- Ruling 23: tick.py run() read-failure branch. Ruling 30: export.py sweep_scratch.

## Numbers
- 40,768 / 51,199 / 43,038 / 31,680 tok/s: docs/kaggle.md Memory table.
- ~9.5k Kaggle 2xT4: rehearse-m1 train.csv, computed here: median 9466, mean 9354, range 6438-10639 over 80 steps.
- $0.171-0.30 (17 of 23), $0.41-1.49, $2.6-80/TB: spike market snapshot. $0.1711/h cheapest: spike Part B. max_dph 0.60, low_balance 1.0: vast.yaml.
- Derived (labelled arithmetic in doc): 2.26e9/40768/3600=15.4 h; x0.1711=$2.63; x0.30=$4.62; 2xT4 ~66 h; worked example 3x32x0.1711=$16.43.

## Self-review / concerns
- Console wording for creating the Vast key and HF token is generic (no UI paths verified).
- The doc states setup is after merge to master (workflow master-only; dispatch needs default branch). Controller may want to confirm that ordering.
- "Instances destroy themselves on every exit path" taken from the brief/spike, host/bootstrap not re-audited line by line.
- Rate for rented 5070 Ti marked unconfirmed until Task 12; kaggle.md 5070 Ti column not added.
- Used "Early A1 read" section label for the amendment; spec line ~495.
