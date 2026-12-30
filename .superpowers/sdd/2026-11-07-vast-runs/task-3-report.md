# Task 3 report: VastCLI wrapper

## Implemented
`deluge/vast/api.py`: VastError, Offer, Instance, VastCLI (balance, offers, instances, create, destroy), one `_run(args, body=True)`.
- `--raw` is placed per command in the callers (never after `--args`), per the decision; `_run` itself adds nothing.
- stdin=DEVNULL, capture_output, text, no env=. Key never in argv. VAST_API_KEY value replaced by `***` in VastError messages.
- stderr scanned (whole text, then per line) for `{"error": true}`; message carries status_code and msg. Non-zero exit, empty stdout, non-JSON stdout all raise. destroy uses body=False.
- create refuses env over 30,000 (sum len(k)+len(v)+4) and any key/value with space, quote, backslash before calling the CLI. Reply's instance_api_key is never echoed; missing new_contract error carries no body.
- Status map as in the brief, first match wins.

## Tests
tests/test_vast_api.py: 17 tests, all brief names present, plus extras (several geolocations, destroy error, non-zero exit, key redaction).
Full suite: 633 passed, 1 skipped.

## TDD
RED: `.venv/bin/python -m pytest tests/test_vast_api.py -q` -> ModuleNotFoundError: No module named 'deluge.vast.api' (collection error), expected, module absent.
GREEN: same command -> 17 passed (one first-run failure was my test calling balance() against a create fixture; test fixed).

## Files
deluge/vast/api.py, tests/test_vast_api.py, this report.

## Self-review / concerns
None blocking. Env keys are also checked for forbidden characters (slightly beyond the brief). `_run` does not add `--raw` itself (brief step 3 says it does; overridden by the stated decision).
