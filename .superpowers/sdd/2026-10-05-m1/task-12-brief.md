### Task 12: Chain: the `export` flag and the done record

Design §9, "Changes to the chain". `runs.yaml` gains an optional `export` that defaults to false, and the done record gains `side` and `export`. Those two fields and nothing else: the existing rehearsal tests pass unchanged.

**Files:**
- Modify: `deluge/chain/queue.py`, `deluge/chain/step.py`, `configs/chain/runs.yaml` (header comment)
- Test: `tests/test_chain_queue.py`, `tests/test_chain_step.py`

**Interfaces:**
- Consumes: nothing new.
- Produces:
  - Every loaded queue entry has `"export": bool`. A non-boolean raises `ConfigError` matching `export must be true or false`.
  - Every done record has `"side": "a" | "b" | None` and `"export": bool`.

- [ ] **Step 1: Write the failing tests**

**Modify `tests/test_chain_queue.py`:**

```diff
--- a/tests/test_chain_queue.py
+++ b/tests/test_chain_queue.py
@@ -97,3 +97,18 @@ def test_smoke_model_trains_and_the_crashing_arm_crashes(monkeypatch):
     assert loss.ndim == 0 and model.head.weight.grad is not None
     with pytest.raises(RuntimeError, match="deliberate"):
         smoke.build_crashing(cfg)
+
+
+def test_export_defaults_to_off(tmp_path):
+    [run] = load_queue(write(tmp_path, GOOD))
+    assert run["export"] is False
+
+
+def test_export_may_be_switched_on(tmp_path):
+    [run] = load_queue(write(tmp_path, GOOD + "    export: true\n"))
+    assert run["export"] is True
+
+
+def test_rejects_an_export_that_is_not_a_boolean(tmp_path):
+    with pytest.raises(ConfigError, match="export must be true or false"):
+        load_queue(write(tmp_path, GOOD + "    export: yes please\n"))
```

**Modify `tests/test_chain_step.py`:**

```diff
--- a/tests/test_chain_step.py
+++ b/tests/test_chain_step.py
@@ -307,3 +307,19 @@ def test_a_session_json_without_the_checkpoint_field_still_hands_off():
     start = running(side="a", session=1, handed_off=False)
     state, action = step(start, [RUN], report(start, 2, 100), NOW)
     assert action == Push(side="b", first=False) and state["handed_off"] is True
+
+
+# ---- what the exporter reads (M1 design 9) ---------------------------------- #
+
+def test_the_done_record_names_the_last_side_and_the_export_flag():
+    start = running(side="b", session=3, handed_off=True)
+    start["run"]["export"] = True
+    state, _ = step(start, [RUN], report(start, 0, 1000), NOW)
+    [done] = state["done"]
+    assert done["side"] == "b" and done["export"] is True
+
+
+def test_a_run_from_before_the_export_field_is_not_exported():
+    start = running()                    # RUN has no "export" key
+    state, _ = step(start, [RUN], report(start, 0, 1000), NOW)
+    assert state["done"][0]["export"] is False
```

- [ ] **Step 2: Run them to see them fail**

Run: `$PY -m pytest tests/test_chain_queue.py tests/test_chain_step.py -q`
Expected: `5 failed, 51 passed`: `KeyError: 'export'` and `unknown field(s) export`.

- [ ] **Step 3: Add the flag and the fields**

**Modify `deluge/chain/queue.py`:**

```diff
--- a/deluge/chain/queue.py
+++ b/deluge/chain/queue.py
@@ -19,7 +19,9 @@ MAX_NAME = 50 - len("deluge-") - len("-a")
 ACCELERATORS = ("cpu", "gpu")
 DATA_RE = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+:[^\s:]+$")
 REQUIRED = ("name", "model", "train", "accelerator", "data")
-DEFAULTS = {"model_impl": "deluge.model:build"}
+# export: whether .github/workflows/export.yml exports the run once it is done
+# (deluge/chain/export.py). Off by default, so the rehearsal history never is.
+DEFAULTS = {"model_impl": "deluge.model:build", "export": False}
 
 
 def load_queue(path: Union[str, Path]) -> List[Dict[str, Any]]:
@@ -59,5 +61,8 @@ def load_queue(path: Union[str, Path]) -> List[Dict[str, Any]]:
             raise ConfigError(
                 f"{where}: data {data!r} must be `synthetic` or "
                 f"`<owner>/<dataset>:<file>`")
+        if not isinstance(entry.get("export", False), bool):
+            raise ConfigError(f"{where}: export must be true or false, got "
+                              f"{entry['export']!r}")
         queue.append({**DEFAULTS, **entry})
     return queue
```

**Modify `deluge/chain/step.py`:**

```diff
--- a/deluge/chain/step.py
+++ b/deluge/chain/step.py
@@ -104,9 +104,12 @@ def _failed(s: State, next_side: str, now: datetime, why: str) -> Tuple[State, A
 
 
 def _record(s: State, now: datetime, skipped: bool = False) -> Dict[str, Any]:
+    # side and export are what deluge/chain/export.py needs: which kernel ran
+    # the last session (its output holds the results), and whether to export.
     record = {"name": s["run"]["name"], "run_id": s["run"]["run_id"],
               "commit": s["run"]["commit"], "sessions": s["session"],
-              "finished": _iso(now)}
+              "finished": _iso(now), "side": s["side"],
+              "export": bool(s["run"].get("export", False))}
     if skipped:
         record["skipped"] = True
     return record
```

**Modify `configs/chain/runs.yaml`:**

```diff
--- a/configs/chain/runs.yaml
+++ b/configs/chain/runs.yaml
@@ -12,4 +12,7 @@
 #   model_impl:  factory, default deluge.model:build
 #   accelerator: cpu | gpu (gpu = Kaggle T4)
 #   data:        synthetic | <owner>/<dataset>:<file>
+#   export:      true | false, default false: once done, export.yml commits the
+#                results to docs/results/runs/<name>/ and uploads the
+#                checkpoint to Hugging Face (docs/kaggle.md, "Results")
 runs: []
```

- [ ] **Step 4: Run them to see them pass**

Run: `$PY -m pytest tests/test_chain_queue.py tests/test_chain_step.py -q`
Expected: `56 passed`. Then `$PY -m pytest -q`: `454 passed, 1 skipped`.

- [ ] **Step 5: Commit**

```bash
git add deluge/chain/queue.py deluge/chain/step.py configs/chain/runs.yaml tests/test_chain_queue.py tests/test_chain_step.py
git commit -F - <<'EOF'
chain: export flag on runs, and side and export in done records

What the exporter needs: which kernel ran a run's last session, and
whether to export the run at all. Off by default, so the rehearsal
history is never exported.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014aUsWk2mR3EEzk211iLJE2
EOF
```

---

