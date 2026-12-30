### Task 10: The runbook

**Files:**
- Create: `docs/vast.md`
- Modify: `docs/kaggle.md` (one line pointing to `docs/vast.md`, in the
  budgeting section; the 5070 Ti column is added after batch 1)

`docs/vast.md` contains:
1. **The user's one-time setup:**
   - the Vast account and credit, and a restricted API key (`instance_read`,
     `instance_write`, `user_read`, `misc`): `gh secret set VAST_API_KEY`;
   - running `mirror-data.yml`;
   - creating the fine-grained HF token (write the scratch bucket
     `HeyLain/deluge-scratch`, read `HeyLain/deluge-long4k`, nothing
     account-wide; Task 0's V8): `gh secret set HF_HOST_TOKEN`.
2. **Queueing a batch:** the `runs.yaml` entry fields, `hours` from measured
   tok/s, and how to compute the worst-case spend the guard will demand.
3. **Watching:** state commits; `gh workflow run vast.yml -f command=tick`.
4. **Stopping everything:** `gh workflow run vast.yml -f command=halt`. The
   last resort is `vastai destroy instance <id> -y` (without `-y` it destroys
   nothing), or the Vast console.
5. **What a run costs**, as a table: the measured tok/s per GPU and model,
   and $/h.
6. **The hardware rule**, linked to the M1 amendment.

- [ ] **Step 1: Write it.** Every command in it must be one Task 7/8
  provides.
- [ ] **Step 2: Commit.** `docs: Vast runbook`

---

