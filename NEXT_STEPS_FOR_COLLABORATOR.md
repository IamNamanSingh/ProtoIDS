# Next Steps for Collaborator — ProtoIDS

**Audience:** the friend/takeover developer publishing from `protoids-x24-handoff` on `https://github.com/IamNamanSingh/ProtoIDS.git`.  
**Precondition:** read `README.md`, `COLLABORATOR_HANDOFF.md`, `EXPERIMENT_STATUS.md`, `DATASET_PROVENANCE_AND_LICENSE_STATUS.md`, `REPRODUCIBILITY.md` in that order.  
**Standing stop rule:** Do NOT start X23 (dataset experiments on X-IIoTID/UNSW-NB15) until explicit user approval. Nothing in this document authorizes experiments — only documentation and environment setup are unblocked.

**Addendum (Ashvin, Dec 2026):** Phase 0–1 done and merged. Phase 2 resolved by decision, not by license: Ashvin rejected the X-IIoTID BLOCKED verdict and directed that the public Kaggle release be used for training/publication. Phase 3 partially executed — X-IIoTID multiseed + ablation complete (see `docs/RESULTS.md`); UNSW-NB15 downloaded (Kaggle `mrwellsdavid/unsw-nb15`, all four part files md5-identical to Zenodo's published values) and given a first run that **fails the gate** (AUROC 0.5195, KRR 0.1495, FAR 0.809 vs required KRR<0.10, FAR≤0.01399). DNN-EdgeIIoT dropped. Remaining: get the un-uploaded files from Naman, write `test_open_set_metrics.py`, decide UNSW's designed protocol (34 features + dedupe) vs the as-run one (194 one-hot features).

---

## Phase 0 — Handoff ingestion (do first, in this order)

1. **Clone:** `git clone https://github.com/IamNamanSingh/ProtoIDS.git && cd ProtoIDS && git checkout protoids-x24-handoff`
2. **Read the five state documents** listed above — they carry the complete task inventory, verdicts, and constraints.
3. **Verify local state matches `EXPERIMENT_STATUS.md`:** `git status`, `git log --oneline -5`, branch `protoids-x24-handoff` is the published handoff branch (local `protoids-next` at `a1711f9` was NOT pushed because remote `origin/protoids-next` was force-updated to `1b2c62e` with X-IIoTID blocked material — see `COLLABORATOR_HANDOFF.md` Section 6).
4. **Set up environment** per `REPRODUCIBILITY.md`: `.venv_repro` (Python 3.12.x), `pip install -r requirements.txt`. Note system `python3` (msys64) lacks pandas — use `.venv_repro/Scripts/python.exe` on Windows.
5. **Run the safe synthetic suites** (CPU-safe, quick, no real datasets):
   ```bash
   python -m pytest src/protoids/test_open_set_metrics.py -q
   python -m pytest src/protoids/test_training_reliability.py -q
   python -m pytest tests/dnn_edgeiiot/ -q   # 79 tests
   ```
   Expect all green (96+ tests across suites). If anything red, stop and investigate before touching anything else.
6. **Do not commit credentials, datasets, raw PCAP, or large artifacts** — `.gitignore` covers `.venv*/`, `datasets/`, `experiments/reproducibility_2026_12_05/`, `experiments/processed/`, `*.zip`, `*.csv`.

---

## Phase 1 — Environment hygiene (unblocked, no approval needed)

- Confirm virtualenv works and all three synthetic suites pass green.
- Review `.gitignore` and confirm no secret/large-file patterns sneak in (`git status --porcelain` after venv creation should show nothing tracked).
- Read `COLLABORATOR_HANDOFF.md` section 7 (approval boundary) — real training, threshold calibration, test evaluation, prototype init, and source/config changes all require explicit user direction.
- Note disk headroom: ~0.6 GB above a 30 GB floor after venv install — no large downloads feasible without cleanup; plan accordingly before any dataset work.

---

## Phase 2 — Dataset permission resolution (REQUIRED before any dataset work)

This phase is **gated**: no partitions, training, inference, calibration, prototype initialization, test evaluation, or dataset cleanup until the conditions below are met AND explicit user approval is given.

| Dataset | Verdict (X22) | Condition to unblock |
|---|---|---|
| X-IIoTID | **BLOCKED** | Obtain and record explicit license from author repo (`Alhawawreh/X-IIoTID`) or publisher; Kaggle license unknown; CloudStor author link unreachable (HTTP 000). Do not treat file readability as clearance. |
| UNSW-NB15 | Cleared with limitations | Re-download from authoritative UNSW SharePoint; capture source URL + license; confirm local Kaggle-mirror files match authoritative release byte-for-byte before non-read-only use. |
| CICIoT2023 | READY (frozen baseline) | Untouched; Task 5 results locked; not part of X23 unless separately approved. |

Deliverable of Phase 2: an updated `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` reflecting whatever permission outcome occurs. Until then, dataset work stays stopped.

---

## Phase 3 — Experiments (only after Phase 2 + explicit approval)

If cleared, work through the documented protocol specs under `experiments/protoids_task6g_x{20,21,22}_*/`:

- **UNSW-NB15** (34 features): known classes Normal/Generic/Exploits/Fuzzers/Reconnaissance/Analysis/Backdoor/Shellcode; unknown = DoS withheld; overlap + all-DoS removed + dedupe → 118,473 known-only train rows; predefined test locked; stratified val; frozen threshold from known-val 90th-percentile min-distance; val gate **KRR < 0.100000 AND FAR ≤ frozen 0.0139884**; stop-before-test rule (no model/threshold/prototype selection on test).
- **X-IIoTID** (54 features): known class2 = Normal/RDOS/Reconnaissance/Lateral_movement/Exfiltration/Tampering/C&C/Exploitation; unknown = Weaponization test-only; predictor-vector co-location + fixed seed + 70/15/15 group-weighted split; fit on known-train only; locked test once.
- Guardrails from Task 5G apply: acceptance bar, pre-registered stop conditions, stop before test set.

If UNSW stays uncleared or X-IIoTID stays blocked, Phase 3 cannot run — that is the expected, correct state; document honestly rather than forcing numbers.

---

## Phase 4 — Reporting & consolidation

If experiments run:
- Write per-task reports under `reports/` following the Task 5/6 conventions (status, deliverables, metrics, stop condition, guardrails met).
- Consolidate validation/gate results; never present DNN-EdgeIIoT (class collapse observed, no threshold calibration/test eval) as a successful second benchmark — keep it labeled diagnostic.

If experiments do not run (X23 never approved):
- Finalize the capstone report from existing Task 5 evidence: consolidated report, ledger CSV, provenance JSON, figures, executive summary (Task 5O pattern already demonstrated).

---

## Phase 5 — Publication hygiene (ongoing)

- Commit in small logical units; inspect `git diff --cached` before each commit.
- Never force-push `protoids-x24-handoff`; preserve remote history and historical artifacts.
- Before any push: re-run secret scan, confirm no datasets/raw PCAP/large artifacts staged, confirm branch is `protoids-x24-handoff`.
- Ask before running long CPU training or starting new task domains.

---

## Appendix A — DNN-EdgeIIoT debugging (read before touching the DNN line)

Detailed guidance: `DNN_EDGEIIOT_DEBUGGING_GUIDE.md` (repository root) and `experiments/dnn_edgeiiot_collaborator_handoff/LIMITATIONS_AND_KNOWN_FAILURES.md`.

The DNN-EdgeIIoT line is not part of X23. It is a synthetic-tested diagnostic implementation (Task 6F verdict IMPLEMENTATION PASS; 79/79 synthetic tests under `.venv_repro`) stopped before any real training, inference, calibration, or test evaluation. Validation diagnostics showed four known classes at zero F1 and 24/36 dead prototypes; root cause is a degenerated upstream feature pipeline (two constant features; three classes all-constant in train and validation).

Do NOT:
- run real-dataset training or inference through `src/protoids/dnn_edgeiiot/`
- fit KMeans/prototypes on real embeddings
- calibrate a decision threshold
- evaluate on any test set
- touch X-IIoTID (BLOCKED license)

DO:
- re-run the three safe suites — 79 DNN-EdgeIIoT + open-set metrics + training reliability — all CPU-safe
- inspect the read-only diagnostic artifacts under `experiments/dnn_edgeiiot_task6g_known_validation_diagnostics/` and `experiments/dnn_edgeiiot_task6g_root_cause/`
- only with explicit user approval: investigate feature-pipeline repair first (Task 6C/6D/6E array construction), then prototype allocation and movement control, then a small `known_train`/`known_val`-only run; test set stays closed until separately approved

---

## Key references

- `EXPERIMENT_STATUS.md` — complete task inventory, stopping points, X22 clearance matrix
- `COLLABORATOR_HANDOFF.md` — source code map, what not to commit, git workflow, open issues
- `DATASET_PROVENANCE_AND_LICENSE_STATUS.md` — per-dataset license conditions (Phase 2 input)
- `REPRODUCIBILITY.md` — environment + safe test commands
- `reports/github_collaborator_handoff_publication_audit.md` — this publication's audit trail
- `experiments/protoids_task6g_x22_final_dataset_clearance/output_hashes.json` — X22 manifest
