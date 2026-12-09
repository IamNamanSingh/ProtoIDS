# STATUS — Where ProtoIDS stands

> Companion to `docs/RESULTS.md` (numbers) and `docs/WORKLOG.md` (history).
> **`protoids-handoff-docs` deliberately left separate** — see
> "Branches" below. Do not merge it without a decision.

## Pipeline

- **CICIoT2023** — primary, frozen (Task 5). Test set locked and consumed.
  Do not re-run or modify.
- **DNN-EdgeIIoT / Edge-IIoTset** — **dropped**. ~70% and class collapse /
  hallucinated classes; Naman never uploaded it. Do not present as a benchmark.
- **X-IIoTID** — active dataset. See license caveat below.
- **UNSW-NB15** — cleared with limitations (Naman's X22), not yet started.

## X-IIoTID license — unresolved, decision needed

Naman's X22 audit marks X-IIoTID **BLOCKED**: Kaggle license unknown, author
repo has no LICENSE, CloudStor link dead. We downloaded it anyway
(sha256 `7b929005…ffd98a0`, 820,834 × 68) and trained on it.

His designed protocol also differs from ours: 54 predictors, `Weaponization`
withheld at class2 level, group-weighted split — vs our 52 features, class1
target, 3 withheld classes (s1) / disjoint set (s2) / 3 whole families (fam).

**Decision needed before any further non-read-only use or publication:**
either obtain a license from the author/publisher, or document the risk
acceptance explicitly. The data is already in use; this must not be silent.

## Branches

| branch | tip | content |
|---|---|---|
| `main` | this work | X-IIoTID pipeline, multiseed/ablation/noise harnesses, Colab SSH tooling, Task 5D.2 reliability port |
| `protoids-next` | same as `main` | mirror of `main` (this line) |
| `protoids-handoff-docs` | `a1711f9` | **Naman's line — leave separate.** 6 handoff docs + Task 5D.2 source (already ported to `main` as `8132405`). References code not in git: `src/protoids/dnn_edgeiiot/`, both test files, X-series deliverables |
| `protoids-edgeiiot` | `97f4821` | untouched |
| `protoids-merge` | `86901a5` | untouched |
| `archive/protoids-next-e6cadb3` | `e6cadb3` | Ashvin's pre-rewrite line, preserved |

To merge `protoids-handoff-docs` into `main` later: take its 6 docs (updated
for our findings), and reconcile `training.py`/`train_protoids.py` — note our
port (`8132405`) already fixes two bugs in his version (swapped fp/fn counts
in the open-set metrics; missing checkpoint-dir creation).

## Remotes

| name | repo | use |
|---|---|---|
| `upstream` | `IamNamanSingh/ProtoIDS` (HTTPS) | push target — Ashvin is a collaborator |
| `backup` | `b4ldw1nN/ProtoIDS` via `gh-b4ldw1nN` host alias | **read-only mirror. Never push.** (b4ldw1nN is a backup account.) |

gh active account must be `ashvin-to` for pushes (`gh auth switch --user
ashvin-to`). If it resolves to `b4ldw1nN`, pushes to upstream return 403.

## Environment

- `.venv` (Python 3.12.11, torch 2.14.0+cu130) — rebuilt when this checkout
  moved machines; `uv sync --python 3.12 --link-mode=copy` if it breaks.
  Note: interrupted `uv sync` leaves files staged in `.tmp*` subdirs inside
  site-packages; move them into place rather than reinstalling.
- Colab: `google-colab-cli` 0.8.1 via uv tool. `ssh colab-t4` works
  (dedicated passphrase-less key `~/.ssh/id_ed25519_colab`, ProxyCommand in
  `~/.ssh/config`). SSH auto-creates a **CPU** runtime — always
  `colab new --gpu T4` explicitly and verify with torch.
- Colab free tier reaps VMs when compute units run out (balance reads 0.00).
  Mirror results locally immediately; never keep the only copy on the VM.

## Standing rules (do not violate)

1. **No inline code comments** in new code. Rationale goes in docs.
2. **Commit only on major milestones** (record accuracy) or task completion.
   Routine sweep progress stays uncommitted.
3. **No cross-dataset transfer** (train CICIoT → test X-IIoTID etc.) — feature
   spaces are incompatible (41/39/52 cols), results would be uninterpretable.
4. **Multi-seed or it didn't happen.** Single-run gaps < ~0.10 AUROC are noise.
5. `b4ldw1nN` is backup-only: treat as read-only.

## Open items

- [ ] X-IIoTID license decision (see above)
- [ ] Merge `protoids-handoff-docs` docs (updated), stop keeping 3 lines
- [ ] Apply ablation finding: simplified encoder (no dropout/BN/fc2) at 25
      epochs — validate at 6 seeds across all 3 protocols before adopting
- [ ] `test_open_set_metrics.py` still missing (referenced by Naman's docs)
- [ ] UNSW-NB15: authoritative re-download (SharePoint 403) + byte-identity
      check before any use
- [ ] Colab results already mirrored to `colab/` — keep that habit
