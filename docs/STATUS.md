# STATUS — Where ProtoIDS stands

> Companion to `docs/RESULTS.md` (numbers) and `docs/WORKLOG.md` (history).
> Branches consolidated Dec 2026 — see "Branches" below.

## Pipeline

- **CICIoT2023** — primary, frozen (Task 5). Test set locked and consumed.
  Do not re-run or modify.
- **DNN-EdgeIIoT / Edge-IIoTset** — **dropped**. ~70% and class collapse /
  hallucinated classes. Implementation + 79 tests now in git (merged from
  `protoids-x24-handoff`) but kept for the record only. Do not present as a benchmark.
- **X-IIoTID** — active dataset. See license decision below.
- **UNSW-NB15** — downloaded (Kaggle `mrwellsdavid/unsw-nb15`, 4 part files
  md5-verified vs Zenodo), loader built, two runs done: ours AUROC 0.5195;
  designed-protocol (deduped) AUROC **0.81–0.83** — the first was largely a
  feature/protocol artefact. Still fails Naman's gate (FAR 0.44–0.58 ≫ 0.01399).

## X-IIoTID license — decision taken (Ashvin, Dec 2026)

Naman's X22 audit marks X-IIoTID **BLOCKED**: Kaggle license unknown, author
repo has no LICENSE, CloudStor link dead. The authors' own IEEE DataPort
record (DOI 10.21227/mpb6-py55) lists the licence as Creative Commons
Attribution, but the download sits behind a subscription.

**Decision (Ashvin): reject that verdict.** The dataset is publicly
downloadable from Kaggle (`munaalhawawreh/xiiotid-iiot-intrusion-dataset`,
355,308,902 bytes, sha256 `7b929005…ffd98a0`, 820,834 × 68) — treat it like
any other open Kaggle dataset: train, publish results, cite the authors.
No permission will be sought. This overrides the X22 BLOCKED verdict for our
work; Naman's branch keeps his own position.

His designed protocol also differs from ours: 54 predictors, `Weaponization`
withheld at class2 level, group-weighted split — vs our 52 features, class1
target, 3 withheld classes (s1) / disjoint set (s2) / 3 whole families (fam).
We keep our protocol; the difference is documented in `docs/WORKLOG.md`.

## Branches

| branch | tip | content |
|---|---|---|
| `main` | this work | X-IIoTID pipeline, multiseed/ablation/noise harnesses, Colab SSH tooling, Task 5D.2 reliability port |
| `protoids-next` | same as `main` | mirror of `main` (this line) |
| `protoids-handoff-docs` | merged | Naman's handoff line. Merged into `main`; his 6 docs now carry addendums recording the X-IIoTID override and current state. |
| `protoids-x24-handoff` | merged | Naman's Dec 9 branch: DNN-EdgeIIoT impl + 79 tests, X-series records, debugging guide. Merged into `main` — the previously missing files now exist in git. |
| `protoids-edgeiiot` | `97f4821` | untouched |
| `protoids-merge` | `86901a5` | untouched |
| `archive/protoids-next-e6cadb3` | `e6cadb3` | Ashvin's pre-rewrite line, preserved |

`protoids-handoff-docs` and `protoids-x24-handoff` were merged into `main`
(Dec 2026): his 6 docs carry addendums, our port (`8132405`) fixes two bugs in
his 5D.2 version (swapped fp/fn counts in the open-set metrics; missing
checkpoint-dir creation). `experiment_log.json` was union-merged (20 entries,
no ID overlap).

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

- [x] X-IIoTID license decision — taken: use the public Kaggle release, no permission sought (see above)
- [x] Merge `protoids-handoff-docs` + `protoids-x24-handoff` into `main` (one line; experiment_log.json union-merged, 20 entries, no ID overlap)
- [x] Simplified encoder (no dropout/BN/fc2) validated: P3 beats P0 paired on
      AUROC/AUPR/unknown-F1 at 25ep (18 pairs) and 50ep (9 pairs); applied to
      `encoder.py`. K re-validated on P3 (108 cells): **all configs paired-
      indistinguishable** — frozen choice K=3/dim32/25ep.
- [x] `test_open_set_metrics.py` rewritten (12/12 with reliability suite); DNN-EdgeIIoT suite present and 79/79 green
- [x] UNSW-NB15 downloaded from Kaggle; all 4 part files md5-match Zenodo's
      published values (byte-identity confirmed by hash, not by SharePoint,
      which returned 403). Note the partition filenames in that archive are
      swapped vs row counts (training-set file holds 82,332 rows) — loader
      uses files by content.
- [x] UNSW designed-protocol run done: AUROC 0.52 → 0.81–0.83 with deduped
      split (protocol artefact confirmed); still fails the gate, known acc drops
- [ ] Colab results already mirrored to `colab/` — keep that habit
