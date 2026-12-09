# Task 6G-X11 — External Independent Attack-Capture Discovery and Compatibility Audit

**Task:** 6G-X11 (public web research and data-provenance audit only; discovery, documentation, and compatibility assessment)
**Directory:** `experiments/dnn_edgeiiot_task6g_external_capture_discovery/`
**Report:** `reports/task6g_external_independent_attack_capture_discovery_report.md`
**Date:** 2026-12-07
**Status:** STOP after Task 6G-X11. No acquisition, no Stage 3, no model training, no other task automatically.

---

## 1. Executive summary

**Overall verdict: PARTIAL CANDIDATE FOUND.**

Suitable leads exist among public PCAP-available malware-traffic collections, but **no single candidate fully satisfies all requirements simultaneously**: documented Ransomware OR Backdoor PCAP captures + defensible per-class labels + verified independent provenance + confirmed access with integrity.

| Question | Answer |
|---|---|
| Credible independent Ransomware datasets (fully verified) | **0** |
| Credible independent Backdoor datasets (fully verified) | **0** |
| Candidates documented | 7 |
| Candidates ranked | 5 |
| Candidates excluded (not ranked) | 2 |

The strongest **reachable lead** is **malware-traffic-analysis.net** (Brad Duncan's pcap training archive, 2013–2026), which may contain ransomware PCAP captures, but it is an ad-hoc archive rather than a formal labeled dataset — labels, capture count, labeling scheme, license, and integrity are undocumented (classified I3/UNKNOWN).

The strongest **fully-documented PCAP collections** (**IoT-23**, **CTU-13**, **913 Malicious PCAPs**) are independent (I2) and PCAP-available but lack Ransomware/Backdoor per-class labels (compatibility LOW for the Ransomware/Backdoor validation objective; usable only as benign/background or botnet reference).

The dedicated **ransomware PCAP lead** (**unavarra.es**, University of Navarra) is unreachable (ECONNREFUSED on all attempted paths) and cannot be verified — documented as unreachable rather than assumed.

The dedicated **ransomware labeled set** (**Zenodo Ransomware Dataset 2024**, Air University, 11 families, CC BY 4.0, DOI 10.5281/zenodo.13890887) is **CSV-only, no PCAP** → INCOMPATIBLE with packet-level validation.

**Best candidate for a future independently approved acquisition task:** none cleanly qualifies today. Two leads require explicit user approval and further investigation before any acquisition: (a) re-check **unavarra.es** when reachable (it claims to be a ransomware PCAP repository); (b) survey **malware-traffic-analysis.net** ransomware PCAP captures manually to confirm labels/count/license/integrity. A positive verdict does **not** authorize downloads.

**Context from Tasks 6G-X8/X9/X10:** Ransomware-vs-Normal separability (max \|Cohen's d\| = 4.5308, exact-vector overlap 0.2558 vs the single Normal capture Heart_Rate.pcap, Set A 15/31 features passing all gates) is established against exactly one Normal capture and zero independent Ransomware/Backdoor captures (X10 verdict: FEASIBLE WITH LIMITATIONS). External independent captures are the key missing evidence for cross-capture generalization.

---

## 2. Preflight and preservation verification

All preflight checks (read-only) completed; repository state and source integrity consistent.

| Check | Result |
|---|---|
| Repository root | `C:\Users\LENOVO\Desktop\workspace\Capstone Project` |
| Git branch | `protoids-next` |
| Git status | No new commit; two pre-existing unstaged source modifications (`src/protoids/train_protoids.py`, `src/protoids/training.py`) — **pre-existing, not from X11**; X11 wrote only to its own audit directory + this report |
| Prior X8 report read | `reports/task6g_pcap_stage1_source_access_audit.md` |
| Prior X9 report read | `reports/task6g_pcap_stage2_feature_engineering_report.md` |
| Prior X9 closure read | `reports/task6g_x9_closure_audit.md` |
| Prior X10 report read | `reports/task6g_independent_capture_feasibility_report.md` |
| X10 capture inventory & provenance read | `experiments/dnn_edgeiiot_task6g_independent_capture_audit/capture_inventory.csv`, `source_provenance_matrix.csv` |
| Six X8 source files + manifest verified | 6/6 SHA-256 + sizes match (verified in X9 closure audit) |
| Consolidated CSV SHA-256 | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — MATCHES |
| Lingering processes 457 & 316 | Still present; neither terminated, suspended, or modified; neither belongs to X11 |
| Write targets confined | X11 wrote only to `experiments/dnn_edgeiiot_task6g_external_capture_discovery/` and `reports/task6g_external_independent_attack_capture_discovery_report.md` |
| Existing artifacts modified | None |

**State is consistent. Proceeding.**

---

## 3. Search methodology and sources

**Method:** Public web search only, across 11 executed queries covering ransomware PCAP datasets, backdoor PCAP datasets, IoT-23/Stratosphere, CTU-13, malware-traffic-analysis.net, and UNB CIC datasets. Inspected public documentation, papers, dataset descriptions, schemas, and published file inventories. Candidate sources prioritized: academic research datasets, institutional repositories, Zenodo, IEEE DataPort, university cybersecurity labs, public PCAP repositories.

**Boundaries respected:** No downloads of any dataset/PCAP/CSV/archive/sample. No authentication to any platform. No Kaggle credentials or IEEE DataPort credentials used (the pre-existing `~/.kaggle/kaggle.json` was never read). No X-IIoTID access. No modification of any existing artifact. No packet extraction or feature engineering. No training/inference/calibration/test evaluation.

**Sources inspected (original dataset pages and papers cited, not only secondary summaries):**
- [Zenodo Ransomware Dataset 2024 (record 13890887)](https://zenodo.org/records/13890887) (DOI 10.5281/zenodo.13890887)
- [unavarra.es Ransomware PCAP repository](http://dataset.tlm.unavarra.es/ransomware/) — UNREACHABLE (ECONNREFUSED)
- [unavarra.es papers page](http://dataset.tlm.unavarra.es/ransomware/papers.html) — UNREACHABLE
- [unavarra.es bigMLdataset page](http://dataset.tlm.unavarra.es/ransomware/bigMLdataset.html) — UNREACHABLE
- [UNB CIC datasets index](https://www.unb.ca/cic/datasets/index.html) — no ransomware-focused dataset listed
- [IoT-23 Dataset (Stratosphere Laboratory / CTU University)](https://www.stratosphereips.org/datasets-iot23) (DOI 10.5281/zenodo.4743746)
- [CTU-13 Dataset (Stratosphere Laboratory / CTU University)](https://www.stratosphereips.org/datasets-ctu13/) (paper DOI 10.1016/j.cose.2014.05.011)
- [913 Malicious Network Traffic PCAPs (University of Portsmouth, IEEE DataPort)](https://ieee-dataport.org/open-access/913-malicious-network-traffic-pcaps-and-binary-visualisation-images-dataset) (DOI 10.21227/pda3-zy88)
- [malware-traffic-analysis.net (Brad Duncan pcap archive)](https://www.malware-traffic-analysis.net/)
- [brett-fitz/malware-pcap (GitHub)](https://github.com/brett-fitz/malware-pcap)

---

## 4. Candidate dataset inventory

Seven candidates documented in full in `candidate_dataset_inventory.csv`. Summary:

| # | Candidate | Institution | Year | PCAP? | Ransomware labels? | Backdoor labels? |
|---|---|---|---|---|---|---|
| 1 | Zenodo Ransomware Dataset 2024 | Air University | 2024 | **No (CSV only)** | Yes (11 families) | No |
| 2 | IoT-23 Dataset | Stratosphere Laboratory / CTU University | 2020 | **Yes** (~21 GB) | No | No |
| 3 | CTU-13 Dataset | CTU University / Stratosphere Laboratory | 2011/2014 | Yes (botnet-only; complete pcap restricted) | No | No |
| 4 | 913 Malicious Network Traffic PCAPs | University of Portsmouth | 2021 | Yes (56.72 MB bundle) | No (binary only) | No (binary only) |
| 5 | malware-traffic-analysis.net | Brad Duncan (independent archive) | 2013–2026 | PCAPs referenced | Undocumented | Undocumented |
| 6 | unavarra.es Ransomware PCAP repository | University of Navarra (claimed) | Unknown | Claimed, unreachable | Claimed, unreachable | Claimed, unreachable |
| 7 | brett-fitz/malware-pcap | Independent (GitHub) | Unknown | Unconfirmed (empty dirs reported) | No | No |

Key observation: **no candidate pairs PCAP availability with documented Ransomware/Backdoor per-class labels.** The dedicated ransomware-labeled set (Zenodo) lacks PCAP; the dedicated ransomware-PCAP claim (unavarra) is unreachable; the PCAP-available collections (IoT-23, CTU-13, 913) lack ransomware/backdoor labels.

---

## 5. Independence classifications

Scale: I1 strong / I2 likely / I3 uncertain / I4 not independent. Full detail in `independence_classification.csv`.

| Candidate | Classification | Basis |
|---|---|---|
| Zenodo Ransomware Dataset 2024 | I2 | Separate institution (Air University), publication (Oct 2024), DOI; provenance incomplete (collection environment, label methodology unspecified) |
| IoT-23 Dataset | I2 | Separate institution (Stratosphere/CTU), collection (2020), DOI; documentation relatively complete |
| CTU-13 Dataset | I2 | Separate institution (CTU/Stratosphere), capture (2011), paper (2014); some details image-only |
| 913 Malicious Network Traffic PCAPs | I2 | Separate institution (Univ. of Portsmouth), collection (2021), DOI |
| malware-traffic-analysis.net | I3 | Separate operator/archive (2013–2026) suggests independence, but no formal documentation; cannot establish confidently |
| unavarra.es Ransomware PCAP repository | UNKNOWN | Host unreachable; provenance cannot be verified (not assumed independent or not) |
| brett-fitz/malware-pcap | I3 | Independent GitHub operator, but no publication/capture-level provenance; cannot establish confidently |

**No mirror/repackaged copy of Edge-IIoTset was identified.** Different filename/website/title was not treated as independence (per task rule).

---

## 6. PCAP compatibility analysis

Scale: HIGH / MEDIUM / LOW / INCOMPATIBLE / UNKNOWN. Compared against X9 requirements (packet lengths, timestamps/direction, TCP flags, bidirectional flows, 30 s idle timeout, Set A feature computability, label-to-flow association, no identifier features). Full detail in `pcap_compatibility_matrix.csv`.

| Candidate | PCAP? | Labels → flows? | X9 Set A computable? | Compatibility | Rationale |
|---|---|---|---|---|---|
| Zenodo Ransomware Dataset 2024 | No (CSV only) | N/A | No | **INCOMPATIBLE** | No packet-level information |
| IoT-23 Dataset | Yes | Yes (Zeek conn.log.labeled) | Yes in principle | **MEDIUM** | PCAPs available but no Ransomware/Backdoor labels |
| CTU-13 Dataset | Yes (botnet-only) | Yes (bidi NetFlows) | Yes in principle | **LOW** | No explicit Ransomware/Backdoor labels; complete pcap restricted |
| 913 Malicious PCAPs | Yes | Binary only | No in practice | **LOW** | Binary normal/malicious only; per-class specifics undocumented |
| malware-traffic-analysis.net | PCAPs referenced | Undocumented | Undocumented | **UNKNOWN** | Public excerpt lacks documentation |
| unavarra.es | UNKNOWN | UNKNOWN | UNKNOWN | **UNKNOWN** | Host unreachable |
| brett-fitz/malware-pcap | Unconfirmed | Undocumented | Undocumented | **LOW** | PCAP downloadability unconfirmed; no ransomware/backdoor labels |

**None achieves HIGH compatibility** for the Ransomware/Backdoor validation objective because none combines PCAP availability with verified Ransomware/Backdoor per-class labels.

---

## 7. License and access assessment

Full detail in `license_and_access_matrix.csv`.

| Candidate | License | Access restrictions | Checksums | Suitable? | Main constraint |
|---|---|---|---|---|---|
| Zenodo Ransomware Dataset 2024 | CC BY 4.0 | Open | md5 (CSV) | Partially | No PCAP |
| IoT-23 Dataset | Not specified | Public links | None | Partially | License unspecified; no ransomware/backdoor labels |
| CTU-13 Dataset | Not stated | Complete pcap restricted (privacy) | None | Partially | Complete pcap restricted; no ransomware/backdoor labels |
| 913 Malicious PCAPs | CC BY 4.0 | IEEE DataPort login required | None | Partially | IEEE login; binary labels only |
| malware-traffic-analysis.net | Not documented | Not documented | None | UNKNOWN | Undocumented |
| unavarra.es | Not documented (unreachable) | Not documented | None | UNKNOWN | Host unreachable |
| brett-fitz/malware-pcap | Not stated | Public; embedded malware artifacts warning | None | LOW | Security-tool flagging; no ransomware/backdoor labels |

No credentials were accessed or exposed (`~/.kaggle/kaggle.json` pre-existing, never read). No downloads performed. Public availability was not treated as permission to download or use data.

---

## 8. Ranked candidate recommendations

Top 5 (never padded; fewer reported because none is a fully-defensible candidate):

| Rank | Candidate | Why relevant | Independence evidence | Attack classes | PCAP available? | X9 Set A compatibility | License/access | Main limitation |
|---|---|---|---|---|---|---|---|---|
| 1 | malware-traffic-analysis.net | Reachable pcap malware-infection archive; ransomware infections documented by operator | I3 — separate operator/archive, no formal docs | Undocumented | Referenced, unconfirmed | UNKNOWN | Undocumented | Ad-hoc, not formal labeled dataset; no integrity |
| 2 | IoT-23 Dataset | Well-documented independent PCAP malware dataset, 23 scenarios | I2 — separate institution/2020/DOI | Botnets + 1 Trojan; no ransomware/backdoor | Yes (~21 GB) | MEDIUM | License unspecified; public | No ransomware/backdoor labels |
| 3 | CTU-13 Dataset | Independent labeled botnet PCAP dataset, 13 scenarios | I2 — separate institution/2011/paper | Botnets; C&C Channels; no ransomware/backdoor | Yes (botnet-only; complete restricted) | LOW | Not stated; privacy-restricted | No ransomware/backdoor labels; complete pcap unavailable |
| 4 | Zenodo Ransomware Dataset 2024 | Dedicated ransomware labels (11 families), CC BY 4.0, open | I2 — separate institution/2024/DOI | Ransomware (11); no backdoor | **No (CSV only)** | INCOMPATIBLE | CC BY 4.0; open | No PCAP — cannot validate packet-level features |
| 5 | 913 Malicious Network Traffic PCAPs | IEEE DataPort malicious PCAP collection, 913 PCAPs | I2 — separate institution/2021/DOI | Binary normal/malicious only | Yes (56.72 MB) | LOW | CC BY 4.0; IEEE login | Binary labels only; per-class specifics undocumented |

**Excluded, not ranked:**
- **unavarra.es Ransomware PCAP repository** — host unreachable (ECONNREFUSED on all paths); contents/labels/license unverifiable. Re-check if it returns online.
- **brett-fitz/malware-pcap** — infostealers/loaders only, no ransomware/backdoor labels, PCAP downloadability unconfirmed (empty directories).

**Best candidate for a future independently approved acquisition task:** None cleanly qualifies today. If a future acquisition is approved, the priority leads are: (a) re-check **unavarra.es** when reachable (it explicitly claims to be a ransomware PCAP repository at University of Navarra); (b) manually survey **malware-traffic-analysis.net** ransomware PCAP captures to confirm labels/count/license/integrity. Both require explicit user approval before any action.

---

## 9. Proposed external validation protocol

Designed but **not executed** (read-only design). Full detail in `external_validation_protocol.json`. Eleven steps:

1. **Freeze** Task 6G-X9 Set A feature definitions (31 features; 15 gate-passing as primary pool) before external evaluation; window-sensitive timing features conditional.
2. **Reproduce** the same bidirectional flow extraction logic (canonical 5-tuple key, first-seen-packet direction, 30 s idle timeout, 0.5 s burst gap, IP-only filtering) where compatible.
3. **Capture IDs separate from features** — capture/session IDs used for grouping/audit only; never model features; no leakage from dataset identity/collection conditions.
4. **Evaluate Ransomware vs Normal** on independent capture sessions with capture-level separation (no random flow-level splits); design/tuning captures excluded from validation.
5. **Backdoor as secondary** where a compatible independent Backdoor capture exists (none verified in this audit).
6. **Capture-level separation** — stratify by capture/session and device/sensor type; never pool flows across captures as independent replicates.
7. **Document label mapping and domain differences** — device, OS, protocol mix, capture duration, collection environment; no assumed label equivalence.
8. **Compare distributions and effect sizes** across datasets at capture granularity (Cohen's d, MI, exact-vector overlap; same three X9 gates).
9. **Report X9 feature usefulness** on external captures; assess per-capture stability (capture-conditioned ≠ robust).
10. **No threshold tuning on external captures** — no feature selection or threshold calibration on external test captures.
11. **Prevent identity leakage** — capture IDs for grouping only; capture-level resampling (bootstrap over captures, not flows) for CIs; never claim independence from flow counts.

**Stop conditions:** capture identity not established; license/provenance ambiguous; download/authentication required; dataset modification/extraction/training/inference/calibration/test access required; no detectable Ransomware/Backdoor per-class labels.

---

## 10. Risks, limitations, and unresolved questions

| Risk / question | Status |
|---|---|
| No candidate combines PCAP + Ransomware/Backdoor labels + verified access | RESOLVED (negative) — 0 fully verified |
| unavarra.es ransomware PCAP repository unreachable | UNRESOLVED — re-check if online |
| malware-traffic-analysis.net ransomware/backdoor labels undocumented | UNRESOLVED — requires manual survey if approved |
| IoT-23 license unspecified | UNRESOLVED |
| CTU-13 complete mixed-traffic pcap restricted (privacy) | RESOLVED (limitation) |
| Public availability ≠ permission to download/use | Documented constraint — no download without explicit approval |
| No published checksums on most sources | Integrity of any future download would be unverifiable against a reference |

Per task rules, uncertainty is marked UNKNOWN rather than assumed.

---

## 11. Deliverables and SHA-256 hashes

All 9 artifacts under `experiments/dnn_edgeiiot_task6g_external_capture_discovery/` (new files only; nothing existing modified). SHA-256 verified by re-computation:

| File | Role | SHA-256 |
|---|---|---|
| `candidate_dataset_inventory.csv` | 7-candidate inventory with full documentation | `4bc80f31ebbb4f6cb0647c7f76d0e59e00b312473225065d2f953c8b9e93e0f8` |
| `independence_classification.csv` | I1–I4 independence classification per candidate | `dbe8c39ce884e90fb49a1b9202593dc193e888bd8d9023c2db87aa5f83eed52a` |
| `pcap_compatibility_matrix.csv` | PCAP compatibility vs X9 requirements per candidate | `9085782b3d54ec0a4f126408e899bc345ec967a1eb8b9d3f4fca2c548d16a53e` |
| `license_and_access_matrix.csv` | License, access, checksums, suitability per candidate | `49eaf064b82c05e7f29c6c7380e9af16d3897964943707970bf85dc2067c76fe` |
| `ranked_candidate_assessment.json` | Verdict, ranking, top-5 assessment, exclusions | `704bba25c0e3dbcc8d519dff236958fd1cd036941f6a8d1a52ab56d812ca91cc` |
| `external_validation_protocol.json` | 11-step design-only external validation protocol | `b62dbc683d95aba77395bc987d2abaff77680260344883628cf22b87e2452e2c` |
| `search_provenance.json` | Search queries, sources inspected, credential handling | `fae4aa10b446d3eb0cd9349944d94aeee1c2f98af7bba49ff4853cd7d0fc07bc` |
| `analysis_metadata.json` | Inputs, decisions, limitations, prohibited ops | `1c9a93788f4129713867ff132e0b4348a5147fc8459d727255569a3cf0925ccb` |
| `output_hashes.json` | SHA-256 manifest of the 8 deliverables above | (self-referential manifest) |

See `analysis_metadata.json` for full input integrity (consolidated CSV `1d3ef6c7…` matches; processes 457/316 present & unmodified; no new git commit).

Input integrity confirmed: consolidated CSV hash matches; prior X8/X9/X10 artifacts read-only; no existing artifact modified by X11.

---

## 12. Explicit confirmation — no downloads and no prohibited operations

Confirmed that **none** of the following occurred in Task 6G-X11:

- No download of any dataset, archive, PCAP, CSV, or external file (public research only).
- No authentication to websites or dataset platforms.
- No use of Kaggle credentials or IEEE DataPort credentials (`~/.kaggle/kaggle.json` pre-existing, never read/handled).
- No access to X-IIoTID.
- No modification of existing datasets, scripts, source code, or previous experiment artifacts (Task 5*/6A-6G, X7-X10 all untouched).
- No packet extraction or feature engineering.
- No model training, prototype initialization, inference, threshold calibration, or test-data evaluation.
- No Stage 3 or another task started automatically.
- No credentials, tokens, cookies, or private configuration exposed or accessed.
- No assumption that public availability implies permission to download or use data.

**Task 6G-X11 complete. STOP — await explicit user approval before any acquisition or experiment.**
