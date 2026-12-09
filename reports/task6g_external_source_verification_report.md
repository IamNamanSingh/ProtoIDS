# Task 6G-X12 — External Ransomware PCAP Source Verification Report

**Project:** DNN-EdgeIIoT (ProtoIDS) — Task 6G stage X12  
**Author:** Claude Code (Claude Opus 4.8), user-authorized bounded read-only public research  
**Date:** 2026-12-07  
**Status:** COMPLETE — STOPPED awaiting further instructions  
**Location of deliverables:** `experiments/dnn_edgeiiot_task6g_external_source_verification/`  
**Related reports:** `reports/task6g_external_independent_attack_capture_discovery_report.md` (X11), `reports/task6g_independent_capture_feasibility_report.md` (X10)

---

## 1 Executive summary

Task 6G-X12 performed a focused, read-only, public-research verification of two external Ransomware PCAP sources identified in Task 6G-X11:

| Source | Classification | PCAP compatibility | Verdict |
|---|---|---|---|
| **Source A** — Universidad Pública de Navarra "Open Repository for the Evaluation of Ransomware Detection Tools" (IEEE DataPort mirror, DOI 10.21227/qnyn-q136) | I2 — likely independent | LOW | **CONDITIONAL CANDIDATE** |
| **Source B** — malware-traffic-analysis.net | I3 — uncertain | INCOMPATIBLE | **NO DEFENSIBLE SOURCE** |

**Neither source is currently a verified acquisition candidate.** Source A is the only source with credible independent institutional provenance, documented ransomware samples (70+), PCAP-style traffic traces referenced, and a clear CC BY 4.0 license — but it is conditional because (1) raw `.pcap` downloadability is unconfirmed (enumerated files are `.txt` summaries and very large directory zips), (2) labels exist only at sample/directory level, not per-packet or per-flow, (3) all samples were executed on ONE machine (capture-specific confounding), (4) IEEE DataPort login is required to download, (5) no checksums are published, and (6) individual files reach up to ~412 GB. Source B is reachable but documents NO ransomware PCAP captures, no labels, and no capture environment on its public index pages.

**Recommendation:** Do not request acquisition of either source today. No download, authentication, or access-restriction bypass was performed or is authorized. Any future work on Source A requires explicit user approval plus further verification of raw `.pcap` availability, per-flow label association, and single-machine confounding.

---

## 2 Objective and scope

Central question (from X11/X12): can either source provide reproducible, independently collected Ransomware PCAP captures with sufficient provenance, labels, and licensing clarity to validate the frozen X9 feature candidates?

Frozen X9 Set A context: 31 PCAP-only conservative behavioral features; 15 pass all three gates vs `heart_rate_normal` (|Cohen's d| > 0.5, MI > 0.01 bits, exact-vector overlap < 90%); max |d| = 4.5308 (`syn_rate`); overlap 0.2558. Required packet-level information: packet lengths, timestamps/IAT, direction, TCP flags, bidirectional flow construction (canonical 5-tuple key, 30 s idle timeout, 0.5 s burst gap).

**In scope (read-only):** public web pages (landing pages, dataset listings, file inventories, abstracts, methodology sections), search results, direct host reachability checks, evidence documentation.

**Out of scope:** no download of any PCAP/archive/CSV/malware file; no authentication or registration to any service; no bypass of access restrictions/CAPTCHAs/paywalls/blocked pages; no use of Kaggle or IEEE credentials; no access to X-IIoTID; no malware execution/emulation; no packet extraction or feature engineering; no training/inference/threshold calibration/test evaluation; no modification of existing artifacts; no git commits.

---

## 3 Methodology and tooling

- Direct HTTP reachability checks of the authoritative host `dataset.tlm.unavarra.es` (all paths ECONNREFUSED) and of the IEEE DataPort mirror.
- Direct fetch of malware-traffic-analysis.net landing page, `training-exercises.html`, and `tutorials.html`.
- Site-restricted web search for `site:malware-traffic-analysis.net ransomware pcap` (no results).
- Cross-referencing of all claims against source pages and the X11 artifacts; every claim tagged as "Verified fact", "Author claim", "Inference", or "Search result".

Independence scale: I1 strong / I2 likely / I3 uncertain / I4 not independent.  
Compatibility scale: HIGH / MEDIUM / LOW / INCOMPATIBLE / UNKNOWN.

---

## 4 Source A — Universidad Pública de Navarra ransomware repository

### Identity
- **Title:** "Open Repository for the Evaluation of Ransomware Detection Tools"
- **Institution:** Universidad Pública de Navarra (Public University of Navarre), Spain
- **Authors:** Eduardo Berrueta, Daniel Morató, Eduardo Magaña, Mikel Izal
- **Publication:** IEEE Access, 2020
- **DOI:** 10.21227/qnyn-q136
- **Original URL:** `http://dataset.tlm.unavarra.es/ransomware/` (HTTP direct)
- **Reachable mirror:** IEEE DataPort open-access dataset page

### Reachability
- Direct institutional host: **UNREACHABLE** — `connect ECONNREFUSED 130.206.158.152:443` across `/ransomware/`, `/papers.html`, `/bigMLdataset.html`.
- IEEE DataPort mirror: **REACHABLE** — full dataset listing, file inventory, abstract, metadata obtained.
- Institutional observatorio page: transient `ECONNRESET`; not re-attempted.

### Repository status
Maintained / published (2020 IEEE DataPort open-access dataset; associated IEEE Access paper). Not archived or withdrawn. Direct host down; mirror is authoritative.

### Ransomware labels
- **Documented:** directories named by ransomware strain; "more than 70 samples of ransomware, from different families, dating since 2015" (author claim).
- **Label level:** sample/directory level — NOT per-packet and NOT per-flow as required by X9 Set A.
- **Families named:** not enumerated in public listing; an author's directory name is an author claim, not independently verified identification.

### Capture sessions
- No independent session count given. Scenarios documented: original 5GB directory (versions 1–10), 10GB directory, NAT scenario, Windows 10 scenario, network-speed sweep. All on one machine; directory versions may be variants, not verifiably independent sessions.

### Collection environment and methodology
- Samples sourced from hybrid-analysis.com and malware-traffic-analysis.com (2015 onward).
- One execution machine; traffic via probe mirroring; I/O operations captured by probe; network shared directory encrypted by ransomware.
- Abstract: "It contains the network traffic (DNS and TCP) and the Input/Output (I/O) operations generated by the malware while encrypting a network shared directory."
- Caveat: no text files for some samples (e.g., W10) because traffic is encrypted under SMBv3.

### PCAP availability
- DataPort format field: `.TXT .pcap`.
- Enumerated downloadable entries: per-sample `.txt` files (e.g., `dnsInfo.txt`, `TCPconnInfo.txt`), `README.pdf`, `repositoryStructure.txt`, and directory zips up to ~412 GB (5GB directory variants, 10GB, NAT, W10, text-files bundle). **No standalone `.pcap` filename confirmed.** Raw `.pcap` downloadability remains unclear — do not assume.

### License and access
- **License:** Creative Commons Attribution (CC BY 4.0) — academic use permitted with attribution.
- **Access:** IEEE DataPort login required ("Open Access data files are available to all users upon login"; IEEE membership not required); AWS cloud access recommended.
- **Checksums:** none published.
- **Download verification:** not performed (would require login and files are very large).

### Independence
**I2 — likely independent.** Separate institution, publication, DOI, authors, and original research not derived from Edge-IIoTset. Mirror confirms repository existence. Direct host unreachable reduces certainty slightly.

### Compatibility
**LOW.** Raw `.pcap` unconfirmed; labels not per-flow; single-machine execution creates capture-specific confounding; directory-version independence unclear. Compatibility could improve only if raw `.pcap` files and per-sample flow association are confirmed.

---

## 5 Source B — malware-traffic-analysis.net

### Identity
- Operator: Brad Duncan (independent security researcher); archive spanning 2013–2026.
- Site described as "A site for sharing packet capture (pcap) files and malware samples," with training exercises, tutorials, and a GitHub indicators repository.
- Public index pages reachable; no ransomware-specific content found.

### Ransomware captures
- **0 ransomware-specific PCAP capture reports documented** on landing page, training-exercises index, or tutorials index.
- Malware families seen: RedLine Stealer, IcedID, Gozi, Lumma Stealer (training exercises); IcedID, Trickbot, Ursnif, Qakbot, Dridex, Emotet, Hancitor (Unit 42 infection tutorials — banking trojans). No WannaCry/LockBit/Ryuk/Cerber or other ransomware titles visible.
- Site-restricted search `site:malware-traffic-analysis.net ransomware pcap`: no results.

### Labels, environment, PCAPs
- **No traffic labels documented** on index pages; **no capture environment documented**; **no individual PCAP files or bundles advertised** on index pages (detail pages exist but were not opened — no ransomware titles visible at index level).
- License, access terms, integrity: **undocumented**.

### Independence
**I3 — uncertain.** Separate operator independent of Edge-IIoTset, but no formal dataset documentation, publication, or capture-level provenance; independence cannot be established confidently from public pages.

### Compatibility
**INCOMPATIBLE.** Nothing documented to apply X8 packet extraction or X9 Set A feature engineering to.

---

## 6 Independence assessment summary

| Source | Classification | Key evidence |
|---|---|---|
| Source A — Navarra | I2 likely independent | Separate institution (UPNA), IEEE Access paper, DOI 10.21227/qnyn-q136, separate authors, original research not derived from Edge-IIoTset; IEEE DataPort mirror confirms provenance |
| Source B — malware-traffic-analysis.net | I3 uncertain | Separate operator, long-running independent archive, but no formal documentation/publication; provenance cannot be established confidently |

**Independent capture sessions established:** 0 (neither source documents verifiably independent sessions at the level required; Source A all on one machine; Source B documents none).

---

## 7 PCAP compatibility assessment summary

| Source | `.pcap`/`.pcapng` | TCP/UDP coverage | Bidirectional flows | Label → capture | X9 Set A reproducible | Verdict |
|---|---|---|---|---|---|---|
| Source A | UNCLEAR (.TXT `.pcap` stated; enumerated entries are `.txt` and zips) | DNS and TCP documented | Not documented (parsed text only) | Sample/directory level only | UNCLEAR (raw packet evidence missing) | **LOW** |
| Source B | Not advertised | Not documented | Not documentable | None documented | Not documentable | **INCOMPATIBLE** |

X9 Set A requires packet lengths, timestamps/IAT, direction, TCP flags, and bidirectional flow construction (5-tuple, 30 s idle timeout, 0.5 s burst gap). Neither source currently documents enough to confirm these are reproducible.

---

## 8 License and access verification summary

| Source | License | Academic use | Access restrictions | Checksums | Suitable for reproducible research |
|---|---|---|---|---|---|
| Source A | CC BY 4.0 | Permitted with attribution | IEEE DataPort login required; membership not required; AWS recommended | None published | Partially (clear open license, but login gate, unconfirmed individual-file access, very large files) |
| Source B | Undocumented | Undocumented | Undocumented | None | UNKNOWN |

No downloads performed; no credentials accessed; no Kaggle/IEEE credentials used or read (`~/.kaggle/kaggle.json` pre-existing, never accessed).

---

## 9 Comparative analysis

Seven direct comparison questions were answered:

1. **Stronger provenance:** Source A (Navarra) — institutional authors, IEEE Access paper, DOI, IEEE DataPort mirror. Source B has no formal publication or documentation.
2. **Clearer ransomware labels:** Source A — directories named by ransomware strain, 70+ samples documented (sample/directory level, author-claimed). Source B documents none.
3. **Better evidence of distinct capture sessions:** Source A — scenario variants documented (5GB v1–10, 10GB, NAT, W10, network speed), though all on one machine; Source B documents none.
4. **Clearer PCAP availability:** Source A — IEEE DataPort lists 19 downloadable entries (raw `.pcap` unconfirmed); Source B advertises none on index pages.
5. **More defensible licensing:** Source A — CC BY 4.0 explicitly stated; Source B undocumented.
6. **More compatible with X9 Set A:** Source A (LOW) — conditional on raw `.pcap` + per-flow confirmation; Source B INCOMPATIBLE.
7. **Suitable for future acquisition request:** Source A conditionally suitable (explicit user approval required + further verification); Source B not suitable.

**Comparative verdict:** Source A is the best source but remains conditional. Number of documented ransomware captures for malware-traffic-analysis.net: 0. Independently established capture sessions: 0. Usable PCAPs and labels documented: false.

---

## 10 Verdict and decision gate

**Overall verdict: CONDITIONAL CANDIDATE** (Source A); **NO DEFENSIBLE SOURCE** (Source B).

Decision gates:
- **VERIFIED ACQUISITION CANDIDATE:** not met by either source.
- **CONDITIONAL CANDIDATE:** Source A qualifies, contingent on (1) confirming raw `.pcap` individual downloadability via IEEE DataPort, (2) confirming per-flow/per-packet ransomware label association, (3) resolving single-machine confounding concerns, (4) explicit user approval for download.
- **NO DEFENSIBLE SOURCE:** Source B meets this classification.

**No acquisition is authorized or performed.** If the user approves future focused verification of Source A, the next steps are: confirm raw `.pcap` availability per file, confirm label granularity, assess single-machine confounding, then — only with explicit download approval — proceed with acquisition. Source B should not be pursued for this objective.

---

## 11 Limitations and unknowns

- Whether raw `.pcap` files are individually downloadable from the Navarra IEEE DataPort entry (enumerated files are `.txt` summaries and directory zips; no standalone `.pcap` filename confirmed).
- Whether per-flow or per-packet ransomware labels can be established from the Navarra directory structure (author claims only).
- Whether Navarra directory versions represent independent capture sessions or variants of similar conditions (all on one machine).
- malware-traffic-analysis.net license, access terms, and integrity documentation.
- Whether malware-traffic-analysis.net has any ransomware PCAP reports not indexed on the landing/training/tutorial pages (detail pages were not opened; no ransomware titles visible at index level).
- Direct host unreachability means the original institutional page content could not be read; the IEEE DataPort mirror is the best available evidence.

All unknowns are explicitly marked UNCLEAR / UNKNOWN in the deliverables; none were assumed.

---

## 12 Prohibited operations confirmation

The following were NOT performed or accessed in this task:
- No download of any PCAP, archive, CSV, malware sample, or other file from either source.
- No authentication, registration, or login to IEEE DataPort or any other service.
- No bypass of access restrictions, CAPTCHAs, paywalls, or blocked pages.
- No use of Kaggle credentials (`~/.kaggle/kaggle.json` pre-existing; never read).
- No IEEE credentials used.
- No access to X-IIoTID.
- No execution or emulation of malware.
- No opening of downloaded PCAP files (none downloaded).
- No packet extraction or feature engineering.
- No model training, prototype initialization, inference, threshold calibration, or test-data evaluation.
- No modification of any existing project artifact.
- No git commits.
- No assumption that public download implies unrestricted reuse.

---

## Deliverables and integrity

| # | Deliverable | Path | SHA-256 |
|---|---|---|---|
| 1 | Navarra source audit | `experiments/dnn_edgeiiot_task6g_external_source_verification/unavarra_source_audit.json` | c13f54554da881922fa0a0fed6eeafafa05f406fd8e0677cf15f2f40adba7d1e |
| 2 | malware-traffic-analysis.net capture inventory | `.../malware_traffic_analysis_capture_inventory.csv` | d4198b97fb189004e264cdc136cef684df107ad29d3035ec07ce0a4d4af8c96f |
| 3 | Source independence assessment | `.../source_independence_assessment.csv` | 50f17bfd227b339c51c74d0929c5b3cc11e5e262b0fe24d5689a82189b422f5a |
| 4 | PCAP compatibility assessment | `.../pcap_compatibility_assessment.csv` | 6ca126ba02c32adb19958e960858281f36cf5566f871278ea2b3f955ded9f6c9 |
| 5 | License and access verification | `.../license_and_access_verification.csv` | 6dc8132dbc18407d4b68880455c4df4a0614a23dc568241b9105902619156008 |
| 6 | Source evidence register | `.../source_evidence_register.csv` | 7ffc98819268d747eb82f6547edc23c85f20e507d6246b4a76d13e1fa715d71b |
| 7 | Comparative recommendation | `.../comparative_recommendation.json` | 2d564404602980dc55451cc7daa65ade7272057f8dda89e588b564ff030398b7 |
| 8 | Analysis metadata | `.../analysis_metadata.json` | a3d65e810373e3d914e866aa66834145a8df600e4eff2b7ef8f74bb282750f4c |
| 9 | Final report (this document) | `reports/task6g_external_source_verification_report.md` | [see output_hashes.json] |
| 10 | Output hashes | `.../output_hashes.json` | [self-referential; see file] |

**Verified input integrity:** consolidated CSV SHA-256 `1d3ef6c7…9fd7` matches; six X8 source files verified OK; legacy processes 457/316 present and unmodified; no new git commits; no existing artifacts modified.

**Task status:** STOPPED after Task 6G-X12 — no automatic next task. No acquisition, training, testing, or source modification without explicit user approval.
