# Task 6G-X13 — Navarra Dataset Acquisition Feasibility Report

**Project:** DNN-EdgeIIoT (ProtoIDS) — Task 6G stage X13  
**Author:** Claude Code (Claude Opus 4.8), user-authorized bounded read-only public research  
**Date:** 2026-12-07  
**Status:** COMPLETE — STOPPED awaiting explicit approval  
**Location of deliverables:** `experiments/dnn_edgeiiot_task6g_navarra_acquisition_feasibility/`  
**Related report:** `reports/task6g_external_source_verification_report.md` (X12)

---

## 1 Executive verdict

**Overall acquisition feasibility verdict: CONDITIONAL ACQUISITION**

The Universidad Pública de Navarra "Open Repository for the Evaluation of Ransomware Detection Tools" (IEEE DataPort, DOI 10.21227/qnyn-q136, CC BY 4.0) is the only externally identified ransomware PCAP source with institutional provenance, but it is **not currently defensible for bounded acquisition targeting ProtoIDS X9 Set A validation**.

Key findings:
- **Raw PCAPs confirmed:** No. No standalone `.pcap`/`.pcapng`/`.cap` filename is published among the 19 enumerated files. Enumerated files are parsed `.txt` summaries (`dnsInfo.txt`, `TCPconnInfo.txt`, `IOops.txt`) and `.zip` directory archives whose internal contents are undocumented. Raw packet-level availability = UNKNOWN.
- **Documented ransomware samples:** More than 70 (author claim, IEEE DataPort abstract); labels at sample/directory level only, NOT per-packet or per-flow.
- **Documented independent execution sessions:** Zero. All samples executed on ONE machine (collection-environment independence E3 — one common environment).
- **Sample-to-capture mapping reliable:** No — cannot be established from public evidence; filenames alone insufficient (not inferred).
- **Individual file acquisition possible:** Documented as individually downloadable, but download requires IEEE DataPort login (not performed, not authorized). Small example files (1.08 KB – 34.47 MB) and the W10 scenario zip (3.78 GB) are the only practically acquirable items on a 477 GB laptop.
- **Largest documented individual file:** 412.79 GB (`networkSpeed_zip`) — exceeds laptop storage by ~3.3×.
- **Total documented archive:** >650 GB as a single combined zip (split into separate zips).
- **X9 Set A features reproducible:** No — packet-level inputs (lengths, timestamps/IAT, direction, TCP flags, bidirectional 5-tuples) are not documented as available.
- **Main scientific limitation:** Single common collection environment (one machine, fixed DNS 8.8.8.8, same probe) with no per-flow labels and no confirmed packet-level data — cannot support independent external generalisation of X9 Set A.

**No download, login, authentication, malware execution, training, inference, calibration, test access, or X-IIoTID access occurred.** Acquisition is NOT authorized by this task.

---

## 2 Preflight and preservation verification

| Preflight step | Result | Status |
|---|---|---|
| Repository root | `C:\Users\LENOVO\Desktop\workspace\Capstone Project` | ✓ Confirmed |
| Git branch | `protoids-next` | ✓ Confirmed |
| Working-tree status | Pre-existing modifications (2 source files, untracked experiment dirs) — none from this task | ✓ No new commits |
| PID 457 | Present — legacy shell snapshot; not terminated or modified | ✓ Preserved |
| PID 316 | Present — legacy shell snapshot; not terminated or modified | ✓ Preserved |
| `reports/task6g_external_source_verification_report.md` (X12) | Read — Source A = Navarra (CONDITIONAL CANDIDATE) | ✓ Verified |
| `reports/task6g_external_independent_attack_capture_discovery_report.md` (X11) | Read — context for X12 | ✓ Verified |
| `reports/task6g_independent_capture_feasibility_report.md` (X10) | Read — context for X12 | ✓ Verified |
| `reports/task6g_pcap_stage2_feature_engineering_report.md` (X9) | Read — X9 Set A feature context | ✓ Verified |
| `reports/task6g_pcap_stage1_report.md` (X8) | Read — X8 packet extraction context | ✓ Verified |
| `unavarra_source_audit.json` (X12) | Read — Navarra audit | ✓ Verified |
| `source_independence_assessment.csv` (X12) | Read — I2 Navarra / I3 malware-traffic-analysis.net | ✓ Verified |
| `pcap_compatibility_assessment.csv` (X12) | Read — LOW Navarra / INCOMPATIBLE malware-traffic-analysis.net | ✓ Verified |
| `license_and_access_verification.csv` (X12) | Read — CC BY 4.0 + IEEE login | ✓ Verified |
| `source_evidence_register.csv` (X12) | Read — 18 claims registered | ✓ Verified |
| Six X8 source files vs manifest | All size_match=true | ✓ Verified |
| Consolidated CSV SHA-256 | `1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7` — MATCHES expected | ✓ Verified |
| Source integrity | All inputs intact; no existing artifacts modified | ✓ Pass — proceeding |

Source integrity confirmed before research began. No stop condition triggered.

---

## 3 Official dataset identity and metadata

| Field | Value | Source / Status |
|---|---|---|
| Exact dataset title | "Open Repository for the Evaluation of Ransomware Detection Tools" | IEEE DataPort public page — verified |
| Landing page | https://ieee-dataport.org/open-access/open-repository-evaluation-ransomware-detection-tools | Publicly fetched — verified |
| DOI | 10.21227/qnyn-q136 | Resolves via HTTP 302 to IEEE DataPort page — verified |
| Related article DOI | 10.1109/ACCESS.2020.2984187 | IEEE Access — verified |
| Publication venue / year | IEEE Access, 2020 | Verified |
| Authors | Eduardo Berrueta, Daniel Morató, Eduardo Magaña, Mikel Izal | All Universidad Pública de Navarra, Spain — verified |
| Submitted by | Eduardo Berrueta | Verified |
| Date created | Mon 02/24/2020 07:38 UTC | Verified |
| Date last updated | Wed 05/18/2022 02:21 UTC | Verified |
| Dataset version | None listed (no explicit version number) | Verified |
| Published file count | 19 | Verified (public listing) |
| File inventory publicly visible | Yes — 19 enumerated files with names and sizes | Verified |
| File names/extensions disclosed | Yes (`.txt` examples, `.zip` archives) | Verified |
| File sizes disclosed | Yes (1.08 KB – 412.79 GB) | Verified |
| Individual file download documented | Yes — individual trace files downloadable; text files bundled in one zip | Author claim (page text) |
| Authentication required | Yes — IEEE DataPort login (free IEEE account; membership not required); AWS recommended | Verified |
| License | Creative Commons Attribution (CC BY 4.0) | Verified at dataset level |
| License scope (all files vs metadata) | Unclear — dataset level only; no per-file scope | Unclear |
| Original UPNA site vs IEEE mirror match | Not explicitly stated; original site unreachable (ECONNREFUSED) | Unclear |

**Abstract (author claim):** Contains results of running more than 70 samples of ransomware, from different families, dating since 2015; captures DNS and TCP network traffic plus Input/Output operations while malware encrypts a network shared directory. Three text files per sample document DNS requests, TCP connections, and I/O operations.

**Traffic formats collected:** DNS and TCP connections; HTTP method/response code/URL recorded when TCP carried HTTP.

**Capture environment (author claim):** One machine; traffic probe mirroring traffic; DNS fixed at 8.8.8.8 for all traces; infected machine mounted server-shared directory encrypted by ransomware; probe captured operations processed into I/O records.

**Sample sources:** hybrid-analysis.com and malware-traffic-analysis.com (starting 2015).

**Scenarios:** 5 GB directory versions 1–10; 10 GB directory (original); network-speed sweep; NAT scenario; Windows 10 scenario. Directories generated with statistical distributions of file sizes/locations, varied by seed.

**Accessibility (author claim):** Single combined zip would exceed 650 GB after compression; traces split into separate zips. README.pdf (tree output, 38.51 KB) documents structure. Login required to download.

---

## 4 Raw PCAP availability

**Raw `.pcap`/`.pcapng`/`.cap` availability: NOT CONFIRMED → UNKNOWN**

The IEEE DataPort "data format" field lists `.TXT .pcap`, but among the 19 enumerated files there is **no standalone `.pcap`, `.pcapng`, or `.cap` filename**. The published files are:

| Category | Files | Nature |
|---|---|---|
| Parsed text summaries (examples) | dnsInfo.txt (1.08 KB), TCPconnInfo.txt (315 bytes), IOops.txt (34.47 MB) | Per-sample parsed summaries — NOT raw packets |
| Directory structure | tree output (38.51 KB) | Repository metadata |
| Directory archive zips | 5GB v1–10 (10.66–147.01 GB), 10G (7.79 GB), networkSpeed (412.79 GB), NAT (138.09 GB), W10 (3.78 GB) | Zip contents undocumented — raw PCAP unconfirmed |
| Bundled text files | textFiles_zip (1.04 GB) | Bundled per-sample text summaries; individual samples not selectable |

**Distinctions confirmed ( NOT present in public listing):**
- PCAP screenshots: not documented
- CSV feature tables: not documented
- Flow exports: not documented
- Sandbox logs: not documented
- Malware binaries: not documented
- Derived reports: README.pdf referenced but not separately enumerated

**Per-format record:**
| Format | Filename/pattern | Size | Compression | Packet-level documented | Individually accessible w/o auth | Checksums | Download link visible w/o login | Internal contents documented | Classification |
|---|---|---|---|---|---|---|---|---|---|
| Parsed text (DNS) | dnsInfo.txt example | 1.08 KB | None | No | Yes (listing) | No | Yes | Yes | Parsed summary (not raw PCAP) |
| Parsed text (TCP) | TCPconnInfo.txt example | 315 bytes | None | No | Yes (listing) | No | Yes | Yes | Parsed summary (not raw PCAP) |
| Parsed text (I/O) | IOops.txt example | 34.47 MB | None | No | Yes (listing) | No | Yes | Yes | Parsed summary (not raw PCAP) |
| Directory zip (each scenario) | *_zip | 3.78–412.79 GB | .zip | No | No (IEEE login) | No | No | No | Unknown — raw PCAP unconfirmed |
| Bundled text zip | textFiles_zip | 1.04 GB | .zip | No | No (IEEE login) | No | No | Yes (bundle only) | Bundled parsed summaries |

**Conclusion:** Raw PCAP availability cannot be established from public evidence. Marked UNKNOWN. The `.pcap` in the format field is not corroborated by any enumerated `.pcap` file.

---

## 5 File inventory and sizes

Full inventory (19 files) with sizes and compressions is in `pcap_file_inventory.csv`. Summary:

| Statistic | Value |
|---|---|
| Published file count | 19 |
| Smallest file | 315 bytes (TCP connections example) |
| Largest documented individual file | 412.79 GB (`networkSpeed_zip`) |
| Total combined archive (if one zip) | >650 GB after compression |
| Files individually selectable | Documented yes (but download requires IEEE login) |
| Partial/ranged downloads supported | Not documented |
| Full archive download required | No (individual files documented) |
| Extraction temporary storage (2×) | Up to ~826 GB for largest file |
| Management on 477 GB laptop | Only files ≤ ~8 GB practical (examples + W10 3.78 GB) |
| Largest file vs laptop storage | 412.79 GB exceeds 477 GB disk by ~3.3× — cannot acquire |

Practically acquirable on this laptop: example text files (1.08 KB – 34.47 MB) and W10 scenario zip (3.78 GB). All 5GB/10G/NAT/networkSpeed zips (7.79 GB – 412.79 GB) are impractical or impossible given 477 GB total disk (OS + existing data consume most).

---

## 6 Sample-to-capture mapping

**Mapping reliable: No.**

| Mapping element | Documented value | Status | Notes |
|---|---|---|---|
| Reported sample count | >70 | Author claim | Not independently verifiable |
| Malware family names | None listed | Absent | Not enumerated publicly |
| Sample identifiers | Not documented | Absent | |
| Capture filenames | dnsInfo.txt, TCPconnInfo.txt, IOops.txt (per sample) | Verified (pattern) | Three text files per sample |
| Capture identifiers | Not documented | Absent | |
| One sample → multiple captures | Possibly (directory versions 1–10) | Inference | Statistical-seed variants; not confirmed multiple captures |
| One capture → multiple samples | Not documented | Absent | |
| Capture contains multiple infection stages | Not documented | Absent | |
| Benign/background traffic included | Not documented | Absent | |
| Packet-level labels | No | Verified | Only per-sample text summaries |
| Flow-level labels | No | Absent | |
| Sample-level labels | Partially (directory = author-claimed strain) | Inference | Not independently verified |
| Scenario-level labels | Partially (original/NAT/W10/network-speed) | Verified | Scenario names, not per-sample |
| Capture-level labels | No | Absent | |
| Label level | Sample/directory only; NOT per-packet or per-flow | Verified | Insufficient for X9 Set A |
| Mapping deterministic/reproducible | Cannot be established | UNKNOWN | Not inferred from filenames (per task rule) |

**Per task rule:** No sample-to-PCAP mapping inferred from filenames alone unless dataset documentation explicitly confirms it. Documentation does not confirm the mapping. Marked unreliable.

---

## 7 Session and environment independence

**Malware-session independence: S3 — independence unknown.**
- All samples executed on one machine (verified, author claim).
- Separate execution sessions not documented.
- Fresh VM snapshots per run not documented.
- Collection dates/environments not documented.

**Collection-environment independence: E3 — one common environment.**
- One machine → constant OS/device identity (inference).
- Same traffic probe for every sample (verified).
- DNS fixed at 8.8.8.8 for all traces (verified).
- Operating system, network configuration, device identity constant across all samples.
- Benign baseline traffic under equivalent conditions not documented.
- Same capture process and network environment for every sample.

**Environment-as-label-proxy risk: High.** Single machine + fixed DNS + same probe means the collection environment may dominate any ransomware label signal.

**70 malware samples ≠ 70 independent network capture environments.** Explicitly noted; not equated.

**Suitable for independent external validation: No.** Zero independent environments documented; single common environment (E3) cannot support generalisation claims.

---

## 8 Licensing and access

| Element | Finding | Status |
|---|---|---|
| Stated license | Creative Commons Attribution (CC BY 4.0) | Verified (IEEE DataPort page) |
| License location | Dataset level | Verified |
| License applies to all files | Unclear — dataset level only, no per-file scope | Unclear |
| Attribution required | Yes (CC BY 4.0) | Verified |
| Academic use permitted | Yes | Verified |
| Commercial use permitted | Yes | Verified |
| Access restriction separate from license | Yes — IEEE login governs access; CC BY 4.0 governs reuse | Verified |
| Login required to download | Yes (free IEEE account; membership not required) | Verified |
| AWS cloud access | Recommended | Verified |
| Checksums published | None | Verified (absence) |
| Original UPNA site license | Not confirmed (site unreachable) | Unclear |
| Conflict with Edge-IIoTset license | No conflict (X8 sources CC BY-NC-SA 4.0, separate collection) | Verified |
| License scope verified | Partial — type verified; per-file scope not | Partial |

License type is verified at dataset level, but per-file scope (all files vs metadata only) is not explicitly confirmed. Access requires IEEE DataPort login, which is not authorized for this task.

---

## 9 Storage and acquisition feasibility

**Environment:** Windows 11, 16 GB RAM, Intel i5-1135G7, ~477 GB total laptop storage, CPU-only processing.

**Conservative acquisition budget:**
- Maximum total download size: **40 GB** (ceiling; dominated by W10 scenario zip at 3.78 GB + text files bundle)
- Maximum individual file size: **8 GB** (excludes all files >8 GB)
- Temporary disk (download + 2× extraction headroom): ~120 GB (within 477 GB capacity)

**Feasibility table:**
| File | Size | Acquirable on laptop? | Tier |
|---|---|---|---|
| DNS example | 1.08 KB | Yes | TINY |
| TCP example | 315 bytes | Yes | TINY |
| I/O example | 34.47 MB | Yes | SMALL |
| tree output | 38.51 KB | Yes | TINY |
| 5GB v6 | 10.66 GB | Tight | MEDIUM |
| 10G original | 7.79 GB | Tight | MEDIUM |
| W10 scenario | 3.78 GB | Yes | SMALL |
| textFiles bundle | 1.04 GB | Yes | SMALL |
| 5GB v5 | 15.23 GB | No | MEDIUM-LARGE |
| 5GB v7 | 15.8 GB | No | MEDIUM-LARGE |
| 5GB v9 | 16.14 GB | No | MEDIUM-LARGE |
| 5GB v10 | 17.52 GB | No | MEDIUM-LARGE |
| 5GB v8 | 17.74 GB | No | MEDIUM-LARGE |
| 5GB v4 | 22.88 GB | No | MEDIUM-LARGE |
| 5GB v3 | 23.9 GB | No | MEDIUM-LARGE |
| 5GB v2 | 24.01 GB | No | MEDIUM-LARGE |
| NAT scenario | 138.09 GB | No | LARGE |
| 5GB v1 original | 147.01 GB | No | LARGE |
| networkSpeed | 412.79 GB | No — exceeds disk | EXCEEDS_DISK |

**Bounded acquisition technically possible:** Yes, for small files only (examples + W10 3.78 GB).
**Bounded acquisition scientifically useful for X9 Set A:** No — packet-level data unconfirmed; X9 Set A not reproducible from text summaries.

Do not recommend downloading extremely large files simply because technically available.

---

## 10 ProtoIDS compatibility

**Compatibility verdict: LOW**

X9 Set A requires packet lengths, timestamps/IAT, direction, TCP flags, and bidirectional flow construction (canonical 5-tuple key, 30 s idle timeout, 0.5 s burst gap). None of these are documented as available in the Navarra dataset.

| X9 Set A requirement | Navarra documentation | Available? |
|---|---|---|
| Packet lengths | Not documented (text summaries only) | Unknown |
| Packet timestamps/IAT | Not documented | Unknown |
| Source/destination direction | Not documented | Unknown |
| TCP flags | Not documented | Unknown |
| Bidirectional 5-tuple flow grouping | Not documented | Unknown |
| Flow duration | Not documented | Unknown |
| Packet/byte counts | Not documented | Unknown |
| Inter-arrival/burst behaviour | Not documented | Unknown |
| Labels mappable to captures | Sample/directory only (author-claimed) | Partially |
| Flow-level labels derivable without guessing | No | No |
| 30 s idle timeout reproducible | Unknown (needs raw timestamps) | Unknown |
| X9 features calculable consistently | No | No |

**Single-machine confounding:** High — all samples on one machine, same probe, fixed DNS; environment may dominate label signal.

**Meaningful independent external validation:** No — E3 environment, no per-flow labels, no packet-level data confirmed.

**Technical compatibility with flow extraction:** LOW/UNKNOWN — text summaries may contain connection-level fields but packet-level granularity unconfirmed.

**Scientific suitability for external generalisation:** NOT SUITABLE.

**Conditions to improve compatibility:** confirm raw .pcap/.pcapng inside zips; confirm packet-level fields; confirm per-flow/per-packet labels; document multiple independent environments; publish per-file checksums; verify IEEE individual file download.

---

## 11 Bounded acquisition proposal

**Verdict: CONDITIONAL ACQUISITION — proposal only; does NOT authorize acquisition.**

| Element | Specification |
|---|---|
| Acquisition goal | Content-review of a small verifiable subset to assess raw PCAP/packet-level presence — NOT X9 validation |
| Exact files | DNS example (1.08 KB), TCP example (315 bytes), I/O example (34.47 MB), tree output (38.51 KB), W10 scenario zip (3.78 GB) only if raw .pcap presence can be confirmed without full download, README.pdf if listed separately |
| Max total download | 40 GB |
| Max individual file | 8 GB |
| Min distinct ransomware execution sessions | Cannot be determined from public evidence (one machine); not required for bounded content review |
| Min provenance | IEEE DataPort DOI 10.21227/qnyn-z136 confirms UPNA authors, IEEE Access 2020, CC BY 4.0; file names/sizes match public inventory |
| Required checksums | SHA-256 computed locally at download; retained (no upstream checksums) |
| Required license/attribution | CC BY 4.0 confirmed; attribute Berrueta, Morató, Magaña, Izal (UPNA) |
| Storage budget | ~120 GB temporary (40 GB download + 80 GB extraction headroom) |
| Extraction strategy | Download small zips individually; inspect internal filenames for .pcap/.pcapng; do NOT process packets or extract features |
| Stop conditions | IEEE login required; any zip contains no .pcap/.pcapng; any single file >8 GB; total >40 GB; no per-file checksums; any feature extraction/training/inference/calibration/evaluation; any login/credential use |

**Prerequisite before any download:** Confirm via IEEE DataPort (with login, external to this task) that raw .pcap/.pcapng files are individually downloadable and contain packet-level fields.

**If raw PCAP unconfirmed:** Stop pursuing this source for X9 Set A validation; recommend NOT SUITABLE.

---

## 12 Risks and unresolved questions

1. **Raw PCAP unconfirmed:** No `.pcap`/`.pcapng` filename published; zip contents undocumented. Cannot confirm packet-level data without download (login-gated).
2. **No per-flow labels:** Labels at sample/directory level only (author-claimed). X9 Set A requires flow-level labels.
3. **Single common environment (E3):** All samples on one machine, fixed DNS 8.8.8.8, same probe. Cannot support generalisation.
4. **IEEE login gate:** Download requires authentication; not authorized in this task. Cannot verify file contents or checksum match against upstream.
5. **No checksums published:** Integrity cannot be verified against upstream; only local SHA-256 at download time.
6. **Excessive file sizes:** 13 of 19 files exceed practical laptop bounds; largest (412.79 GB) exceeds disk.
7. **Original vs mirror match unconfirmed:** Original UPNA site unreachable; IEEE mirror contents not confirmed identical.
8. **Malware family names not published:** >70 samples claimed but families not enumerated; ransomware identification is author claim only.
9. **Windows 10 scenario has no text files** (SMBv3 encrypted traffic) — further reduces usable labeled content.
10. **Collection dates not documented:** Temporal independence cannot be assessed.

---

## 13 Deliverable list and SHA-256 hashes

| # | Deliverable | Path | SHA-256 |
|---|---|---|---|
| 1 | Dataset metadata audit | `experiments/dnn_edgeiiot_task6g_navarra_acquisition_feasibility/dataset_metadata_audit.json` | 399b4d087e09ab29a69c5d2226d979fce6e94e4c4a4e9f3002903aa0cc8b1095 |
| 2 | PCAP file inventory | `.../pcap_file_inventory.csv` | 72214ee2c07e33e29742db011fb5640b2b25dcde0a6f0f388a7da35a02f4ec95 |
| 3 | Sample-to-capture mapping assessment | `.../sample_capture_mapping_assessment.csv` | fc49ba4ec95b2450afa28a6dd991adc4b8ee93116b09f28ca76496759f9b8ae3 |
| 4 | Session independence assessment | `.../session_independence_assessment.csv` | f63a29ad8eef2d16db91a3e705f55259339160220c1ca43d8acc596f1d873126 |
| 5 | Collection environment assessment | `.../collection_environment_assessment.csv` | 15df14b5b58099b6c2d6685ed5d16fb5d081c7399d3a4c05f40b3c5d4870034d |
| 6 | License scope assessment | `.../license_scope_assessment.json` | 29796c4e9cf5610866768923c6e0abb0b04f8c520cd4f59046ad1421b3633df3 |
| 7 | File access and size assessment | `.../file_access_and_size_assessment.csv` | 5b0c79233f70ae1979e2da161bbcc01fc52b897445b3415a8d6666d0fb18f8cc |
| 8 | ProtoIDS compatibility assessment | `.../protoids_compatibility_assessment.json` | dde486c325aab846a3b7c2ebc07fab4aa4f1b83bb588d8e01c179f24ffca2b1f |
| 9 | Bounded acquisition proposal | `.../bounded_acquisition_proposal.json` | 54aa952bc42131d5cd23aa520d5b76ad6ffb6e4170a274e80b6da860687ef492 |
| 10 | Evidence register | `.../evidence_register.csv` | bdec688d19d87bb60af2f4feca1d8b99e6bb9a57c4e5ab0b50f6fe0ea6ea7cca |
| 11 | Analysis metadata | `.../analysis_metadata.json` | 1284ba44cd49087c007f093717e942c9aeb05d92444721f6f6b778eec9b1f0e8 |
| 12 | Output hashes | `.../output_hashes.json` | [see file — self-referential] |
| 13 | Final report (this document) | `reports/task6g_navarra_acquisition_feasibility_report.md` | [computed below] |

Report SHA-256 to be recorded in `output_hashes.json` after final write.

**Verified input integrity:** consolidated CSV SHA-256 `1d3ef6c7…9fd7` matches; X8 source files verified; PIDs 457/316 present and unmodified; no new git commits; no existing artifacts modified.

---

## 14 Explicit prohibited-operations confirmation

The following were NOT performed or accessed in Task 6G-X13:
- No login or registration to IEEE DataPort or any service
- No download of any dataset, file, archive, PCAP, CSV, sample, or supplementary binary — not even a small sample or preview file
- No bypass of login or access restrictions
- No use of Kaggle credentials (`~/.kaggle/kaggle.json` pre-existing; never read)
- No IEEE credentials used
- No access to X-IIoTID
- No execution or emulation of malware
- No modification of any existing project artifact
- No feature extraction or flow reconstruction
- No model training, prototype initialization, inference, threshold calibration, or test-data evaluation
- No git commits
- No assumption that public download implies unrestricted reuse

All investigation limited to publicly accessible IEEE DataPort landing page and DOI resolution (read-only).

---

**Task status:** STOPPED after Task 6G-X13. Await explicit user approval before any acquisition or subsequent experiment. No automatic next task.
