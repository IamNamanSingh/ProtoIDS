# Task 6G-X8 Step 1 — Source, Access-Terms & Per-File Availability Audit

**Task:** 6G-X8 — Bounded Original PCAP Acquisition and Stage-1 Feature Extraction  
**Step:** Step 1 ONLY — read-only source, access-terms, and per-file availability verification  
**Status:** COMPLETE (audit only). STOPPED awaiting explicit download approval.  
**Generated:** 2026-12-07 (read-only investigation; no data downloaded, no archive extracted)

---

## 1. Verified source URLs

| Source | Role | URL | Notes |
|--------|------|-----|-------|
| nickjeffrey/ensemble_learning (GitHub) | Supplementary notebooks + preprocessing documentation; NOT a data host | `https://github.com/nickjeffrey/ensemble_learning` | Contains only `.ipynb`, `.md`, `LICENSE`, `README`. No CSV/PCAP/data files. |
| Edge-IIoTset2023_dataset_preprocessing.md | Preprocessing doc naming exact filenames and documenting the external download location | `https://github.com/nickjeffrey/ensemble_learning/blob/main/Edge-IIoTset2023_dataset_preprocessing.md` | Read-only research only; no clone/download performed. |
| IEEE DataPort — Edge-IIoTset landing page | **Authoritative source** of the original Edge-IIoTset2023 captures | `https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications` | Hosts the collection behind login; DOI `10.21227/mbc1-1h68`. |
| IEEE Access paper (citation required by CC BY 4.0) | Referenced paper | `https://ieeexplore.ieee.org/document/9751703` | Citation requirement; not a data host. |
| Kaggle mirror (unverified parity) | Third-party mirror; may support per-file download | `https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot` | Completeness vs IEEE DataPort unverified; page returned no file listing (JS-rendered). |

**Authoritative source:** IEEE DataPort. The GitHub repository hosts **no** original captures — only notebooks and documentation that point to IEEE DataPort as the download location.

---

## 2. Discrepancy resolution (GitHub vs IEEE DataPort)

The recovery report initially considered both GitHub and IEEE DataPort. This is now resolved:

- **GitHub (`nickjeffrey/ensemble_learning`)**: Not a data host. Contains only `Edge-IIoTset2023.ipynb`, `Edge-IIoTset2023_dataset_preprocessing.md`, `CIC_IOT_Dataset2023.ipynb`, `CIC_IOT_Dataset2023_dataset_preprocessing.md`, `README.md`, `LICENSE`. No CSV or PCAP files are hosted there. It references IEEE DataPort as the external download location ("The Edge-IIoTset2023 dataset can be downloaded from https://ieee-dataport.org/..."). Original filenames are *named* here but the *bytes* are not.
- **IEEE DataPort**: The authoritative host. Documents a single archive `Edge-IIoTset dataset.zip (Size: 1.48 GB)` behind login. Exact filenames for Ransomware/Backdoor/Normal captures are listed in its "Data directories" section (cross-referenced against the preprocessing doc).

**Conclusion:** Use IEEE DataPort as the sole download source. GitHub is documentation-only and must not be treated as a source of original captures.

---

## 3. Exact file inventory

From the preprocessing doc + IEEE DataPort "Data directories" section:

**Ransomware pair** (target class)
- `Ransomware_attack.csv`
- `Ransomware attack.pcap` (note the space in the filename)

**Backdoor pair** (reference/sanity class; X6 showed Ransomware ≳ 99.96% bit-identical to Backdoor under every candidate feature set)
- `Backdoor_attack.csv`
- `Backdoor_attack.pcap`

**Normal sensor pairs** (primary confounder; X6: 100%/94.59% exact-vector overlap with Normal). Each sensor ships as both `.csv` and `.pcap` under `Normal traffic/<sensor>/`:
- `Distance.csv` / `Distance.pcap`
- `Flame_Sensor.csv` / `Flame_Sensor.pcap`
- `Heart_Rate.csv` / `Heart_Rate.pcap`
- `IR_Receiver.csv` / `IR_Receiver.pcap`
- `Modbus.csv` / `Modbus.pcap`
- `phValue.csv` / `phValue.pcap`
- `Soil_Moisture.csv` / `Soil_Moisture.pcap`
- `Sound_Sensor.csv` / `Sound_Sensor.pcap`
- `Temperature_and_Humidity.csv` / `Temperature_and_Humidity.pcap`
- `Water_Level.csv` / `Water_Level.pcap`

**Other attack captures** (documented in collection, not part of the bounded Scope 1 subset): DDoS HTTP Flood, DDoS ICMP Flood, DDoS TCP SYN Flood, DDoS UDP Flood, MITM (ARP spoofing + DNS), OS Fingerprinting, Password, Port Scanning, SQL injection, Uploading, Vulnerability scanner, XSS.

**Selected consolidated ML CSVs** (separate derived sources, NOT part of original-traffic acquisition):
- `DNN-EdgeIIoT-dataset.csv` (already present locally, hash `1d3ef6c7…`, untouched)
- `ML-EdgeIIoT-dataset.csv`

---

## 4. Per-file and total size estimates

| Item | Figure | Basis | Certainty |
|------|--------|-------|-----------|
| Full collection archive (`Edge-IIoTset dataset.zip`) | 1.48 GB compressed | IEEE DataPort listing | HIGH (published on IEEE page) |
| Full collection uncompressed | ~12 GB | Preprocessing doc aggregate (not per-file measured) | MEDIUM (aggregate only) |
| Total file count | 51 files | Preprocessing doc aggregate | MEDIUM (aggregate only) |
| Per-file sizes (Ransomware, Backdoor, Normal pairs) | **Not published** | Neither IEEE DataPort nor preprocessing doc lists per-file sizes | NONE — unavailable |
| Ransomware-focused subset (Ransomware + Backdoor pairs + 1–2 Normal pairs) | **< 0.5 GB estimated** (X7 planning upper bound) | Speculative; no per-file sizes available | LOW — cannot be confirmed without per-file sizes |
| Per-file checksums (SHA-256/MD5) | **None published** | No checksums per file or for the whole collection | NONE |

**Key gap:** Individual file sizes are unavailable from both GitHub and IEEE DataPort. X7's "< 0.5 GB compressed / ~2 GB uncompressed" estimate for the ransomware-focused subset is a *planning upper bound*, not a measured value. It cannot be verified read-only.

---

## 5. Access and licensing findings

- **Authentication:** IEEE DataPort shows "Subscription Required", status "Not logged in", with "LOGIN TO ACCESS DATASET FILES" and a `/saml_login?idp=IEEEDataport&destination=` path. A registered IEEE DataPort account (and login) is required to download any file — individual or archive.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Academic use:** Granted in perpetuity, free (per IEEE DataPort).
- **Commercial use:** Requires asking the lead author for permission.
- **Attribution/citation:** Users must cite the IEEE Access paper (ieeexplore.ieee.org/document/9751703) when using the dataset.
- **No X-IIoTID:** Confirmed out of scope; not accessed and not part of this collection.

---

## 6. Checksum availability

**No checksums are published** — neither per-file nor for the full collection — on IEEE DataPort or in the preprocessing documentation. Therefore:
- Integrity of any downloaded file cannot be cryptographically verified against a published checksum.
- The only verifiable hash in this project remains the *existing local consolidated CSV* `DNN-EdgeIIoT-dataset.csv` (`1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7`), already confirmed intact.
- Downloaded original PCAP/CSV files would be received *without* checksum confirmation; this is a limitation to document, not a blocker.

---

## 7. Individual-download feasibility

| Host | À-la-carte per-file download possible? | Evidence | Certainty |
|------|----------------------------------------|----------|-----------|
| GitHub (`nickjeffrey/ensemble_learning`) | **No** — repo hosts no data files at all | Repo listing: notebooks/docs only | HIGH |
| IEEE DataPort (authoritative) | **Unconfirmed** | Listing offers the full `Edge-IIoTset dataset.zip` behind login; the fetch did not confirm whether the IEEE DataPort web UI supports selecting individual files from a tree without downloading the whole zip | MEDIUM — UI behavior not confirmed read-only |
| Kaggle mirror | **Yes, technically** | Kaggle CLI supports `-f "<path>"` for individual files (documented example: `-f "Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv"`); however the Kaggle dataset page returned no file listing/sizes (JS-rendered), and mirror completeness/parity vs IEEE DataPort is unverified | LOW for production use |

**Feasibility outcome:**
- The authoritative source (IEEE DataPort) *confirmedly* provides the collection as one 1.48 GB zip behind login. Whether it supports true per-file (à-la-carte) download without the full archive is **not confirmed** from read-only research.
- The Kaggle mirror *does* support per-file CLI download, but its completeness and exact parity with IEEE DataPort are unverified, and it is not the authoritative source.
- **Recommendation if download is authorized:** proceed via IEEE DataPort (the authoritative source), authenticating first; if the IEEE UI forces a full-zip download, reassess before extracting (the full zip is 1.48 GB compressed / ~12 GB uncompressed, exceeding the bounded Scope-1 intent).

---

## 8. Recommended bounded download scope (Stage 1 only)

Per X7's Stage-1 design, the smallest scientifically useful acquisition:

1. `Ransomware_attack.csv` + `Ransomware attack.pcap` (target class)
2. `Backdoor_attack.csv` + `Backdoor_attack.pcap` (reference/sanity class)
3. 1–2 Normal sensor captures (e.g., 1–2 of the 10 sensor pairs) as confounders

**Do NOT download:** the full 51-file/1.48 GB collection, other attack captures (DDoS, MITM, Uploading, etc.), or anything beyond the bounded subset above. Do not download until explicit approval is granted.

---

## 9. Unresolved uncertainties (post Step 1b)

1. **IEEE DataPort à-la-carte download**: IEEE DataPort's help pages publish no download-mechanics detail, and the dataset page presents the collection as `Edge-IIoTset dataset.zip (1.48 GB)` behind login. Read-only research could not confirm whether an authenticated IEEE user can select individual files without the full zip, nor whether the zip is mandatory. Confirming this requires authenticated UI access (not performed; no credentials used).
2. **IEEE DataPort range-request support**: Whether IPv4/HTTP range requests are supported on IEEE's download endpoint (needed for remote ZIP central-directory inspection without a full download) is unconfirmed read-only.
3. **Whether the Ransomware CSV duplicates rows already in `DNN-EdgeIIoT-dataset.csv`**: Cannot be determined without downloading and comparing both; the PCAP remains the only potentially incremental source either way.
4. **No checksums/signatures/manifests**: Neither IEEE DataPort nor Kaggle publishes per-file or archive checksums read-only. A locally calculated hash is not proof of source integrity.

---

## FOLLOW-UP INVESTIGATION — Task 6G-X8 Step 1b (read-only, additional inquiries)

Investigated to reduce the residual acquisition uncertainties from Step 1. No downloads, no extraction, no credentials, no directory creation, no existing-file changes.

### F1. IEEE DataPort individual-file download / ZIP-mandatory question
- IEEE DataPort help documentation (`/help`) publishes **no** statement on per-file vs full-archive download, authenticated single-file download, login download requirements, or file-tree/checkbox selection.
- The dataset landing page presents one downloadable: `Edge-IIoTset dataset.zip (Size: 1.48 GB)`, behind login.
- **Finding:** Read-only evidence is insufficient to determine whether IEEE DataPort supports à-la-carte individual-file selection or whether the 1.48 GB ZIP is mandatory. Authenticated UI access (not performed) would be required to confirm.

### F2. ZIP selective-extraction / range-request feasibility
- ZIP format technically supports selective member extraction: the central directory sits at the end of the archive, listing members and their data offsets; a reader can seek to a member's byte range and extract only that member without decompressing the whole archive.
- Over HTTP, this would require the download server to support `Range` requests so a client could fetch the trailing central directory, then only the desired member ranges. **IEEE DataPort's range-request support is unconfirmed read-only**, and the endpoint may be a non-ranged dynamic download stream.
- **Disk estimate if full ZIP must be downloaded but only selected files are extracted:** 1.48 GB zip resident on disk + the extracted selected member(s). Mirror-sourced uncompressed sizes for candidate Stage-1 members (Kaggle mirror, not IEEE-verified):
  - Ransomware pair: `Ransomware_attack.csv` 7,592,169 B + `Ransomware attack.pcap` 2,842,688 B ≈ **10.4 MB**
  - Backdoor pair: `Backdoor_attack.csv` 17,889,603 B + `Backdoor_attack.pcap` 6,694,092 B ≈ **24.6 MB**
  - Small Normal reference (`Heart_Rate` pair): `Heart_Rate.csv` 52,569,102 B + `Heart_Rate.pcap` 12,840,229 B ≈ **65.4 MB**
  - Large Normal reference (`Distance` pair): `Distance.csv` 366,056,131 B + `Distance.pcap` 85,424,784 B ≈ **451.5 MB**
  - Bounded subset extracted total ≈ **10–100 MB** (using Heart_Rate) up to ≈ **486 MB** (using Distance). Peak disk with full zip resident ≈ **1.48 GB + ≤~0.5 GB ≈ ≤~2 GB transient**; after deleting the zip, final ≈ subset size only. All sizes mirror-sourced, unverified against IEEE.

### F3. Normal sensor PCAP identification (verified vs inferred)
- **Mirror-sourced (Kaggle API, not IEEE-authoritative):** exact filenames + byte sizes retrieved for Normal traffic under `Normal traffic/<sensor>/`:
  - `Distance/Distance.csv` 366,056,131 B ; `Distance/Distance.pcap` 85,424,784 B
  - `Flame_Sensor/Flame_Sensor.csv` 343,523,471 B ; `Flame_Sensor/Flame_Sensor.pcap` 79,692,841 B
  - `Heart_Rate/Heart_Rate.csv` 52,569,102 B ; `Heart_Rate/Heart_Rate.pcap` 12,840,229 B
  - `IR_Receiver/IR_Receiver.csv` 412,738,438 B ; `IR_Receiver/IR_Receiver.pcap` 96,912,648 B
  - `Modbus/Modbus.csv` 67,899,662 B ; `Modbus/Modbus.pcap` 21,040,950 B
  - `Soil_Moisture/Soil_Moisture.csv` 381,588,722 B ; `Soil_Moisture/Soil_Moisture.pcap` 89,832,523 B
  - `phValue`, `Sound_Sensor`, `Temperature_and_Humidity`, `Water_Level` not enumerated read-only.
- **Distinction:** These filenames and sizes come from the **Kaggle mirror API**, not IEEE DataPort. The preprocessing documentation explicitly states exact Normal PCAP names are *not listed*. Therefore Normal PCAP filenames are **inferred from the mirror** (sensor basename + `.pcap`, matching the documented `.csv`/`.pcap` pairing) and are **not IEEE-authoritative confirmed**.
- **Verified-by-IEEE names:** Only the Attack-traffic pair names (Ransomware_attack.csv, "Ransomware attack.pcap", Backdoor_attack.csv, Backdoor_attack.pcap) are corroborated by both preprocessing doc and metadata sources; Normal PCAP exact names remain mirror-inferred.

### F4. Integrity — checksums, signatures, manifests
- No per-file or whole-collection checksums (SHA-256/MD5), signatures, or file manifests are published by IEEE DataPort or Kaggle, confirmed via read-only research of the dataset page, help pages, and Kaggle API.
- **Finding:** Integrity of any downloaded original PCAP/CSV cannot be cryptographically verified against a published reference. The only independently verifiable hash in this project remains the existing local consolidated CSV (`1d3ef6c7…`), already confirmed intact. Downloaded originals would be received without a published checksum — a documented limitation, not a blocker.

### F5. Kaggle mirror equivalence to IEEE DataPort
- Kaggle dataset "Edge-IIoTset Cyber Security Dataset of IoT & IIoT":
  - author/owner: **Mohamed Amine FERRAG** (owner_ref `mohamedamineferrag`) — same surname as the lead author of the Edge-IIoTset paper (Mohamed Amine Ferrag), strongly suggesting this is the lead author's own mirror.
  - `total_size_bytes` = **11,248,814,873 ≈ 11.25 GB**, closely matching IEEE DataPort's documented **~12 GB uncompressed** total.
  - Identical folder prefix `Edge-IIoTset dataset/Attack traffic/Ransomware_attack.csv` as IEEE's documented structure.
  - download_count 42,261; CC BY-NC-SA 4.0 license (note: differs from IEEE's stated CC BY 4.0).
- **Finding:** Strong evidence the Kaggle mirror is the same collection (same author name, same ~12 GB order of magnitude, same folder structure), but **not proof of byte-identical equivalence**. Kaggle is a **third-party mirror, not the authoritative source**, and its stated license differs from IEEE's. Kaggle does support per-file download (`-f`), unlike the unconfirmed IEEE à-la-carte question.

---

## GO / NO-GO recommendation for bounded acquisition (Task 6G-X8 Stage 1)

**Bounded acquisition is technically feasible and well-scoped, but source-selection is unresolved.** Two acquisition paths present different trade-offs:

| Path | Per-file download confirmed? | Authoritative? | Byte-identical to IEEE proven? | License terms |
|------|------------------------------|----------------|--------------------------------|---------------|
| IEEE DataPort (authoritative) | **Unconfirmed** — may be zip-only (1.48 GB) | Yes | N/A (source itself) | CC BY 4.0 |
| Kaggle mirror | **Yes** (`-f` CLI supported) | No (third-party mirror) | Not proven | CC BY-NC-SA 4.0 (differs from IEEE CC BY 4.0) |

**Recommendation: conditional GO for a bounded Stage-1 acquisition, subject to your decisions on the following (waiting for your explicit approval):**

1. **Acceptable source:** IEEE DataPort (authoritative) vs Kaggle mirror (per-file confirmed but not byte-identical proven; different license). If IEEE authoritative is mandatory, we must first confirm à-la-carte support via authenticated UI access — otherwise we risk being forced into the full 1.48 GB zip, exceeding the bounded intent.
2. **Normal reference sensor:** If included, recommend `Heart_Rate` pair (smallest, ≈65 MB) to keep the bounded subset minimal; `Distance` (≈451 MB) inflates it ~7×.
3. **Integrity acceptance:** Acknowledge no published checksums; downloaded originals cannot be cryptographically verified against a reference.

**No download will proceed without your explicit approval of the source, file list, and each file.** Awaiting your decision. All Task 5/6 artifacts remain unchanged.

---

## Stopping rule

This audit is **read-only and complete**. No data was downloaded, no archive was extracted, no dataset or experiment directories were created (other than this report's parent `reports/` directory), no existing file was modified, X-IIoTID was not accessed, and no training/inference/preprocessing/scaler/threshold/test work was performed.

**No download is authorized yet.** Await explicit user approval before any download of the bounded Stage-1 subset. All previous Task 5 and Task 6 artifacts remain unchanged.

---

### Sources

- [nickjeffrey/ensemble_learning (GitHub)](https://github.com/nickjeffrey/ensemble_learning)
- [Edge-IIoTset2023_dataset_preprocessing.md](https://github.com/nickjeffrey/ensemble_learning/blob/main/Edge-IIoTset2023_dataset_preprocessing.md)
- [IEEE DataPort — Edge-IIoTset landing page](https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications)
- [IEEE Access paper (citation, DOI 10.21227/mbc1-1h68)](https://ieeexplore.ieee.org/document/9751703)
- [Kaggle mirror (unverified parity)](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot)

### Follow-up sources (Step 1b)
- [Kaggle API — dataset file listing (page 1: Attack traffic)](https://www.kaggle.com/api/v1/datasets/list/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) — per-file names + `totalBytes` (read-only JSON; no download)
- [Kaggle API — dataset metadata](https://www.kaggle.com/api/v1/datasets/view/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) — author Mohamed Amine FERRAG, total_size_bytes ≈ 11.25 GB, license CC BY-NC-SA 4.0 (read-only JSON; no download)
- [IEEE DataPort help](https://ieee-dataport.org/help) — no download-mechanics detail published (read-only; fetched)
