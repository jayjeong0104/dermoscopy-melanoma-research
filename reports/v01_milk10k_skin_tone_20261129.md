# False melanoma alarms and melanoma sensitivity by skin tone in the v0.1 release

On November 29, 2026, we tested the downloadable v0.1 model on 4,648 biopsy-confirmed primary lesions from MILK10k. The model flagged **35 of 65 non-melanomas (53.8%)** in the darker group and **330 of 1,198 (27.5%)** in the lighter group. It detected **14 of 15 melanomas** in the darker group and **97 of 106** in the lighter group. Only 15 darker-group melanomas were available, so the difference in sensitivity remains uncertain. [Downloadable checkpoint](https://github.com/jayjeong0104/dermoscopy-melanoma-research/releases/tag/v0.1.0-research)

## Results at the published threshold

Specificity is the proportion of non-melanomas correctly left unflagged. A false alarm here means a melanoma flag on a lesion with a different diagnosis, which can include another skin cancer. Melanoma sensitivity is the proportion of melanomas flagged. The study team recorded skin tone on a six-category scale from 0 (very dark) to 5 (very light), distinct from Fitzpatrick skin types. We grouped adjacent categories before scoring. [MILK10k study documentation](https://challenge.isic-archive.com/landing/milk10k/)

| Skin-tone group | Correctly unflagged / non-melanomas | Specificity (95% CI) | Detected / melanomas | Melanoma sensitivity (95% CI) |
|---|---:|---:|---:|---:|
| Darker (0–1) | 30/65 | 46.2% (34.6–58.1%) | 14/15 | 93.3% (70.2–98.8%) |
| Middle (2–3) | 2,368/2,976 | 79.6% (78.1–81.0%) | 262/288 | 91.0% (87.1–93.8%) |
| Lighter (4–5) | 868/1,198 | 72.5% (69.9–74.9%) | 97/106 | 91.5% (84.6–95.5%) |
| **Overall** | **3,266/4,239** | **77.0% (75.8–78.3%)** | **373/409** | **91.2% (88.1–93.6%)** |

Darker-group specificity was **26.3 percentage points lower** than lighter-group specificity (95% CI for the deficit 14.0 to 38.1 points, two-sided Fisher exact *p* = 0.000016). Darker-group melanoma sensitivity was **1.8 points higher** on these cases, with a 95% CI spanning **21.7 points lower to 10.6 points higher** (two-sided Fisher exact *p* = 1.00). The rate intervals use the Wilson method. The intervals for differences use the Newcombe-Wilson method. [Complete aggregate results (JSON)](v01_milk10k_skin_tone_20261129.json)

| Individual tone | Correctly unflagged / non-melanomas | Specificity (95% CI) | Detected / melanomas | Melanoma sensitivity (95% CI) |
|---|---:|---:|---:|---:|
| 0 (very dark) | 2/3 | 66.7% (20.8–93.9%) | No melanomas | Cannot estimate |
| 1 | 28/62 | 45.2% (33.4–57.5%) | 14/15 | 93.3% (70.2–98.8%) |
| 2 | 125/297 | 42.1% (36.6–47.8%) | 103/110 | 93.6% (87.4–96.9%) |
| 3 | 2,243/2,679 | 83.7% (82.3–85.1%) | 159/178 | 89.3% (83.9–93.1%) |
| 4 | 635/872 | 72.8% (69.8–75.7%) | 80/85 | 94.1% (87.0–97.5%) |
| 5 (very light) | 233/326 | 71.5% (66.3–76.1%) | 17/21 | 81.0% (60.0–92.3%) |

Specificity varied within the grouped results. Category 2 had 42.1% specificity and category 3 had 83.7%. Category 3 supplied 2,679 of the middle group's 2,976 non-melanomas. All 15 darker-group melanomas came from category 1.

## Diagnosis mix and training representation

The diagnoses differed across tone groups. For example, basal cell carcinoma accounted for 20/65 darker-group non-melanomas (30.8%) and 648/1,198 lighter-group non-melanomas (54.1%). In 59 prespecified pairs of non-melanomas matched on the exact biopsy diagnosis, the model correctly left 26/59 darker and 36/59 lighter lesions unflagged. The darker group's specificity was 16.9 points lower in these pairs (44.1% versus 61.0%, exact two-sided McNemar *p* = 0.11). This smaller comparison is consistent with a gap, but its size is uncertain.

The v0.1 evaluation held the weights, training history and decision threshold fixed. The cause of the observed specificity gap remains unresolved. In a separate experiment with a development checkpoint, substituting diagnosis-matched darker-tone training cases improved darker-group specificity in both training orders. The gain varied, and both mixed-training runs missed additional melanomas overall compared with their lighter-only counterparts. [Development experiment and counts](skin_tone_representation_20261127.md)

Stanford researchers studied detection of skin malignancy in biopsy-confirmed clinical photographs from the Diverse Dermatology Images dataset. They found poorer discrimination on darker skin and reported that fine-tuning on diverse images narrowed the gap in ROC-AUC, which measures performance across decision thresholds. Our estimates describe melanoma detection on dermoscopic images at the single threshold distributed with v0.1. [Daneshjou et al., *Science Advances* (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9374341/)

## Other eligible cases

- **Melanoma metastases.** The model detected 2/12 biopsy-confirmed cutaneous metastases (16.7%, 95% CI 4.7–44.8%). Including them alongside primary melanomas gave 375/421 detected (89.1%). Nine metastases were in the middle group and three in the lighter group.
- **Clinical assessment.** Among 206 lesions labeled non-melanoma solely by one contributor's clinical assessment, specificity was 7/27 (25.9%) in the darker group, 54/136 (39.7%) in the middle group and 9/43 (20.9%) in the lighter group. This cohort used a different diagnostic reference, contained no melanoma, and showed a different darker-versus-lighter pattern.
- **Earlier project subset.** On the 4,567 biopsy-confirmed lesions used in earlier development analyses, the released model had 44.1% darker-group and 72.1% lighter-group specificity. The primary analysis above also includes 81 confirmed non-melanomas with a known binary outcome and no matching auxiliary training class.

## How the evaluation was run

We used the dermoscopic image from each eligible lesion in the public 5,240-lesion MILK10k collection. We excluded 356 lesions for suspected image overlap or duplication, nine more for unresolved binary diagnoses, seven more for image alteration, 208 more for lacking histopathology and 12 confirmed metastases. The overlap screen checked the released checkpoint's documented training lineage. MILK10k lacks patient identifiers, so repeated patients could not be identified. The confidence intervals assume independent lesions. This collection has also informed earlier project development. [MILK study team, ISIC Archive](https://api.isic-archive.com/doi/milk10k/)

The SHA-256 hashes of the release ZIP and its checkpoint matched the published asset and manifest. We scored each image at batch size one using the released eight-view inference procedure, unknown patient metadata and the published 0.1 alert threshold for every tone. Ten direct calls to the published prediction function within the same process reproduced the saved scores exactly. [Release inference settings](../models/model_manifest.json)

To check whether GPU numerical variation near the cutoff could affect the comparison, we launched the predictor in a fresh process on all 42 lesions within 0.005 of the threshold and 10 additional controls, then repeated the four closest cases. Across launches, two category-3 basal cell carcinomas crossed the cutoff. The tables report the original full run. Substituting the 52 fresh predictions changed overall specificity from 77.05% to 77.02% and middle-group specificity from 79.57% to 79.54%. The darker-versus-lighter comparison and all melanoma detection counts held across these checks.
