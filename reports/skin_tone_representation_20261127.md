# Does skin-tone representation affect false melanoma alerts?

In this November 27, 2026 development experiment, pathology-matched darker-skin
training examples helped the model correctly clear more darker-skin non-melanomas.
The change also introduced melanoma misses elsewhere. We retained the original
natural-sampling development reference. The downloadable v0.1 model has a
different training history and inference procedure. [Released model card](../MODEL_CARD.md)

## Why we tested this

Daneshjou and colleagues found that skin-malignancy classifiers had poorer
discrimination on darker skin in biopsy-confirmed clinical photographs. Training
with both lighter and darker examples narrowed the gap in ROC-AUC, a measure of
how well the models ranked malignancies across alert thresholds. We tested
whether changing the dermoscopy training examples could reduce
false melanoma alerts at a fixed threshold while preserving melanoma detections.
[Daneshjou et al., *Science Advances* (2022)](https://doi.org/10.1126/sciadv.abq6147)

## What changed in training

Both arms started from the same EfficientNetV2-B1 development checkpoint and
shared 74 lighter-skin examples. The other 74 training slots contained either
lighter- or darker-skin lesions, matched one-to-one on the exact biopsy
diagnosis (59 non-melanomas and 15 melanomas in each set). Both arms updated the
same convolutional layers and melanoma output layer with the same labels, loss
weights, training order and examples from the original training set.

MILK10k categories 0–1 defined the darker group and 4–5 the lighter group.
Five-fold evaluation held out each lesion and its matched partner together.
The repeat changed training order and reused the same evaluation cases. All
figures below use the prespecified development alert threshold of 0.014498811.
A false alarm means flagging a non-melanoma as melanoma. Non-melanoma includes
other skin cancers. [MILK study team, ISIC Archive](https://api.isic-archive.com/doi/milk10k/)

## Results at the fixed threshold

| Evaluation outcome | Starting model | Primary, lighter only | Primary, mixed | Repeat, lighter only | Repeat, mixed |
|---|---:|---:|---:|---:|---:|
| Specificity on 59 darker-skin non-melanomas | 6.8% | 11.9% | 25.4% | 13.6% | 18.6% |
| False alarms on those 59 lesions | 55 | 52 | 44 | 51 | 48 |
| Misses among 15 darker-group melanomas | 0 | 0 | 0 | 0 | 0 |
| False alarms among all 4,158 MILK non-melanomas | 2,946 | 1,895 | 2,039 | 2,149 | 2,019 |
| Misses among all 409 MILK melanomas | 3 | 15 | 18 | 9 | 11 |
| False alarms among 1,987 original scored development non-melanomas | 756 | 665 | 644 | 811 | 865 |
| Misses among 145 original scored development melanomas | 1 | 6 | 5 | 2 | 2 |

The primary mixed arm corrected eight darker-group false alarms and introduced
none (13.6 percentage points higher specificity, two-sided paired exact
*p* = 0.0078). The repeat corrected three and introduced none (5.1 points,
*p* = 0.25). On the 59 matched lighter partners the same substitution added
three net false alarms in the primary run and removed eight in the repeat.
A larger benefit on darker skin therefore depended on training order.

The overall melanoma counts conceal individual changes. Against lighter-only
training, the primary mixed arm newly missed seven melanomas and recovered
four. The repeat newly missed six and recovered four. The aggregate file also
includes the secondary analysis using thresholds set separately on calibration
melanomas and the paired uncertainty intervals. [Aggregate results (JSON)](skin_tone_representation_20261127.json)

## What users can conclude

Representation in fine-tuning influenced specificity on these darker-skin
lesions. Among non-melanomas, the starting model flagged 55/59 darker cases
and 915/1,170 lighter cases overall. When we compared the same 59 darker cases
with their exact-pathology-matched lighter partners, the counts were 55/59 and
54/59. The apparent gap depends on the diagnoses in the comparison.

Skin tone was unrecorded in the starting model's training manifest. The study
therefore cannot quantify original underrepresentation or attribute its false
alarms to that cause. MILK lacks usable patient identifiers, the darkest single
category had no eligible melanomas, and the cohorts have informed development.
Performance on new patients, including sensitivity in the darkest category,
remains unestablished.
