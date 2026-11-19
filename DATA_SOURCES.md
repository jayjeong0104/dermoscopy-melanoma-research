# Data and upstream provenance

Obtain images and annotations from the cited providers. Keep their attribution,
copyright notices, license links and any required description of changes with
the version you use. Provider terms can differ across releases of the same
images. The project shares research code and aggregate results. Source images,
split tables and per-lesion predictions stay outside this repository.

## Datasets used for the archived model and clean controls

| Source and attribution | Provider terms and version details |
| --- | --- |
| HAM10000. Philipp Tschandl, Cliff Rosendahl and Harald Kittler. Image credit to the ViDIR Group, Department of Dermatology, Medical University of Vienna. | The provider specifies attribution and noncommercial use. Consult the deposited file terms. [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) · [ISIC attribution guidance](https://challenge.isic-archive.com/data/#2018) · [dataset paper](https://doi.org/10.1038/sdata.2018.161) |
| BCN20000. Carlos Hernández-Pérez, Marc Combalia and colleagues, with images from the Department of Dermatology, Hospital Clínic de Barcelona. | The authors specify CC BY 4.0 for the standalone Figshare dataset. ISIC publishes separate CC BY-NC terms and attribution for its combined 2019 challenge training data. Use the terms for the actual distribution obtained. [Figshare](https://doi.org/10.6084/m9.figshare.24140028) · [dataset paper](https://doi.org/10.1038/s41597-024-03387-w) · [ISIC challenge data](https://challenge.isic-archive.com/data/#2019) |
| DERM12345. Abdurrahim Yilmaz, Sirin Pekcan Yasar, Gulsum Gencoglan and Burak Temelkuran. | The Harvard Dataverse V2 release specifies CC BY 4.0. Credit the dataset and retain the supplied image-level attribution. [Harvard Dataverse](https://doi.org/10.7910/DVN/DAXZ7P) · [dataset paper](https://doi.org/10.1038/s41597-024-04104-3) |

## Additional experimental and evaluation sources

| Source and project role | Provider terms |
| --- | --- |
| SIIM-ISIC 2020. International Skin Imaging Collaboration, Veronica Rotemberg and colleagues. Used in training experiments. | CC BY-NC 4.0. [Dataset](https://doi.org/10.34970/2020-ds01) · [authors' description](https://doi.org/10.1038/s41597-021-00815-z) |
| MILK10k. MILK study team, ISIC Archive, 2025. A development pilot used eligible dermoscopic cases from the published training collection. | The collection specifies CC BY-NC and attribution to the MILK study team. The paired clinical photographs and blind benchmark are separate from the pilot's fitting subset. [ISIC dataset and attribution](https://api.isic-archive.com/doi/milk10k/) |
| PH². Teresa Mendonça, Pedro M. Ferreira, Jorge S. Marques, André R. S. Marçal and Jorge Rozeira. Historical evaluation. | Research and education only. The provider prohibits redistribution and commercial use and requires citation of its 2013 paper, *PH² – A dermoscopic image database for research and benchmarking*. [Provider terms and citation](https://www.fc.up.pt/addi/ph2%20database.html) |
| HIBA. Hospital Italiano de Buenos Aires, María Agustina Ricci Lara and colleagues. Historical external evaluation and overlap checks. | The authors specify CC BY for images and annotations. Use the provider's attribution for the 2019–2022 collection. [ISIC collection](https://api.isic-archive.com/collections/251/) · [dataset paper](https://doi.org/10.1038/s41597-023-02630-0) |

The CC deeds explain [attribution](https://creativecommons.org/licenses/by/4.0/)
and [attribution with a noncommercial condition](https://creativecommons.org/licenses/by-nc/4.0/).

## Software and pretrained weights

- The EfficientNetV2-B1 backbone uses Keras. The clean development studies initialized from Keras ImageNet weights. The archived v0.1 checkpoint has a separate local training history described in the [model card](MODEL_CARD.md). See the [Keras backbone API](https://keras.io/api/applications/efficientnet_v2/) and [ImageNet access terms](https://image-net.org/download.php) when sourcing pretrained components or data.
- PanDerm was used in separate feature experiments. Siyuan Yan and colleagues specify CC BY-NC-ND 4.0 and noncommercial academic research use for the upstream model and associated code. Obtain it from the [PanDerm authors](https://github.com/SiyuanYan1/PanDerm#license).
- The packages in the [CPU requirements](requirements.txt) and [GPU requirements](requirements-gpu.txt) are installed separately. Preserve each package's license and applicable bundled notices if redistributing an environment. [TensorFlow license](https://github.com/tensorflow/tensorflow/blob/master/LICENSE) · [Keras license](https://github.com/keras-team/keras/blob/master/LICENSE)

Project code and checkpoint permissions are recorded in [Rights and permissions](LICENSE_STATUS.md).
