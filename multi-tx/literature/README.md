# Literature pool: MCvD localization, hitting distributions, estimation bounds

PDFs are not committed (copyright); this file is the index. "arXiv" = open copy
available; "need" = paywalled, to be added to the shared folder.

## A. Same problem: Tx localization with a spherical absorbing receiver

| Paper | Venue | Access | Why |
|---|---|---|---|
| Sonmez, Ozbey, Mantaroglu, Yilmaz, "Clustering-Guided Residual Neural Networks for Multi-Tx Localization in Molecular Communications" | IEEE Commun. Lett. 30, 862–866, 2026 (DOI 10.1109/LCOMM.2025.3650145) | arXiv 2511.08513 | Our paper. No bound or likelihood. |
| Yetimoglu, Avci, Akdeniz, Yilmaz, Pusane, Tugcu, "Multiple transmitter localization via single receiver in 3-D molecular communication via diffusion" | Digital Signal Processing 124, 103185, 2022 (Elsevier) | **need** | Direct predecessor (K-means / GMM / Bayesian mixture on hit positions). |
| Turan, Akdeniz, Kuran, Yilmaz, Demirkol, Pusane, Tugcu, "Transmitter localization in vessel-like diffusive channels using ring-shaped molecular receivers" | IEEE Commun. Lett. 22(12), 2511–2514, 2018 | **need** | Single-Tx localization, Yilmaz group. |
| S. Kumar, "Nanomachine localization in a diffusive molecular communication system" | IEEE Syst. J. 14(2), 3011–3014, 2020 | **need** | Single-Tx 3D localization. |
| F. Zabini, joint MC and sensing, 3D localization with ≥4 absorbing receivers, closed-form CRB | IEEE Trans. Mol. Biol. Multi-Scale Commun. (TMBMC), 2024 | **need** (author copy: cris.unibo.it) | Only closed-form 3D localization CRB found; count/time data, multiple Rx, single Tx. |
| Vakilipoor et al., "Estimation of Source Direction with Spherical Array Receiver in Molecular Communication" | IEEE ISMICT 2023 | **need** | Direction estimation on a sphere. |
| Miao, Zhang, Bao, "Levenberg–Marquardt method-based cooperative source localization in SIMO MCvD systems" | IEEE TMBMC 8(4), 2022 | arXiv 2203.08406 | Single-Tx, multiple Rx. |
| Erdönmez, Yilmaz, "Variance Based Transmitter Localization in Vessel-Like MC Channels" | 2026 | arXiv 2603.25213 | Distance from temporal variance. |

## B. Exact / approximate hit distribution on a sphere (angle + time)

| Paper | Venue | Access | Why |
|---|---|---|---|
| Bastug, Ozbey, Yilmaz, "Receiver-Surface Hit Patterns via Legendre Approximation for Molecular Signal Detection" | 2026 | arXiv 2609.12089 | Same Legendre likelihood (count + shape terms); coefficients fitted from particle sims (L = 10). Our `analysis/hitting_density.py` gives them exactly. |
| C. Betz, H. Gzyl, "Hitting spheres from the exterior" | Annals of Probability, 1994, pp. 177–179 | **need** (Project Euclid) | Exact hitting place/time law; cited by 2609.12089. |
| C. Yin, "The joint distribution of the hitting time and place to a sphere or spherical shell for Brownian motion with drift" | Stat. Probab. Lett. 42(4), 367–373, 1999 (Elsevier) | **need** | Exact joint law; check against our k_ℓ-ratio formula. |
| Akdeniz, Turgut, Yilmaz, Chae, Tugcu, Pusane, "Molecular Signal Modeling of a Partially Counting Absorbing Spherical Receiver" | IEEE Trans. Commun., 2018 | arXiv 1712.07435 | Approximate closed-form angle–time distribution (fitted factors). |
| Yilmaz, Heren, Tugcu, Chae, "Three-dimensional channel characteristics for molecular communications with an absorbing receiver" | IEEE Commun. Lett. 18(6), 929–932, 2014 | arXiv 1404.4496 | F_hit(t, d) used by the paper. |
| Koo, Lee, Yilmaz, Farsad, Eckford, Chae, "Molecular MIMO: From Theory to Prototype" | IEEE JSAC, 2016 | arXiv 1603.03921 | Hit positions on spherical receivers. |
| Lo, Lee, "Spatiotemporal First-Arrival Modeling and Parameter Estimation in Drift-Diffusion Molecular Channels" | 2025 | arXiv 2508.18680 | First-arrival position + time, Fisher information (planar boundary). |

## C. Estimation bounds and surveys

| Paper | Venue | Access | Why |
|---|---|---|---|
| Noel, Cheung, Schober, "Bounds on distance estimation via diffusive molecular communication" | IEEE GLOBECOM 2014 | arXiv 1404.3238 | Distance CRLB, single Tx, passive Rx. |
| Huang, Fang, Yang, "A Survey on Estimation Schemes in Molecular Communications" | Digital Signal Processing 124, 103163, 2022 | arXiv 2103.11564 | CRLB/HCRLB overview; all distance-only, count/time based. |
| Huang, Fang, Noel, Yang, "Parameter Estimation in a Noisy 1D Environment via Two Absorbing Receivers" | 2020 | arXiv 2004.13259 | CRLB with absorbing receivers (1D). |
| Lin et al., "High-accuracy distance estimation for molecular communication systems via diffusion" | Nano Commun. Netw. 19, 47–53, 2019 (Elsevier) | **need** (low priority) | Single-Tx distance. |
| Farsad, Yilmaz, Eckford, Chae, Guo, "A Comprehensive Survey of Recent Advancements in Molecular Communication" | IEEE Commun. Surveys Tuts., 2016 | arXiv 1410.4258 | Bounds only for capacity and synchronization. |
| Kuran, Yilmaz, Demirkol, Farsad, Goldsmith, "A Survey on Modulation Techniques in MCvD" | IEEE Commun. Surveys Tuts. 23(1), 2021 | arXiv 2011.13056 | No localization bounds. |
| Etemadi et al., "Abnormality Detection and Localization Schemes using MC Systems: A Survey" | IEEE Access, 2023 | arXiv 2207.06032 | Localization survey (sensing). |

## Gap found so far (arXiv + open web; IEEE Xplore full texts not yet checked)

* No Fisher information / CRB for Tx direction + distance from hit positions on a
  single absorbing sphere.
* No bound of any kind for multi-Tx localization.
* The exact Legendre coefficients of the hit density have not been used in a
  likelihood; 2609.12089 fits them from simulation, 1712.07435 approximates.
