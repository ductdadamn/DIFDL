# Quag - Report Review and Proposed Revisions

Status: Proposed changes for team review.

## 1. Technical corrections

- BG-SRM uses a log-ratio of stabilized square-root
  dispersion, not a direct log-ratio of dispersion.
  Synchronize equations with src/model/srm.py at 1e73038.
- The recovered M2c checkpoint records saturation
  thresholds of 1.0 and 254.5. Please reconcile these
  with model naming and the ablation tables.
- Frozen cfg.py retains init_S = 0. The hybrid loader
  independently applies JPEG augmentation from Epoch 1.

## 2. Proposed structural improvement

Retain the existing five-chapter structure and the
ADCD-Net + BG-SRM main narrative.

Keep Section 4.5 concise, following the supervisor's
requested length of 0.5-1 page.

Subject to team approval, add a supplementary appendix
dedicated to the independent MEF-Net investigation:

1. Architecture diagram and design motivation.
2. Receipt-only development protocol.
3. Architecture selection and ablation experiments.
4. Generator-specific localization results.
5. JPEG and photometric robustness comparisons.
6. Statistical uncertainty and comparison limitations.
7. Reproduction instructions and artifact provenance.

This preserves the main report's focus while documenting
the independent experimental contribution in sufficient detail.

## 3. Interpretation

M2c remains the stronger overall model on the official
benchmark. MEF-Net shows complementary strengths on
seen removal generators and simulated uneven illumination.

Avoid universal robustness or architectural superiority
claims because the training and inference pipelines differ.

## 4. Limitations

- Photometric distortions are simulated.
- Independent external validation remains incomplete.
- M2c uses a single trained checkpoint.
- MEF-Net V4 aggregates three training seeds.
- Source-cluster bootstrap intervals do not fully
  characterize training variability.
- MEF-Net checkpoints are currently unavailable to Quag
  following loss of server access.
- Archived results and evaluation scripts remain available.
- No additional robustness experiments are claimed.

## 5. Provenance

Official benchmark: 1e73038.
MEF-Net V4 final artifacts: branch Zang, commit 711dd40.
Commit 2eff0ba does not supersede these V4 results.

Repository: https://github.com/ductdadamn/DIFDL

## 6. Requested team decisions

- Approve or reject the supplementary MEF-Net appendix.
- Confirm corrected BG-SRM equations.
- Confirm M2c saturation threshold metadata.
- Agree on the final scope of comparative claims.
- Review consistency with the conclusion and limitations.

No other members' assigned LaTeX sections were modified.