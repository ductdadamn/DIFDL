# MEF-Net Final Project Report

## Final model

MEF-Net V4 CNF is the selected architecture.
It combines a ConvNeXt-Tiny backbone, multiscale
visual features, global color normalization and
a forensic residual branch.

## Photometric robustness benchmark

Pixel-level F1 (%):

| Condition | MEF-Net V4 | ADCD-Net + BG-SRM (Moc2c) |
|---|---:|---:|
| Original | 80.91 | 87.61 |
| Uneven illumination | 63.85 | 42.77 |
| Color distortion | 75.76 | 85.59 |
| Contrast distortion | 79.49 | 86.07 |
| Combined distortion | 68.90 | 67.20 |
| Mean distortion F1 | 72.00 | 70.41 |

MEF-Net improves uneven-illumination F1 by 21.08
percentage points, with a paired source-cluster
bootstrap 95% CI of [18.05, 24.14].

## Interpretation

ADCD-Net + BG-SRM remains the stronger general
forgery localization model on the tested benchmark.

MEF-Net provides complementary illumination
robustness, rather than universal superiority.

The combined-distortion advantage is statistically
inconclusive. Significance of the mean distortion
advantage has not been established.

## V5 ablation

Local illumination normalization and a block-DCT
frequency branch were investigated.

Neither justified replacing V4 CNF under the
development validation protocol.

V5 is retained for experimental documentation only.

## Final checkpoints

Original server repository:
~/workspaces/difdl_ds/DIFDL

Selected checkpoints:
runs/mef_v4_campaign_fixed/confirm/CNF_seed42/best_epoch20.pt
runs/mef_v4_campaign_fixed/confirm/CNF_seed43/best_epoch20.pt
runs/mef_v4_campaign_fixed/confirm/CNF_seed44/best_epoch25.pt

The reported MEF-Net benchmark results aggregate
three independently trained seeds.

Checkpoints and datasets are stored separately
from Git.

## Reproduction

Training and evaluation scripts are under scripts/.
Archived numerical results are under results_mef/v4/.
V5 ablation results are under results_mef/v5/.

The frozen evaluator is preserved under
results_mef/v4/reproduction/eval_metrics.py.

For the original server layout, the evaluator is
expected at runs/evaluator_704285b/eval_metrics.py.

Reproduction requires the original manifests,
datasets, checkpoints and benchmark artifacts.

## Limitations

- Photometric distortions are simulated.
- Model preprocessing pipelines differ.
- Independent external validation is incomplete.
- Full reproduction on a fresh machine is not verified.
- No claim of universal robustness superiority is made.
