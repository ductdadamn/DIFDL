# MEF-Net V1 — DIFDL independent candidate
Graduation-project prototype, not a publication claim. Single RGB image -> binary mask + top-0.1% pooled image score. Independent of ADCD-Net.

## Architecture
- ImageNet ResNet-18 encoder (optional pretrained weights), multi-scale feature projection to stride 4, high-resolution RGB skip at stride 2.
- Forensic branch: three fixed grayscale SRM filters with clipping in pixel units, block 8x8 decoded-pixel DCT, learned CNN projection. DCT is NOT native JPEG coefficients.
- Peer branch: compare nonoverlapping 16x16 blocks with up to eight distant peers chosen by ink occupancy and mean brightness; median/MAD deviations of std, gradient, ink. This is a coarse text/style proxy, not OCR or explicit font recognition.
- Copy branch: maximum distant centered-pixel correlation and relative displacement from 16x16 blocks; excludes flat patches and immediate neighbors. Not robust to all rotations, resizing or sub-block offsets. Genuine repeated characters can trigger it. Matching is chunked, not fully geometric verification.
- Spatial softmax gating across projected visual/forensic/peer/copy features. Decoder + auxiliary boundary loss. Gate weights are not calibrated confidence or causal explanations.
- BCE + Dice + 0.2*boundary BCE. Image score uses top 0.1% pixels; threshold chosen using clean validation scores at <=5% empirical FPR; pixel threshold chosen by mean forged-image F1 on validation. Test thresholds frozen. Image score is NOT a calibrated probability or evidence of financial fraud.

## Environment (Windows/Linux)
Use a Python environment with a compatible PyTorch >=2.4 and torchvision pair. Install the GPU-specific wheels via https://pytorch.org/get-started/locally/ (do not replace the group's environment). Then `python -m pip install -r requirements.txt`.
Run `python smoke.py` and `python test_pipeline.py` (CPU, random/synthetic tensors; technical tests only).

## Data
Create a CSV using manifest_template.csv; use image and binary mask files (nonzero is positive), paths relative to the CSV or absolute. Use source_id shared by ALL variants of the same original across datasets. split=train/val/test, generator (e.g. lama, sd15, srnet, anytext, none), operation (e.g. removal, replacement, insertion, copy_move, splicing, clean). Clean rows may leave mask blank; clean training and clean+forged validation are mandatory. Use same source IDs/splits as DIFDL. CSV audit checks duplicate paths and source IDs spanning splits; cannot establish unseen duplicate images or correct IDs by itself. No dataset bundled, no automatic conversion of group-specific manifests. Prefer 512x512 crops; preprocessing only downsizes large images and pads top-left; padding excluded from losses and metrics. Larger full pages may lose small edits. No explicit generator-aware training or OCR yet.

## Train (GPU recommended)
From this directory:
```
python run.py train --manifest "D:/DIFDL/manifest.csv" --pretrained --epochs 10 --batch 2 --size 512 --out runs/v1
```
Alternatively PowerShell: `powershell -ExecutionPolicy Bypass -File .\RUN.ps1 -Manifest "D:\DIFDL\manifest.csv"`
`--pretrained` downloads ImageNet ResNet weights if not cached; no download tested here. Omit it only for a random-init diagnostic. GPU VRAM not measured. Reduce batch or image size if OOM; avoid different sizes for final controlled comparisons. `--branches rgb` or `--branches forensic` permits baseline ablations; `--fusion equal` compares ungated equal weights with adaptive. Keep data, seed and schedule identical. Avoid repeated test-driven tuning: use validation to choose settings and run final held-out benchmark only once architecture locked; the script outputs test metrics by design so do not inspect until settings locked.

## Inference
```
python run.py infer --checkpoint runs/v1/best.pt --image sample.png --out prediction
```
Outputs heatmap, mask, overlay and prediction JSON. Training writes best.pt, history.json, test_metrics.json (overall, generator and operation subgroups; AUC undefined when a subgroup has one class). For subgroup TPR compare to shared clean negatives; report FPR separately. Localization scores here are computed in preprocessed coordinates (not native resolution); use a common evaluation pipeline for official DIFDL comparison. Validate masks and source splits before training; match augmentation and training budget for controlled comparison. No claim of superior performance.

## Included validation
smoke_result.json: CPU forward/backward, optimizer step, all branch modes, 512 inference. pipeline_test.log: one-epoch synthetic train/val/test/checkpoint/inference. The toy scores are NOT evidence of real forgery detection. No real DIFDL data, checkpoint, pretrained weight verification or GPU benchmark was available. No changes to team GitHub.
