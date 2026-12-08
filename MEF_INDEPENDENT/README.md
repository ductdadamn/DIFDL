# MEF independent — controlled DocTamper auxiliary-data experiment

Separate package: do not overwrite MEF_FULL_CYCLE, the existing manifest, group datasets, or ADCD-Net checkpoints. This is an independent MEF architecture (A0 default), initialized from ImageNet ResNet18 unless --random-init. No ADCD weights or OCR dependencies. No generators are added here; this measures the effect of DocTamper before creating more synthetic data.

## Design

- Original receipt train: 2,498 forged + 1,000 clean in the previously inspected manifest. Val: 755 receipt crops. Test: 1,176 old rows, file/decoded hash audit only; never used for predictions or selection.
- Default `matched`: all original receipt train plus 1,800 extra receipt draws with replacement; `hybrid`: same receipt train plus 1,800 distinct DocTamper TrainingSet records sampled afresh each epoch. Control extra draws match the DocTamper extras' clean/forged counts exactly. Both have 5,298 draws and 663 batches at batch 8 (including last partial batch), same architecture, seed, optimization and JPEG augmentation. This is a data-source contrast, not proof of generator invariance. Original arm optional (`--arms original matched hybrid`). With original arm the epoch budget is smaller and is not a controlled contrast against hybrid.
- Uses LMDB keys image-%09d, label-%09d, num-samples, zero-based indices as in DIFDL/Zang src/ds.py and src/ds_hybrid.py. Read-only, no export/copy of raw images. Nonzero mask convention follows group code; real encoding compatibility must be checked. DocTamper masks vanishing after resize are excluded from sampling, counted; this may bias against small masks. Exact decoded RGB checks reject sampled DocTamper records matching receipt val/test. No near-duplicate or cross-dataset original-source independence guarantee. Receipt audit checks source IDs, masks, duplicate paths and exact decoded hashes. AnyText/TD-2 names in development partitions blocked for the standard manifest. Additional manifests need independent provenance and test freeze verification.
- Applies JPEG QF65–100 uniformly to training images by default (one recompression, not BG-SRM's multi-JPEG pipeline); --no-jpeg disables for both arms. Selection by receipt validation macro forged-image F1; thresholds calibrated on validation. Same evaluation grid as MEF full cycle. Does not score DocTamper evaluation sets or held-out AI; separate independent final evaluation needed. Validation result alone is not generalization evidence. No new insertion training or per-type DocTamper balancing is implemented.
- Default 1 seed, 2 arms x 25 epochs. Add --seeds 42 43 44 for confirmation in a NEW output directory. Optional --arch A0..A7 to test a locked architecture. Do not change recipe/architecture while comparing the arms. Training plan pre-audits selected records for all epochs of each seed, so there is up-front I/O. Uses workers=0 to avoid LMDB multi-process problems.

## Server: existing conda environment, only within allowed project

Unzip the top-level MEF_INDEPENDENT folder into DIFDL. Do not install pip packages on server. Group server policy: user runs commands themselves; queue jobs, coordinate schedule, no competing GPU processes. Use `--check-only` to audit receipt files and try 16 LMDB records without training. Run CPU I/O checks within allowed usage and with consideration for existing jobs.

```
cd ~/workspaces/difdl_ds/DIFDL/MEF_INDEPENDENT
conda activate ~/workspaces/difdl_ds/envs/difdl
python -c 'import torch, torchvision, lmdb, numpy, PIL, sklearn; print("imports OK")'
python train_independent.py --manifest ../DIFDL_MEFNet_V1/MEFNet_V1/difdl_manifest.csv --dt-lmdb ../doctamper_root/DocTamperV1/DocTamperV1-TrainingSet --check-only
```

Queue example after agreeing with Nam on GPU time; do not submit duplicate jobs or modify 0002. `--stop-hour 17` is a cooperative cutoff with one-hour buffer ahead of 18:00. It checks before epochs, batches and evaluation; an ongoing operation can finish after the cutoff. No automatic requeue. Exit 75 means intentional pause (queue will mark failed). Requeue same command adding --resume on another permitted day. Worker settings may impose stricter limits. The server's time zone governs the cutoff. Confirm pretrained weights are cached/available within allowed storage before starting. Set TORCH_HOME to a permitted cache with existing weights if needed; no automatic dependency install.

```
python ../scripts/gpu_queue.py submit --owner quag --name mef_independent -- \
 /home/pc/workspaces/difdl_ds/envs/difdl/bin/python -u train_independent.py \
 --manifest ../DIFDL_MEFNet_V1/MEFNet_V1/difdl_manifest.csv \
 --dt-lmdb ../doctamper_root/DocTamperV1/DocTamperV1-TrainingSet \
 --out runs/independent --epochs 25 --batch 8 --size 512 --extra 1800 --seeds 42 --stop-hour 17
```

Local Windows: same Python script with absolute local manifest and LMDB paths and --batch 2, omit --stop-hour. Need locally accessible authorized datasets, correct matching CUDA torch/torchvision and lmdb, numpy, PIL, sklearn. No data or weights included; verify GPU memory locally. The original V1.1 batch smoke test does not establish memory usage of this real training run.

## Outputs and resume

`runs/independent_RESULTS_UPLOAD.zip` contains reports, sampling indices, hashes, metrics and histories, no raw images/checkpoints. Checkpoints kept in run directories. Atomic last/best checkpoints allow resume from last completed epoch (interrupted epoch restarts); same arguments, source, manifest, receipt content, DT LMDB size/mtime, planned sampled-content hashes and device required. LMDB size/mtime is not full content hash; sample plans verify selected content. Do not run multiple processes in same output folder. Resume not bitwise guaranteed on CUDA. If first epoch never finishes, restart it. Completed arms reused. For inference use best checkpoint with AblationNet(arch, pretrained=False), stored size and thresholds; original run.py infer is not compatible with this checkpoint schema.

## QC / limitations

Synthetic CPU test with mocked LMDB API, 8 receipt rows, 4 mock DocTamper entries, 2 extras, 64px, 1 epoch per arm, random init: both arms passed, 6 draws and 3 batches each, completed-arm resume passed. `python smoke_mock.py` repeats with temporary synthetic files; NOT for server GPU. Real LMDB, CUDA, pretrained download, interruption during an epoch, real metrics not verified. No scientific performance claims. No changes to shared repository.
