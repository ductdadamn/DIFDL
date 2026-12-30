# DIFDL Capstone Report (`report/` — English LaTeX)

This folder holds the **100% English** 5-chapter LaTeX capstone report (submission deadline: **12/01/2027**). All code, data, and benchmark numbers are frozen on `main` at tag **`v1.0-freeze`** (official benchmark commit **`1e73038`**).

---

## 1. Directory Structure & File Ownership

Edit **only** the file(s) assigned to you on branch `report` to avoid merge conflicts.

```text
report/
├── .latexmkrc                          # pdfLaTeX + BibTeX build config
├── main.tex                            # Master document (Viết)
├── preamble.tex                        # Packages, layout, macros (Viết)
├── references.bib                      # Shared BibTeX database (all; check % VERIFY:)
├── figures/                            # 300 DPI PNG/PDF figures (Mỹ + Zam)
│   ├── moc0_curves_report.png          # Copied from reproduce_adcd/
│   ├── moc1_curves_report.png          # Copied from results_moc1/
│   └── moc2_ablation_report.png        # Copied from results_moc2/
├── frontmatter/
│   ├── titlepage.tex                   # Cover page placeholder (to be configured)
│   ├── acknowledgements.tex            # Acknowledgements draft (Viết)
│   ├── abstract.tex                    # Complete English abstract (Viết)
│   └── acronyms.tex                    # Abbreviations & math notation (Viết)
└── sections/
    ├── ch1_introduction.tex            # Viết
    ├── ch2_background.tex              # Kiều
    ├── ch3_methodology.tex             # Wrapper only
    ├── ch3_1_dataset.tex               # Mỹ & Thiết
    ├── ch3_2_baseline_fixes.tex        # Viết & Quag
    ├── ch3_3_bgsrm.tex                 # Quag & Viết
    ├── ch4_experiments.tex             # Wrapper only
    ├── ch4_1_setup_repro.tex           # Zang & Zam
    ├── ch4_2_benchmark.tex             # Viết & Zam
    ├── ch4_3_ablation_stress.tex       # Viết & Zam
    ├── ch4_4_commercial_qual.tex       # Kiều, Mỹ & Thiết
    ├── ch4_5_mefnet_comparison.tex     # Quag & Viết (0.5–1 page auxiliary)
    ├── ch5_conclusion.tex              # Viết
    └── appendix.tex                    # Zang, Zam & Viết
```

---

## 2. How to Compile

- **Overleaf (recommended):** Upload/sync the `report/` folder, select compiler **`pdfLaTeX`**, and set `main.tex` as the main document.
- **Local TeX Live:**
  ```bash
  cd report
  latexmk -pdf main.tex
  ```
  Output PDF will be written to `report/build/main.pdf`.

Before generating the final submission PDF, switch `\todo` in `preamble.tex` to the silent definition (`\newcommand{\todo}[1]{}`) after all `[TODO: ...]` notes are resolved.

---

## 3. Standard Macros (Use Consistently)

Use the macros defined in `preamble.tex`:
- Models/modules: `\adcdnet`, `\bgsrm`, `\vanillasrm`, `\satguard`, `\trufor`, `\dtd`, `\catnet`, `\ffdn`, `\mefnet`, `\docres`, `\fph`, `\hcd`, `\ppe`
- Datasets/generators: `\doctamper`, `\tsroie`, `\findit`, `\lama`, `\sdonefive`, `\anytext`, `\tdtwo`
- Notation: `\taufull`, `\taucrop`, `\ocrmask`, `\muloc`, `\vloc`, `\vbg`, `\qf`

---

## 4. Authoritative Data Rules & Dec 21 Supervisor Checklist

1. **Benchmark numbers:** Use **only** `results_benchmark/` (commit **`1e73038`**). **Never** use legacy `beta 2026-12-12` numbers.
2. **Writing style:** Clear, natural academic English; avoid inflated or formulaic phrasing. Every technical explanation should reflect what the code actually does so all 7 members can defend it orally.
3. **Zero-shot `Unseen > Seen` (Section 4.2):** Explicitly explain all three measurable causes (all 5 sets unseen to ZS; 400 Removal samples in Seen; mask-size & JPEG QF95 vs PNG difference) and cite the `QF70` reversal (`T-SROIE > AnyText > TD-2`).
4. **`MEF-Net` positioning (Section 4.5):** Keep to **0.5–1 page** as an auxiliary answer to *"why not build a receipt specialist?"*. Describe it accurately as an **ImageNet-backbone (`ConvNeXt-Tiny`) receipt specialist without `DocTamperV1` forensic pretraining** — do **not** call it *"from scratch"*. Verify `origin/Zang` (`711dd40` / `2eff0ba`) if citing V4 CNF numbers.
5. **Exact math & honest limitations:**
   - Local dispersion in `src/model/srm.py` is $\mathrm{AvgPool}_{9\times 9}((r - \mu_{\mathrm{loc}})^2)$ in `float32` (do not call it "conventional local variance").
   - State that \bgsrm{} + truncation $[-3,+3]$ + $\ocrmask = 0$ **strongly suppresses** (does not eliminate) text edges.
   - Report honestly: Commercial Full-page failure (`AUC 0.20–0.64`), generator–operation confounding in training, `single-seed = 42` ablations, `+432` parameter difference vs `Vanilla SRM`, uneven illumination sensitivity.
   - Use *"no `source_id` overlap was detected across our split checks"* rather than absolute *"zero leakage"*, and do not call the test set an *"untouched holdout"*.
6. **BibTeX check:** Verify entries marked `% VERIFY:` in `references.bib` (`vanderlinden2023finditagain`, `tsroie_docprotocol`) against official publisher PDFs before submission.
