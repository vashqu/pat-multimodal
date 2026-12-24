# Manuscript review: open items

Items found while reviewing version 1 (`paper/main.tex`). The "Version 2" line under each heading says what was done in `paper_v2/`; the text below it is the original item.
`paper/review.md` is unchanged. Append new items at the bottom.
Status: OPEN / DONE / DEFERRED.

---

## R1. Contributions list: drop "fully disclosed analysis record" (DONE)

**Version 2:** The third bullet is gone. The disclosure is in "What was pre-specified" (Section 5), Limitations and Appendix P.

- Where: `main.tex`, the "Our contributions are" list in the Introduction (third bullet).
- Issue: it describes how the work was done, not a finding a reader can use. Listing it next to the benchmark and the
  residualisation analysis makes it look like a selling point and draws attention to the loosened gate.
- Fix: remove the third bullet. Keep the disclosure in the "Analysis record" paragraph and in Limitations, or move it
  to a short "Analysis transparency" paragraph in Methods that points to the plans, amendments and log.

## R2. "Every deviation" claim needs checking (DONE)

**Version 2:** The text says "main departures" and points to the full log. Appendix P lists them and the status of every analysis.

- Where: contributions bullet ("frozen plans, amendments, and every deviation") and "Section~\ref{sec:limitations}
  lists all deviations" in the Analysis record paragraph.
- Issue: strong claim. Not yet checked against `docs/IMPLEMENTATION_LOG.md` and `docs/SPEC_DEVIATIONS.md`
  (e.g. plan C amendments 3 and 3b live only in the implementation log).
- Fix: verify every deviation is listed, or soften the wording ("the main deviations"; "the full log is in the
  supplement").

## R3. Sharpen contribution 2 (residualisation) (DONE)

**Version 2:** Contribution 2 states linear, exploratory, one cohort, depression only. Contribution 1 says that such baselines are rare.

- Where: contributions list, second bullet.
- Fix: state the scope in the bullet itself: linear, exploratory (post hoc), one cohort, depression only.
  Optionally say in bullet 1 that routine-data baselines are rare in the wearable literature (the reason it matters).

## R4. Missing-value sentence for handcrafted features (DONE)

**Version 2:** Unchanged result, shorter sentence (Section 4). The optional run with missing indicators was not done.

- Where: `main.tex`, end of the handcrafted-features paragraph (was "Missing values are imputed within fold.").
- Done: replaced with the depression-cohort figures (1.5% of cells; 363/4,420 = 8.2% of participants with at least
  one missing value, mostly sleep-window features), training-fold median imputation in LR without indicators,
  native missing handling in gradient boosting. Recomputed on the exact TaskView cohort (n = 4,420, 423 events),
  46 primary features.
- Still open:
  - Figures are depression-only. Either say so (already does) or compute them per task if the sentence should
    cover all five tasks.
  - Optional sensitivity: `l3_act__lr` with `add_missing_indicators: true`. The missing sleep-bout features are
    structural ("no clear main sleep bout"), and a reviewer may ask whether median imputation hides that signal.
    Not run.

## R5. PAT-M omitted without a reason (DONE)

**Version 2:** PAT-M is in Methods, Table 1, Figure 2 and Appendix C and D, with paired contrasts from the stored predictions (first penalty grid, marked a). It was not part of the covariate steps, the
  removal of covariate information, the decoding or the 2011-12 check; Limitations says so.

- Where: `main.tex` PAT embeddings paragraph ("Sizes were S ... and L ...").
- Facts:
  - PAT-M was part of the design (`sizes_embed: [S, M, L]`, schedule group `probes_ML`) and was run in GPU
    Session B for all five tasks (`l4_probe_M__lr`, `l4_probe_tab_M__lr`, `l5_ft_M`).
  - No document gives a reason for leaving it out. Plan A (post hoc) compares only PAT-L; plan C lists PAT-M as out
    of scope without a reason.
  - **Inconsistency:** the Arms list already says "fine-tuned PAT (S, M, L)", while the PAT paragraph says sizes
    were S and L.
- Depression numbers (mean within-fold AUROC, p_cal; probes 5 repeats, fine-tunes repeat 0; recomputed from saved
  predictions, S/L/HAND match the paper to 3 decimals):

  | Arm | HAND | PAT-S | PAT-M | PAT-L |
  |---|---|---|---|---|
  | Activity alone | 0.616 | 0.602 | 0.625 | 0.655 |
  | On top of L2 (L2 alone 0.772) | 0.771 | 0.773 | 0.772 | 0.776 |
  | Fine-tuned (repeat 0) | – | 0.603 | 0.626 | 0.645 |

  Repeat-0 interval for the M probe: 0.627 [0.601, 0.653]. No paired contrast for M exists.
- Fix (deferred by user, "add later"): one sentence in the PAT paragraph that M was run and lay between S and L,
  plus the full M row for all five tasks in the supplement. Fix the S/L vs S/M/L inconsistency at the same time.
  Paired intervals for M would need a new bootstrap contrast run.

## R6. Cite the NHANES 2013–14 routine-data ML depression paper (BMC MIDM 2025) (DONE)

**Version 2:** Cited in the Introduction for what routine data alone can predict. No claim about boosting, and no comparison of AUROCs.

- Paper: "Prediction of depressive disorder using machine learning approaches: findings from the NHANES",
  BMC Med Inform Decis Mak 2025. DOI 10.1186/s12911-025-02903-1 (PMID 39962516, PMC11834192). Not in `refs.bib`
  yet; take author list from the DOI record.
- Why cite: same cycle (NHANES 2013–14), same outcome (PHQ-9 >= 10), routine variables only (demographics, SES,
  exam, labs, questionnaire), no wearable data. Its top predictors (income-to-poverty ratio, sex, hypertension,
  cotinine, BMI, education, glucose, age, marital status, eGFR) overlap with our L2 block and with the covariates
  activity encodes (C1). It directly supports our framing that routine data already predict depression.
- Where:
  - Related work, end of the wearable-FM paragraph, or a new short paragraph "Routine-data prediction of
    depression": routine-data models exist in the same cohort, yet wearable FM papers rarely compare against them.
  - Discussion: our routine-data LR (0.772, 25-fold repeated CV) vs their best AUC 0.69 is not a like-for-like
    comparison (different variables, split, sampling), so mention only qualitatively if at all.
- Careful with the claim "XGBoost was best": in their Table 2 XGBoost AUC 0.69 (0.63–0.75) vs LR 0.66 (0.59–0.72)
  on one 80/20 split, with overlapping intervals and no paired test. Random undersampling to balance classes and
  LASSO/imputation appear to precede the split. Do not cite it as evidence that boosting beats LR.

## R7. Justify gradient-boosted trees as secondary, LR as primary baseline (DONE)

**Version 2:** One sentence in Section 4. Appendix I compares the stack, the fusion model and the trees with logistic regression. No tuned-tree run was done.

- Question raised: is it OK to use gradient-boosted trees for the baseline, given R6 reports XGBoost as best?
- Answer: yes. LR is the primary routine-data baseline; HGB is secondary. In our data LR beats HGB in every task
  (depression 0.772 vs 0.750, same splits, 5 repeats; FINDINGS §7), so using LR as primary is supported by our own
  evidence, not only by convention.
- Gap a reviewer may raise: HGB uses fixed hyperparameters (`max_depth 3, lr 0.05, max_iter 500,
  l2_regularization 1.0, min_samples_leaf 30`, early stopping) while LR's C is tuned by nested CV. A reviewer could
  call the boosted baseline under-tuned.
- Fix:
  - Add one sentence in Methods: HGB settings were fixed a priori with early stopping, and LR was the stronger
    baseline in every task.
  - Note that C3/C4 were registered against HGB, so the stack and L7 sit below the LR baseline in point estimate
    (already descriptive in FINDINGS §7; check the paper says this).
  - Optional: a small tuned-HGB sensitivity (grid over depth / learning rate / min leaf) for depression only.

## R8. Questionnaire-only residualisation (DONE)

**Version 2:** Answered by the covariate steps (Section 6.2): at step 3 all 17 variables come from questionnaires, and no gain is demonstrated for depression from there on. The residualisation on questionnaire
  variables only was not run.

- Question raised: how much of the activity signal is shared with easy-to-collect questionnaire covariates only
  (no labs or exams)?
- Current evidence: single-group variants only (C2_variants.csv). Demographics +0.004 to +0.011, SES −0.011 to
  −0.049, tobacco+substance −0.023 to −0.038, vs −0.072 to −0.108 for all L2. Groups overlap, so these do not add.
- Caveats for the write-up:
  - The tobacco block includes serum cotinine (a lab value), so "behav" is not purely questionnaire.
  - Self-reported medical history sits inside `res_health` with labs and exams and cannot be separated.
  - The substance block is alcohol and drug use, not antidepressants; prescription files are forbidden sources for
    the depression task, so medication use is not in L2.
- Fix (if wanted): add a `res_questionnaire` variant (demo + ses + smoking status + substance + medical) to
  `GROUPS` in `pat_mm/exploratory_c.py` and rerun on Colab CPU (about 1 h). Would need a plan-C amendment, since it
  was not pre-specified.

## R9. Keep the "Analysis record" paragraph in Evaluation protocol, but rewrite it (DONE)

**Version 2:** Rewritten as "What was pre-specified" (Section 5): what was fixed first, what came later, where the record is.

- Where: `main.tex`, Evaluation protocol, `\paragraph{Analysis record.}`.
- Decision: keep it in the protocol. It is the only place in Methods that says which analyses were pre-specified.
  Without it, the Inference paragraph reads as if the labelling rule ("evidence / uncertain / no demonstrated
  difference") was pre-specified, and it was not.
- Rewrite so it does three things, in this order:
  1. What was pre-specified: tasks, arms, splits, estimand, the five-contrast primary family and Holm correction.
  2. What was specified after the primary results were read: the two-criterion labelling rule, all PAT-L
     comparisons, the residualisation study (C1–C3, DiD), the temporal check. Each was frozen in a written plan
     before it was run.
  3. Where to find the record: plans, amendments and implementation log in the supplement.
- Cut: "frozen with cryptographic hashes" (move to supplement) and "lists all deviations" (see R2).
- Avoid duplicating Limitations: Methods says *what* was post hoc; the Limitations bullet says *why it matters*.
- Optional: move it to the top of Evaluation protocol, or merge it into the Inference paragraph right after the
  labelling rule, so the post hoc status sits next to the rule.

## R10. Abstract presents post hoc results without saying so (DONE)

**Version 2:** Abstract: "All further results are exploratory". The Introduction, Q4 and the Conclusion say the same.

- Where: abstract.
- Issue: the PAT-L vs handcrafted result (+0.039) and the residualisation result (70–85%, DiD) are both exploratory
  (plan A, plan C, written after the primary results were read), but the abstract presents them alongside the
  pre-specified results. The PAT-L comparison is the abstract's first headline number.
- Fix: one word or clause, e.g. "In exploratory analyses, PAT-L embeddings outperformed ..." and "In an exploratory
  residualisation analysis, ...". Check the Introduction Q1–Q4 answers and the Conclusion the same way.

## R11. Figure 3 (paired contrasts) feels redundant (DONE)

**Version 2:** Option 1 in a new form: Table 1 holds the AUROCs, Figures 2 and 3 the contrasts, Appendix D all contrasts with intervals and labels.

- Where: `main.tex`, `fig:contrasts` (`figures/fig3_contrasts.pdf`), Results Q1/Q2.
- Concern (user): it does not add much.
- Note before cutting: Figure 3 is the only place that shows the inference (paired CIs and the two-criterion
  labels) for all five tasks. Figure 2 shows point estimates only, and its caption points to Figure 3 for
  inference. The full contrast table (`app:tables`) is still a `\todo`, so cutting Figure 3 now leaves most
  secondary-task CIs unreported.
- Options:
  1. **Recommended:** keep the contrasts figure as the main Results figure and turn Figure 2 into a compact
     AUROC table (point estimates are easier to read as numbers anyway). Simplify Figure 3: drop the fill legend
     in favour of the CI itself, and visually separate the exploratory PAT-L rows (1, 4, 5) from the registered
     rows (2, 3) instead of explaining it only in the caption.
  2. Keep Figure 2, move Figure 3 to the supplement, and add a main-text table of the key contrasts with CIs and
     labels (depression in full; secondary tasks the rows the text cites).
  3. Keep both as they are; trim the Results bullets that repeat the figure.
- Whatever is chosen, the full contrast table in `app:tables` needs to be generated.

## R12. Decision-curve analysis is in the paper only as two vague bullets (DONE)

**Version 2:** Methods sentence with the thresholds and why, numbers and the sleep-abnormality exception in Section 6.2, figure and full table in Appendix M. The numbers above are from the first grid;
  version 2 uses the extended grid.

- Where: `main.tex` Results Q2 ("Decision-curve analysis ... agreed with these results"); no Methods text, no
  figure, no table.
- What exists: exploratory analysis A2 (plan A, post hoc), `outputs/exploratory_a_v1/A2_decision_curves.csv`
  (curves, thresholds 0.02–0.30) and `A2_delta_net_benefit.csv` (ΔNB vs `l2_tab__lr` at prespecified thresholds
  0.05 / 0.10 / 0.20, 10k conditional bootstrap, Holm over 60 rows). Write-up: `docs/EXPLORATORY_A_RESULTS_2026-12-21.md` §A2.
- Key numbers (depression, ΔNB vs L2 alone, net true positives per participant):
  - activity only: handcrafted −0.009 / −0.025 / −0.018 at t = 0.05 / 0.10 / 0.20, all Holm p = 0.006;
    PAT-L −0.005 / −0.021 / −0.017 (Holm 0.12 / 0.006 / 0.006; all CIs below 0).
  - activity + L2: handcrafted −0.000 / −0.002 / +0.001; PAT-L +0.000 / +0.000 / +0.001; all CIs include 0.
  - secondary: abnormal sleep gains at t = 0.20 (handcrafted +0.008, Holm 0.017; PAT-L +0.014, Holm 0.006) and
    t = 0.10 (PAT-L +0.005, Holm 0.013); SSRI +0.004/+0.005 at t = 0.10, Holm ≥ 0.09.
- Issues:
  1. Not described in Methods: thresholds, arms, reference model, bootstrap and its limitation (conditional on
     fitted scores, training variability excluded), Holm family.
  2. Not marked exploratory (part of plan A, written after the primary results were read). Add to R9 list.
  3. "Clinically relevant thresholds" is undefined; say 0.05, 0.10 and 0.20 and why (screening range around a ~10%
     prevalence).
  4. No numbers or figure, so a reader cannot check "agreed".
- Fix:
  - One Methods sentence (thresholds, reference, bootstrap, Holm, exploratory).
  - Results: replace the bullets with the depression numbers above and the abnormal-sleep exception.
  - Supplement: decision-curve figure from `A2_decision_curves.csv` (depression panel at least, treat-all /
    treat-none shown) plus the ΔNB table.

## Open for version 2

- **Repository link (closed 2026-12-24).** The red TODO is gone. The Reproducibility statement points to the anonymised supplementary material and says that the complete repository will be released on
  GitHub upon acceptance. The ZIP is `outputs/submission/supplementary_material.zip`; `scripts/35_make_supplement.py` builds it from a fixed file list and stops if it finds a name. Run it again after any
  change to the packed files. The sources of its README and licence are in `paper_v2/supplement/`.
- **Plans in the release (closed 2026-12-24).** Plans, amendments, log and deviations are in the ZIP. Not in it: result write-ups with first-grid numbers, `PLAN.md`, `RESOLUTION_LEDGER.md`, notebooks, bundle
  scripts, the implementation guide, part A6 of plan A, version 1, and the predictions that `scripts/31` does not read.
- **At submission (needs the author).** TMLR reopens on 2027-01-04. Upload `paper_v2/main.pdf` and the ZIP (limit 100 MB). Every author needs a complete OpenReview profile, and the author list is fixed after
  submission. Do not link the GitHub repository; keep it private until the decision.
- **After acceptance (needs the author).** Camera-ready: `\usepackage[accepted]{tmlr}`, author names, and the repository link in the Reproducibility statement. GitHub: `.gitignore` leaves out `docs/`, `outputs/`,
  `*.npz` and `*.parquet`, so plans, splits and predictions need another place (Zenodo gives a DOI); `README.md` still describes the state of 2026-12-21; `requirements.lock.txt` lists `pat_mm==0.1.0`,
  which is this project itself; remove that line, as the ZIP does, because the install command in `README.md` would look for it online.
- **Section 6.2 and Holm correction (closed 2026-12-24).** Six labels of evidence in the covariate steps do not hold after Holm correction. Section 6.2 now says so and points to Appendix E.
- **Analyses that exist only for the first penalty grid (closed: the author decided on 2026-12-24 not to run them again).** Marked a in the paper: PAT-M, residualisation on single covariate groups and on noise, the decoders of the binary covariates, the
  outcome model on decoded covariates, and the 2011-12 models. None of the 130 contrasts that were run with both grids changed its label.
  The single-group results of handcrafted features (Figure 6) are the ones most likely to move: they chose the smallest penalty value in 23 to 25 of 25 folds. The text and the caption of
  Figure 6 say so, and the claim is made for PAT-L only.
- **One last digit differs from version 1.** Upper limit of PAT-L's lead in the model on decoded covariates: 0.043 in version 1 (Results), 0.042 in version 2. The stored value is 0.04246, so
  version 2 is right.
