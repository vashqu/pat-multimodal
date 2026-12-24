# Manuscript review: open items

Items found while reviewing `paper/main.tex`. Append new items at the bottom; fix them after the review is finished.
Status: OPEN / DONE / DEFERRED.

---

## R1. Contributions list: drop "fully disclosed analysis record" (OPEN)

- Where: `main.tex`, the "Our contributions are" list in the Introduction (third bullet).
- Issue: it describes how the work was done, not a finding a reader can use. Listing it next to the benchmark and the
  residualisation analysis makes it look like a selling point and draws attention to the loosened gate.
- Fix: remove the third bullet. Keep the disclosure in the "Analysis record" paragraph and in Limitations, or move it
  to a short "Analysis transparency" paragraph in Methods that points to the plans, amendments and log.

## R2. "Every deviation" claim needs checking (OPEN)

- Where: contributions bullet ("frozen plans, amendments, and every deviation") and "Section~\ref{sec:limitations}
  lists all deviations" in the Analysis record paragraph.
- Issue: strong claim. Not yet checked against `docs/IMPLEMENTATION_LOG.md` and `docs/SPEC_DEVIATIONS.md`
  (e.g. plan C amendments 3 and 3b live only in the implementation log).
- Fix: verify every deviation is listed, or soften the wording ("the main deviations"; "the full log is in the
  supplement").

## R3. Sharpen contribution 2 (residualisation) (OPEN)

- Where: contributions list, second bullet.
- Fix: state the scope in the bullet itself: linear, exploratory (post hoc), one cohort, depression only.
  Optionally say in bullet 1 that routine-data baselines are rare in the wearable literature (the reason it matters).

## R4. Missing-value sentence for handcrafted features (DONE)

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

## R5. PAT-M omitted without a reason (OPEN)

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

## R6. Cite the NHANES 2013–14 routine-data ML depression paper (BMC MIDM 2025) (OPEN)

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

## R7. Justify gradient-boosted trees as secondary, LR as primary baseline (OPEN)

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

## R8. Questionnaire-only residualisation (OPEN, optional analysis)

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

## R9. Keep the "Analysis record" paragraph in Evaluation protocol, but rewrite it (OPEN)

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

## R10. Abstract presents post hoc results without saying so (OPEN)

- Where: abstract.
- Issue: the PAT-L vs handcrafted result (+0.039) and the residualisation result (70–85%, DiD) are both exploratory
  (plan A, plan C, written after the primary results were read), but the abstract presents them alongside the
  pre-specified results. The PAT-L comparison is the abstract's first headline number.
- Fix: one word or clause, e.g. "In exploratory analyses, PAT-L embeddings outperformed ..." and "In an exploratory
  residualisation analysis, ...". Check the Introduction Q1–Q4 answers and the Conclusion the same way.

## R11. Figure 3 (paired contrasts) feels redundant (OPEN, decide)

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

## R12. Decision-curve analysis is in the paper only as two vague bullets (OPEN)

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
