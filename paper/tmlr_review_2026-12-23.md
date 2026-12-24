# TMLR-style review

**Manuscript:** *Better Representations, Little Added Value: Wearable Foundation-Model Embeddings versus Routine Clinical Data in a Population Cohort*
**Version reviewed:** `paper/main.tex` (edited 23 Dec 2026), with the code, configs, plans and saved result files. `main.pdf` is older than `main.tex`, so rebuild it.
**Date:** 2026-12-23. No code or manuscript file was changed. No outcome model was fitted for this review.

**How to use this file**
- Major items are M1–M12, in order of how much they threaten acceptance. Minor items are m1–m16.
- Each major item says where the problem is, what the evidence is, how to fix it, and what the fix costs:
  - **Text**: wording only.
  - **Saved predictions**: new analysis of stored predictions, no fitting.
  - **Refit**: new model fits, so Colab.
- R1–R12 refer to your own list in `review.md`. I cross-reference those and do not repeat them.
- "Line" means a line of `main.tex`.
- "My calculation" marks numbers I derived for this review. Reproduce them before you put any in the paper.

---

## 1. Summary of the submission

The paper asks whether a wearable foundation model (PAT) adds predictive information beyond routine data. It compares 46 handcrafted actigraphy features with frozen, fine-tuned and fused PAT representations. The data are NHANES 2013–14 (4,420 adults for the primary depression task, plus four secondary tasks).

The paper makes four claims:
1. PAT-L beats handcrafted features when activity is the only input (0.655 vs 0.616).
2. Neither representation improves depression prediction over 57 routine variables (0.772).
3. The reason is that 70–85% of the activity signal is linearly shared with those variables.
4. PAT-L encodes more covariate information, but this does not demonstrably explain its advantage.

## 2. Recommendation

**As submitted: reject, with encouragement to resubmit after major revision.** The question matters, the pipeline is careful, and I found no bug that invalidates the results. The problem is the claims. The main one is contradicted by the paper's own validation cohort, and the abstract does not say so.

| TMLR criterion | As submitted | After the major items are fixed |
|---|---|---|
| Are the claims supported by accurate and convincing evidence? | No (M1–M8, M10) | Likely yes |
| Would some of TMLR's audience be interested, and is it communicated clearly? | Partly (M9, M11, M12) | Likely yes |

### Publication score

| Scenario | Score /100 |
|---|---|
| **Submitted today** | **30** |
| Text-only fixes (M1 disclosure, M2, M4, M8, M10, M11, M12) | about 45–50 |
| All major items, including the refits in M1, M5 and M7 | about 65 |

These are my judgement, not calibrated probabilities.
- **What holds the score down today:** the undisclosed non-replication (M1), overclaimed mechanism (M3, M4), missed competing work (M11), and incomplete parts that risk desk rejection (M12).
- **What limits the score after revision:** one encoder, one survey, modest effects, and reviewers who may prefer a clinical-informatics venue. TMLR does not require novelty or state-of-the-art results, which helps this paper.

## 3. Strengths

1. **A useful question.** Incremental value over cheap data is what matters for use, and wearable papers often report it poorly.
2. **Careful leakage control.** Scalers, imputers, embeddings, tuning and calibrators are fitted inside training folds. Variables that share content with a label are blocked per task, by source file. I checked these paths in the code and found no leak.
3. **Reproducible numbers.** The figures I checked in the paper match the saved result files. The routine-data model agrees between the two runs to 2e-13.
4. **Good controls for the residualisation:** a noise residualiser, an orthogonal residualiser and permuted-label decoders.
5. **Candour.** The post hoc status and the loosened gate are disclosed, which is uncommon.
6. **Results are stable to the survey design.** I resampled stored predictions by primary sampling unit (30 PSUs). The main 2013–14 conclusions did not change (see M8). This is a free robustness result to report.

---

## 4. Major concerns

### M1. The headline null does not replicate in your own validation cohort, and the abstract hides this

**Where:** abstract (46–48, 53), Q2 answer (83), Discussion (436–441), Conclusion (468–472), Appendix C (505–514).

**Problem.** The temporal-validation plan calls the 2011–12 run a "confirmatory replication". It has a *primary* Holm-adjusted family of two depression contrasts, and both came out positive:

| Contrast vs routine data (depression) | 2013–14 | 2011–12 | Holm p, 2011–12 |
|---|---|---|---|
| + handcrafted (no PAT contamination) | −0.000 [−0.007, 0.007] | **+0.014 [0.006, 0.023]** | 0.0024 |
| + PAT-S (contaminated) | +0.002 [−0.006, 0.009] | **+0.013 [0.004, 0.021]** | 0.0057 |
| + PAT-L (contaminated, exploratory) | +0.005 [−0.004, 0.013] | **+0.018 [0.007, 0.028]** | not in family |

Your results document says plainly: "The primary result does **not** replicate in kind." The paper does not.
- The abstract, introduction and conclusion never mention the validation.
- The Discussion says "This was not a planned hypothesis". That is true of the *robustness* explanation, but the contrast itself was planned and primary. A reader will misunderstand.
- The appendix does not say these contrasts are the primary family. It also does not say that the second labelling criterion differs there (≥95/100 development-subsample refits).

**The Q1 result is also mixed.** PAT-L vs handcrafted alone in 2011–12:
- depression: +0.021 [−0.004, 0.044], uncertain;
- SSRI: −0.009; benzodiazepine: +0.019; neither demonstrated;
- sleep disorder (+0.026) and abnormal sleep (+0.018): evidence.

This is despite contamination that should favour PAT. The SSRI gain from PAT-L over routine data (+0.029) also falls to +0.004.

**My calculation (approximate, from the reported intervals):**
- The handcrafted increment differs between cycles by about 0.014 (z ≈ 2.5, p ≈ 0.01).
- Pooled over both cycles, it is about +0.005 [0.000, 0.011].
- For PAT-L the pooled value is about +0.010 [0.003, 0.016], with contamination.

A fairer reading is "a small increment, inconsistent between cycles", not "no added value".

**The explanation offered is untested and confounded.** You say the routine model "transferred less well", so activity "may add robustness". There are three problems:
1. Blood cadmium, lead and mercury are missing for 51.6% of participants in 2013–14 but only 4.0% in 2011–12. Median imputation therefore changes these inputs' distribution between cycles. This is a plausible artefact.
2. Not every baseline degraded. Demographics + SES *rose* (0.707 → 0.733), and boosted trees on routine data were stable (0.750 → 0.748). Only the logistic model fell (0.772 → 0.756).
3. "Applied unchanged" (505) is inaccurate. The models were refitted on all harmonised 2013–14 data, with one item removed.

**Fix**
1. Put the 2011–12 result in the abstract, Q2 answer and Conclusion. Move it from the appendix into Results. *(Text)*
2. Say it was the pre-specified primary family of the validation, and that it disagrees with development. *(Text)*
3. Report the between-cycle difference and a pooled estimate, with proper paired bootstraps. *(Saved predictions)*
4. Refit without blood metals, and with missingness matched across cycles. Then test whether the routine-data drop is itself distinguishable from zero. *(Refit)*
5. Reconsider the title. "Small and inconsistent added value" is supported; "little added value" needs M6.

**Suggested abstract sentence:** "On top of routine data, neither representation improved depression prediction in 2013–14 (+0.000 and +0.005). In a pre-specified temporal validation on 2011–12, handcrafted features gave a small gain (+0.014, 95% CI [0.006, 0.023]), so any added value is small and was not consistent between cycles."

---

### M2. "By any route" and "neither did fine-tuning or multimodal fusion" are not what was tested

**Where:** abstract (47–48), Results (306–314, 324).

**Problem.** The bullets sit under "Routine data alone reached 0.772", so readers will take that as the reference for all of them. It is not:
- The stack and the fusion model were compared with **boosted trees** (0.746 in the same repeat), not with the logistic routine-data model (0.770 in that repeat).
- In absolute terms the stack (0.750) and fusion (0.744) are *below* the logistic baseline. The +0.003 for stacking therefore hides a loss of about 0.02.
- Fine-tuned PAT-L was never combined with routine data. The stack uses fine-tuned PAT-**S** with boosted trees, and the fusion model uses only PAT-S.
- "More complex fusion never improved on simple concatenation" was not a tested contrast.

**Fix**
1. State the reference model in every bullet, and give absolute AUROCs. *(Text)*
2. Add paired contrasts of the stack and fusion against logistic L2 and against L2 + PAT-S. *(Saved predictions)*
3. Narrow the claim: "fine-tuned PAT-S, combined by stacking or fusion, did not improve on boosted trees; no arm combined fine-tuned PAT-L with routine data." *(Text)*
4. List every arm and contrast that was run, including the fusion ablations and biomarker arms. The paper does not mention them. *(Text)*

---

### M3. The explanation for the null (Q3) largely restates the null

**Where:** abstract (49–50), Q3 (85–86), Results (341–372, especially "This explains Q2"), Discussion (414–416).

**Problem.** In a linear model, a feature's added contribution given L2 *is* the contribution of its residual after regressing it on L2 (the Frisch–Waugh–Lovell result). Here the outcome model is logistic and regularised, so the match is approximate, but the logic carries over. "Little signal remains after residualising" and "little is added over L2" are close to the same statement. The first cannot *explain* the second.

**My calculation.** Assume equal-variance normal scores:
- A 0.772 baseline plus an independent 0.546 signal gives about 0.775. You observed 0.776.
- If raw PAT-L (0.655) were independent of L2, you would expect about 0.801.

So Q2 and Q3 agree well, as they should if they measure the same thing.

**Two further problems**
- The analysis covers only depression, where the increment is null. Without a positive control, a reader cannot tell whether the method detects unique signal when it exists.
- The Discussion says activity's signal is also carried by "age, …" (416). Your own result is that removing age and sex alone did **not** lower AUROC (366–367). These need reconciling.

**Fix**
1. Reframe Q3 as a *decomposition* or consistency check: "how much of the standalone signal is shared". Drop "explains" and "shows why". *(Text)*
2. Cite Frisch–Waugh–Lovell, and use the 0.775 vs 0.801 calculation as intuition. *(Text)*
3. Run the same residualisation on abnormal sleep and SSRI use, where activity did add value. A larger residual signal there would make this section much more convincing. *(Refit)*
4. Report the intervals with the headline range. "70–85%" hides intervals from 0.52 to 1.08. *(Text)*

---

### M4. The Q4 conclusion contradicts itself, and one of your analyses points the other way

**Where:** Discussion (423–424) vs Results (396–399); Conclusion (470–471).

**Problem**
- The Discussion says the difference-in-differences "**shows** that the extra covariate information PAT-L carries is **not** what makes it better".
- Results correctly says the interval [−0.028, 0.008] "includes a loss of most of the gap". An inconclusive test cannot show an absence.
- The decoded-covariate analysis (368–369) suggests the opposite. Using only 14 decoded covariates, PAT-L scores 0.650 and handcrafted 0.628. That gap of 0.022 is more than half the raw gap of 0.039. The paper does not discuss this.
- AUROC differences are not additive, so a difference-in-differences depends on the scale used.

**Fix**
1. Replace the Discussion sentence with: "Our data do not settle whether the extra covariate information explains PAT-L's advantage." *(Text)*
2. Report the decoded-covariate gap with an interval, beside the difference-in-differences. *(Saved predictions if the scores were stored)*
3. Repeat the contrast on the d′ (probit) scale. In my calculation the shares removed barely change (handcrafted 0.86, PAT-S 0.71, PAT-L 0.71), so this should be a cheap robustness check. *(Saved predictions)*
4. Note that decoded covariates are linear projections of the embedding. They may carry other information correlated with the covariate.

---

### M5. "Routine data clinicians already have" is inaccurate, and the simpler baselines are not reported

**Where:** abstract (38–39), Introduction (68–70), Data (145–156), Results (292–293).

**Problem 1: what is in L2.** Few clinics hold many of these variables:

| In L2 | Missing |
|---|---|
| DXA body composition | about 37–42% |
| Cognitive tests (CERAD, digit symbol, animal fluency) | about 69–70% |
| Fasting laboratory panel | about 53% |
| Blood metals | 51.6% |
| Smell and taste, grip strength, marijuana and hard-drug use | – |

Clinicians *do* have prescriptions, which are excluded for depression. Race and employment are not in L2, and the paper does not say so.

**Problem 2: results over simple baselines exist but are missing.** Your saved results show activity *does* add to age and sex:

| Task | Age + sex | + handcrafted | + PAT-S |
|---|---|---|---|
| **Depression** | 0.608 | **0.652** (+0.044 [0.016, 0.070], p = 0.006) | **0.653** (+0.045, p = 0.004) |
| SSRI use | 0.671 | 0.713 | 0.718 |
| Benzodiazepine use | 0.658 | 0.699 | 0.693 |
| Sleep disorder | 0.595 | 0.639 | 0.656 |
| Abnormal sleep | 0.544 | 0.627 | 0.628 |

Demographics + SES reach 0.707 for depression. The paper mentions age and sex only to say that activity is "of the same order". A reviewer who finds these numbers in your repository may suspect selective reporting. They also make the paper more interesting: activity adds clearly to age and sex, and the gain disappears against a rich survey battery.

**Fix**
1. Rename L2 to "a broad survey, examination and laboratory battery". Add a table of all 57 variables with missingness. *(Text)*
2. Report the age + sex results above in the main text. *(Text)*
3. Make a baseline ladder the central figure: age + sex → + SES → + questionnaire and vitals → + laboratory → full L2. Show the increment from handcrafted features and PAT-L at each step. No PAT-L + demographics arm exists, nor any activity + demographics + SES arm. *(Refit)*

This is the change most likely to raise the paper's value. It turns one null into a general finding about *when* wearables add information. It also covers R8.

---

### M6. The null needs a margin, a sensitivity statement and a more powerful test

**Where:** abstract, Q2, Conclusion ("added little or nothing").

**Problem**
- No smallest effect of interest is defined, so "little" has no meaning.
- "No demonstrated difference" is an absence of evidence, but the title and conclusion treat it as evidence of absence.
- AUROC is an insensitive measure of added value for nested models, and standard AUROC tests are conservative there (Demler et al. 2012).

**My calculation from your bootstrap intervals (test-set variability only):**
- The design has 80% power for an increment of about 0.010 (handcrafted) to 0.012 (PAT-L).
- 90% intervals: handcrafted about [−0.006, 0.006]; PAT-L about [−0.003, 0.012].
- With a margin of ±0.01, handcrafted features are equivalent to no gain, but PAT-L is **not**.

**Fix**
1. State a margin and justify it. Say it was chosen post hoc. *(Text)*
2. Report equivalence tests and the detectable effect. *(Saved predictions)*
3. Add changes in log-loss and Brier score, with paired intervals. *(Saved predictions)*
4. Add an outcome with more information, such as the continuous PHQ-9 score. *(Refit)*

---

### M7. The penalty grid stops at the value your models choose

**Where:** Outcome models (209–211).

**Problem.** The smallest allowed C is 0.003. For depression it was selected this often:

| Model | Folds choosing C = 0.003 |
|---|---|
| L2 + handcrafted | **25/25** |
| Handcrafted alone | 21/25 |
| L2 alone | 18/25 |
| L2 + PAT-S | 16/25 |
| L2 + PAT-L | 15/25 |

The models wanted stronger regularisation than the grid allowed. A single penalty is also shared by the routine and activity blocks, so 46 or 96 weak activity features can pull up the penalty on useful routine variables. Both effects could **create or mask** the null, and the arms are affected unequally.

**Fix** *(Refit)*
1. Extend the grid downwards (for example to 1e-5) and confirm that selections are interior.
2. Add one arm that cannot dilute the baseline: separate penalties per block, or a model with the L2 score as an offset.
3. Report the selected C values in the appendix.

If the null survives, this becomes one of your strongest robustness results.

---

### M8. The inference is described as stricter than it is

**Where:** Introduction (76–77), Inference (231–243), Limitations (457–460).

**Problem**
1. **Primary family.** The Introduction says inference "accounts for both test-set and training variability". For the primary family, the Holm p-value *replaces* the corrected t-test (241–242), and it comes from the same bootstrap as the interval. Training variability therefore drops out where it matters most.
2. **Count of tasks.** "Four of five tasks" (81) and "three of four secondary tasks" (46) include benzodiazepine use, which fails Holm (p = 0.33). After correction it is **three of five** tasks and **two of four** secondary tasks.
3. **Survey weighting.** The paper says the weighted analysis was run "for the stack and fusion contrasts only". Your v3 survey report has weighted results for handcrafted and PAT-S on all five tasks. Report them. For depression: +0.004 [−0.007, 0.013] and +0.008 [−0.005, 0.020].
4. **Clustering.** "No household clustering information" is true, but NHANES provides strata and PSUs, and the primary inference ignores them.

**My calculation, resampling by PSU (2,000 replicates, stored predictions):**
- L2 + handcrafted vs L2: [−0.007, 0.006]
- L2 + PAT-L vs L2: [−0.006, 0.014]
- PAT-L vs handcrafted: [0.019, 0.059]
- Conclusions are unchanged. One exception: benzodiazepine L2 + PAT-L (+0.013) moves just above zero, [0.0001, 0.028].

**Fix:** correct the text and counts *(Text)*; report corrected-t p-values and design-based intervals for the primary family *(Saved predictions)*. See also R9 and R10.

---

### M9. Q1 rests on one encoder, one cohort and a narrow comparator

**Where:** title, abstract, Q1, Conclusion.

**Problem**
- The title and conclusions speak of "wearable foundation models". The evidence is one model family with at most 2M parameters.
- PAT-L beats handcrafted features, but PAT-S does not. "Foundation models beat features" is therefore not a general result here. PAT-M was run and lies between them (0.625), but is omitted (R5).
- There is no control showing that *pretraining* is responsible. An untrained PAT-L, or PCA of the minute-level data, would test this.
- The handcrafted set is modest, so "better than *our* handcrafted features" is the claim you can support.

**Fix**
1. Name PAT in the title, or add a second encoder. *(Text or Refit)*
2. Add random-weight PAT-L and PCA controls. *(Refit)*
3. Add PAT-M to the tables. *(Saved predictions)*
4. Optionally add a richer, standard feature set, such as GGIR-type or functional-PCA features. *(Refit)*

---

### M10. Factual errors about the labels and PAT

| Line | Paper says | Correct |
|---|---|---|
| 139, 48, 417 | "Abnormal self-reported sleep **duration**" | The label in `labels.py`, as in the PAT paper, is a sleep disorder **or** sleep ≤5 h **or** ≥12 h. Of 1,031 positives, **463 (45%) are the sleep-disorder cases**. |
| 417 | Gains appear because "activity measures the construct more directly" | Weakened by the row above: almost half the positives are a lifetime reported diagnosis. The two sleep tasks also overlap, so they are not independent evidence. |
| 138 | "Self-reported sleep disorder" | Ever told by a doctor, so a lifetime history. Say so. |
| 63–64 | PAT was pretrained on "**wrist** actigraphy" | For the weights you used, 14,631 of 21,538 participants (68%) wore a **hip** device (2003–06). Only 2011–12 (6,907) was wrist-worn. The units also differ from the MIMS values used here. |
| 432 | "Depression is the hardest of these tasks" is "robust" | Not in your data. PAT-L: 0.655 vs 0.659 and 0.659 for the sleep tasks. |
| 505 | "Applied unchanged" | Refitted on harmonised data (M1). |
| 109 | Demographic comparisons are rare | The PAT paper itself adjusts its predictions for age, sex, BMI and PHQ-9. |

The hip-to-wrist shift matters beyond wording. It is a plausible reason for PAT's modest performance, so add it to Limitations.

I checked the PAT AUROCs you quote (0.559–0.589, 0.610, 0.700, 0.767) against the latest PAT version. They are correct. *(All fixes: Text)*

---

### M11. The novelty claims are out of date

**Where:** "Demographic-only or routine-data baselines are rare" (109); "has, to our knowledge, not been tested directly" (114–115).

**Problem.** Several 2025–26 papers include such baselines:
- **Wang et al. (ML4H 2025)** add wearable data to electronic health records in All of Us. They report *gains*, including for major depression. This is the closest prior work, and its result is the opposite of yours. A reviewer will ask why.
- **SensorFM (2026)** uses a demographics-only baseline and tests adding demographics to embeddings.
- **WavesFM, Apple's WBM work and a UK Biobank dual-model preprint** also use demographic baselines or references.

**Fix** *(Text)*
1. Cite and discuss these (Section 6). Explain the differences: a richer baseline here, a one-week recording, survey labels and a smaller cohort.
2. Restate the contribution as what is still distinctive. That is a *broad* clinical baseline, leakage-audited paired inference, and the residualisation of an embedding's *advantage*.

---

### M12. The submission is incomplete, which risks desk rejection

TMLR asks for submissions that are in scope, anonymous and complete. At present:
- red TODOs appear in the body (113, 481);
- Appendices B and D are empty (500, 523);
- a placeholder reference and "VERIFY" notes print in the bibliography;
- "lists all deviations" (248) is not true (R2). One important omission is the sleep-bridging assumption (D1): the strict rule defines only **115** participants, against **6,488** with bridging. Any feature that depends on this needs disclosure and a sensitivity analysis;
- missing methods: architecture and training settings for fine-tuning and fusion, boosted-tree settings (R7), and decision-curve methods (R12);
- missing results: a cohort flow (10,175 → 7,580 → 7,039 → 4,731 adults → 4,420), participant characteristics, and AUPRC, Brier and calibration tables;
- anonymity: check the repository name, `CITATION.cff`, notebook paths and git history. Share an anonymised archive.

**On "frozen plans".** `docs/` is listed in `.gitignore` (line 14), so none of the plans, amendments or logs are in version control. The repository has one commit (21 Dec), and the newer scripts and the paper are untracked. The hashes show internal consistency, but nothing independent shows *when* a plan was written. The README also links to these files, so the links would break in a release. Un-ignore and commit `docs/`, put the plans in the supplement, and describe them as "internally frozen, not externally registered".

---

## 5. Minor concerns

- **m1.** Treatment confounds the depression task. In your data, 22% of participants with PHQ-9 ≥ 10 take an SSRI, against 6% of the rest. Add a sensitivity analysis excluding SSRI users.
- **m2.** Explain why anyone would *predict* current medication use. It is a benchmark task, not a clinical need.
- **m3.** For the medication tasks, PHQ-9 is excluded from L2. With it, boosted trees reach 0.775 (SSRI) and 0.780 (benzodiazepine). Report this, because it affects the SSRI gain.
- **m4.** "L2" means both the routine data and the penalty (209). Rename the data block.
- **m5.** Replace the internal labels L6 and L7 with descriptive names.
- **m6.** Results are mostly bullet lists. Move the numbers to one table and write short paragraphs.
- **m7.** Stack and fusion results have no intervals in the text (311–312).
- **m8.** "Better activity representation" (413) should name the metric and the comparator.
- **m9.** Fine-tuning used one repeat, so "did not beat its frozen probe in any task" needs that caveat beside it.
- **m10.** The PAT-S difference-in-differences (+0.027 [0.010, 0.043], t-test p = 0.32) shows how far the two criteria can disagree. Discuss this.
- **m11.** Move the loosened reproduction gate to the appendix. One sentence in the text is enough.
- **m12.** Overlapping labels in Figure 2 need fixing. For Figure 3, I agree with option 1 in R11.
- **m13.** Zero-filling invalid minutes gives PAT a wear-time signal. State whether wear time alone predicts the outcomes.
- **m14.** Mean pooling is one choice for the probe. Say it was not tuned.
- **m15.** `doherty2017ukb` and `pedregosa2011sklearn` are in the bibliography but never cited. Cite or remove them.
- **m16.** The abstract is dense. It could lose the difference-in-differences numbers and gain the 2011–12 result.

---

## 6. Literature to add

**How far I checked these.** PubMed entries were checked against PubMed records unless marked. The arXiv, conference and medRxiv entries came from web searches and page summaries, so check numbers and author lists at the source. Entries marked † are from my own knowledge and need full verification.

### 6a. Must cite

| Work | Why it matters here |
|---|---|
| Ruan et al. 2026, "A Foundation Model for Wearable Movement Data in Mental Health Research", *IEEE JBHI*, [10.1109/JBHI.2026.3694809](https://doi.org/10.1109/JBHI.2026.3694809) | PAT is now published under a new title. **Replaces your arXiv entry.** |
| Wang, Yang, Pang et al. 2025, "Beyond the Clinic", ML4H (PMLR 297), [arXiv 2509.22920](https://arxiv.org/abs/2509.22920) | Closest prior work; adds wearables to health records and finds gains (M11) |
| Narayanswamy, Xu, Heydari et al. 2026, SensorFM, [arXiv 2605.22759](https://arxiv.org/abs/2605.22759) | Demographics baseline and covariate decoding. **Resolves the TODO at line 113.** |
| Erturk et al. 2025, "Beyond Sensor Data", ICML, [arXiv 2507.00191](https://arxiv.org/abs/2507.00191) | Demographics in the baseline; depression tasks |
| Cao et al. 2026, WavesFM, [arXiv 2605.09173](https://arxiv.org/abs/2605.09173) | Demographics-only reference for depression |
| Schuetz et al. 2026, OpenMHC, [arXiv 2607.16235](https://arxiv.org/abs/2607.16235) | Tuned classical models stay competitive; supports your message |
| Wu, Zhu, Xu 2026, StepFM, [arXiv 2607.06954](https://arxiv.org/abs/2607.06954) | NHANES depression, comparing PAT with handcrafted features |
| Vu et al. 2025, *BMC Med Inform Decis Mak*, [10.1186/s12911-025-02903-1](https://doi.org/10.1186/s12911-025-02903-1) (PubMed) | Routine-data depression model in the same cycle (R6) |
| Heinz et al. 2022, *JAMA Netw Open*, [10.1001/jamanetworkopen.2022.5403](https://doi.org/10.1001/jamanetworkopen.2022.5403) (PubMed) | SSRI use from NHANES 2005–06 accelerometry, test AUC 0.66. Direct support for your SSRI interpretation |
| Price et al. 2024, *Psychiatry Res*, [10.1016/j.psychres.2023.115693](https://doi.org/10.1016/j.psychres.2023.115693) (PubMed) | Depression from NHANES wrist actigraphy |
| Demler et al. 2012, *Stat Med*, [10.1002/sim.5328](https://doi.org/10.1002/sim.5328) (PubMed) | AUROC tests for nested models (M6) |

### 6b. Should cite

**Added value of accelerometry for other outcomes.** These show that activity can add to standard predictors, so your result is specific to the outcome:
- Leroux et al. 2024, *Med Sci Sports Exerc*, [10.1249/MSS.0000000000003497](https://doi.org/10.1249/MSS.0000000000003497) (PubMed). NHANES 2011–14 mortality; concordance 0.776 → 0.790. The same survey cycles as yours, so a strong contrast.
- Smirnova et al. 2020, *J Gerontol A*, [10.1093/gerona/glz193](https://doi.org/10.1093/gerona/glz193) (PubMed). NHANES 2003–06 mortality; 0.798 → 0.838.
- Leroux et al. 2021, *J Gerontol A*, [10.1093/gerona/glaa250](https://doi.org/10.1093/gerona/glaa250) (PubMed). UK Biobank mortality; 0.735 → 0.748.
- Cavaillès et al. 2026, *JAMA Neurol*, [10.1001/jamaneurol.2026.1232](https://doi.org/10.1001/jamaneurol.2026.1232) (PubMed). Dementia; +0.018 over known risk factors.
- Harper et al. 2025, medRxiv, [10.1101/2025.04.03.25325101](https://doi.org/10.1101/2025.04.03.25325101).
- Dige et al. 2026, medRxiv, [10.64898/2026.07.24.26358894](https://doi.org/10.64898/2026.07.24.26358894). UK Biobank foundation models against an age, sex and BMI baseline.

**Actigraphy and depression:**
- Price et al. 2025, *J Psychopathol Clin Sci*, [10.1037/abn0000933](https://doi.org/10.1037/abn0000933) (PubMed). Symptom-level detection in NHANES; fatigue is easiest. Supports a symptom-level or continuous analysis.
- Nawrin et al. 2024, *BMC Public Health*, [10.1186/s12889-024-18759-5](https://doi.org/10.1186/s12889-024-18759-5) (PubMed). Activity timing and PHQ-9 in NHANES 2011–12, your validation cycle.
- Rykov et al. 2021, *JMIR mHealth uHealth*, [10.2196/24872](https://doi.org/10.2196/24872) (PubMed).
- Lyall et al. 2018, *Lancet Psychiatry*, [10.1016/S2215-0366(18)30139-1](https://doi.org/10.1016/S2215-0366(18)30139-1) (PubMed).

**Confounding, residualisation and probing:**
- Hamdan et al. 2023, *GigaScience*, [10.1093/gigascience/giad071](https://doi.org/10.1093/gigascience/giad071) (PubMed). Removing confounds by regression can *leak* information. A reviewer may raise this against Q3.
- Chaibub Neto et al. on confounding in digital health: [arXiv 1811.11920](https://arxiv.org/abs/1811.11920) and [npj Digital Medicine 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6789029/).
- Elazar et al. 2021, amnesic probing, [arXiv 2006.00995](https://arxiv.org/abs/2006.00995); Belrose et al. 2023, LEACE, [arXiv 2306.03819](https://arxiv.org/abs/2306.03819). Your residualisation is a form of concept erasure, and TMLR readers will expect this link.
- Hewitt & Liang 2019 †, control tasks for probes. Relevant to the 14 decoders.
- Frisch–Waugh–Lovell †, and Chernozhukov et al. 2018 (double machine learning) †.

**Incremental value and evaluation:**
- Williamson et al., algorithm-agnostic variable importance, [arXiv 2004.03683](https://arxiv.org/abs/2004.03683). A formal framework for exactly your Q2 estimand.
- Riley et al. 2021, *Stat Med*, [10.1002/sim.9025](https://doi.org/10.1002/sim.9025) (PubMed). Validation sample size.
- Pepe et al. on testing incremental value †; Bouthillier et al. 2021 on variance in benchmarks †.

**Measurement:**
- Witting / Van Someren † for the rest–activity metrics, van Hees / GGIR † for sleep windows, and the NHANES analytic guidelines † for weights and strata. The rhythm metrics currently have no citation.

### 6c. Fix in the current bibliography
- `ruan2024pat`: replace with the JBHI version.
- `narayanswamy2024scaling`, `doherty2017ukb`, `collins2024tripodai`, `pedregosa2011sklearn`: "and others" stands in for the author lists.
- `vanwitteloostuijn`: delete the placeholder.
- Remove every VERIFY note after checking it.

---

## 7. Questions a reviewer is likely to ask

1. Your pre-specified validation found a depression gain. Why does the abstract report only the null?
2. Would the null survive a wider penalty grid and a separate penalty for activity?
3. How much does activity add to what a primary-care clinic really has?
4. Is PAT-L's advantage due to pretraining, or to its architecture and 96 dimensions?
5. Why do your findings differ from Wang et al. in All of Us?
6. What increment would you have considered useful, and could you have detected it?

---

## 8. Order of work

| Step | Items | Cost |
|---|---|---|
| 1 | Disclose the 2011–12 result everywhere; correct Q4, "by any route", task counts and label definitions (M1, M2, M4, M8, M10) | Text |
| 2 | Report the age + sex increments that already exist (M5) | Text |
| 3 | Pooled and between-cycle estimates, equivalence, log-loss and Brier, PSU intervals, stack and fusion vs logistic L2 (M1, M2, M6, M8) | Saved predictions |
| 4 | **One Colab batch:** wider C grid and block penalties; validation without blood metals; baseline ladder with PAT-L; residualisation on SSRI and abnormal sleep; random-weight PAT-L (M1, M3, M5, M7, M9) | Refit |
| 5 | Rewrite related work and contributions (M11) | Text |
| 6 | Fill the appendices, clean the bibliography, anonymise, rebuild the PDF (M12) | Text |

Write and commit a short dated plan **before** step 4, and label those analyses post hoc. The wider grid (M7) should run first, because every later refit depends on it.

If the null weakens after step 4, the paper is still publishable. "How much a wearable adds depends on what you already know about the person" is a better-supported message than the current title, and a more interesting one.
