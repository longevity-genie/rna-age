# Roadmap

Open work only, in order. Each item is a section `## RMn — name` with a line saying its state and its owner. A done
item leaves this file; `STATUS.md` and `docs/experiments.md` say what landed and ran.

The lead (`docs/seats/LEAD.md`) keeps it. Seeded at the lead's first seating (2026-11-10) from `STATUS.md`'s "Next".

## Items

## RM33 — System-level age gaps: which cell types or tissues make a person look older

**State:** blocked: desk #265 (deadline 2027-01-06), whether to request access to the one better-powered Parkinson's
cohort: Voet/Aerts postmortem midbrain and cingulate cortex, 75 patients and 114 controls, controlled access through
the ASAP CRN Cloud (the 8-region ASAP atlas is controlled too and smaller, 18 vs 20). Default: Parkinson's closes as
inconclusive. Second cohorts of type 2 diabetes and Parkinson's disease were scored on
2026-12-26 (pre-registered 30cbf53, built 4777c96, run f488f7b): both inconclusive, neither fails; see "Outcome" under
"Second cohorts" below (correction 2026-12-26: the Down syndrome blood run the 2026-12-25 ETA named was done on
2026-11-20 and holds, +11.7 y; the state line had not said so); the CMV replication is parked until an adult CMV
cohort independent of Allen and ALTRA turns up (the inventory's three passing CMV sets are CELLxGENE's, to check
against those two), checked at each dataset search by the lead; next: per-condition pooling with RM34 (z rescoring done 2026-11-21, decided nothing new; design A; stage 0 run, a601870; its two guards run 2026-11-14, `sys-gap --guards`; CMV run 2026-11-14: CD8 T holds, B fails reproducibly; four more controls run 2026-11-20: T2D, PD, sarcopenia inconclusive, Down syndrome run 2026-11-20, holds; external clocks run 2026-11-20: all 9 counted inconclusive, Allen's B / NK findings clock-dependent) · **Owner:** lead

Review (2026-11-13; a design agent wrote three designs, two separate reviewers judged them on our data and cluster):
A labelled cell types 6/10 validity, 8/10 feasibility; B label-free groups on our encoder 4/4 (encoder never saw brain,
lacks CD4/CD8A/KLRC2 and glial markers; CNA kept as a cross-check on A); C gene programs 3/3 (expected programs are
the disease's response programs: circular). Fixes taken into A: cases and controls scored by the same fold models;
every bar in years of acceleration (clock sensitivity differs 2.6× between CD8 T and monocytes), nulls as equivalence
tests, accuracy as non-inferiority; clocks retrained without the condition's DE genes (from another dataset) and on
disjoint gene halves; QC and ambient covariates, test-retest reliability where repeat visits exist; reliability floor
not tied to age range. Stages: 0 data on disk, ridge, shared vs specific gaps and AD in PsychAD (go/no-go: microglia
and astrocytes older than oligodendrocytes); 1 HLCA smoking within study, ILD; 2 Allen CMV after its obs column is
confirmed; 3 pseudocells and fine types only for passing systems. Datasets come from RM34.
Stage 0 (2026-11-14, a601870, `rna-age sys-gap`): reliability 0.75-0.98 for most types; shared person factor 26-62 %
of a type's gap in healthy cohorts; PsychAD AD − control: astrocytes +9.3 y, microglia +7.7, oligodendrocytes +5.7,
OPC +5.4, excitatory neurons +3.0; bar passes through astrocytes only (− oligodendrocytes 3.6 y [0.7, 6.6], − OPC 3.9
[0.6, 7.3]); microglia not beyond the CI. Provisional: every type is older in AD, and the leave-DE-genes-out and
gene-half clocks are not in yet; RADC unmeasurable (18 controls with exact ages). Next: those two guards, AD
replication on cff99df2 and the microglia atlas, then CMV on Allen.
Guards (2026-11-14, `rna-age sys-gap --guards`, `sys_gap_guards.parquet`, DE in `sys_gap_de.parquet`; same folds,
case assignment and bootstrap draws as stage 0, which the run reproduces exactly). Leave-DE-genes-out, DE from RADC
5e57cd50 and cff99df2 (AD vs control per type, `gene ~ case + age + sex [+ age-censored flag]`, Stouffer-combined;
every type had independent DE, no fallback used): the bar holds with 200 genes out (astrocyte − oligodendrocyte 3.1 y
[0.2, 6.2], − OPC 3.6 [0.3, 6.9]) and, barely, with 500 (2.9 [0.1, 6.0]; 3.3 [0.0, 6.7]); every type still older in
AD (astrocyte 8.7-9.0 y, microglia 7.6-8.0, oligodendrocyte 5.8, OPC 5.3). But the independent DE is weak (max |t|
4-5 per type, near the null maximum over ~22k genes; 10-19 of the 200 removed genes were among a clock's 2,000
candidates), so this guard has little power. Gene halves (5 splits × 2): the bar holds in 6 of 10 halves; astrocyte −
OPC is beyond the CI in all 10 (median 5.6 y, 4.8-6.5), astrocyte − oligodendrocyte in 6 (median 3.8, 1.5-5.8),
microglia − oligodendrocyte in 1 (median 1.9, −0.5-4.1). Reading: astrocytes > OPC is robust, astrocytes >
oligodendrocytes is not; the AD shift common to all types (5-11 y) dominates. Stage 0 bar: not robustly passed.
Overall bar (Anton, 2026-11-14, #rna-age > general chat: "it is ok where majority of systems behave well while several
fail reproducibly as our assumptions can be biased in some cases and in some cases it can be a finding rather than
bug"): RM33 is judged across all positive controls, not on one contrast. It passes when most pre-registered
condition × system predictions hold; a prediction that fails reproducibly (in every guard and replication) is reported
as a finding about the assumption, not hidden. Next: CMV in the Allen aging cohort (ff4235bb, downloaded; condition from
its CMV column, clocks on CMV-negative donors) with ALTRA (789ad837) as replication, then the other usable controls.
CMV pre-registration (2026-11-14, written before any CMV run). Condition from the donor metadata column `subject.cmv`:
cases `Positive`, controls `Negative`, both healthy by the disease label (the label minus "cytomegalovirus infection"
is `normal`; ALTRA's RA donors, and donors with CMV `Equivocal` or missing, leave the contrast). The person is the
subject (`subject.subjectGuid`); a subject with several samples enters clock and contrast with its first visit (lowest
age at draw), the later visits are scored by the same fold model and give each type's test-retest reliability
(Pearson r of the gaps of visits 1 and 2, CMV-negative subjects), beside the split-half reliability. Stage 0 as for AD:
per-type ridge clocks on CMV-negative donors, same fold and case-assignment rules, gaps in years, CMV+ − CMV− with
age, age², sex (+ `batch_id` in Allen; ALTRA has no batch-like column). Predictions, scored in Allen (ff4235bb), then
ALTRA as replication, and per gene-half guard in Allen: (1) CD8 T and (2) CD4 T accelerate in CMV+ — hold if the 95 %
CI is above 0, fail if it is below 0 or the 90 % CI lies inside ±2 y, else inconclusive; (3) CD8 T − monocyte > 0,
same rule; (4) monocytes and (5) B do not accelerate — hold if the 90 % CI lies inside ±2 y (equivalence), fail if
the 95 % CI lies wholly above 2 or below −2, else inconclusive; NK may accelerate: exploratory, scored by rule (1) but
not counted. CMV passes when (1)-(5) hold in Allen and none fails in ALTRA (ALTRA's ~23 CMV-negative controls make
inconclusive likely there). Output `sys_gap_predictions.parquet`.
CMV results (2026-11-14, `rna-age sys-gap --cohorts cmv --guards`). Allen: 225 subjects with exact ages (9 aged
"80 and over" leave; ages 40-89), 127 CMV+ / 96 CMV−, one sample per subject in this Census release (no repeat
visits, so no test-retest; split-half 0.81-0.99), batch_id (17 levels) as covariate. CMV+ − CMV− in years [95 % CI]:
CD8 T +4.9 [1.0, 9.1], CD4 T −1.2 [−3.9, 1.6], NK −5.4 [−10.1, −1.6], monocyte −6.7 [−25.5, 3.1] (slope 0.15: the
years scale is wide; −0.16 z [−0.39, 0.08]), B −8.7 [−18.1, −2.7], other T −0.5, DC −8.0 [−24.4, 1.1]; CD8 T −
monocyte +11.6 [2.5, 29.7], CD8 T − B +13.6 [6.6, 23.0]. Verdicts: (1) CD8 T hold, (2) CD4 T inconclusive (neither
above 0 nor inside ±2 y), (3) CD8 T − monocyte hold, (4) monocyte inconclusive (90 % CI −21.2-1.3), (5) B fail (B
look *younger* in CMV+), NK (exploratory) younger, fail. Gene halves (10): CD8 T holds in 9, CD8 T − monocyte in 10,
NK younger in 10, B younger beyond the CI in 8, CD4 T never above 0: the CD8 T signal and the B / NK shifts are
reproducible. ALTRA: 23 CMV-negative controls (25 healthy controls have no CMV status) give no usable clocks (B and
monocyte slopes ≤ 0, CD8 T r 0.44, CIs tens of years wide): every prediction inconclusive, none fails, so it neither
replicates nor contradicts. CMV not passed: 2 of 5 hold, B fails reproducibly — reported as a finding about the
assumption (CMV shifts the B and NK compartments, e.g. adaptive NK and memory-B composition within the coarse class,
the opposite way to the age trend), not hidden. Doubts: Allen is 10x Flex (probe-based) and ages 40+ only; ALTRA
pools a donor's visits into one pseudobulk; ALTRA's "healthy" include ACPA+ at-risk donors.
CMV fine-type pre-registration (2026-11-20, written before any fine-type run). Hypothesis: CMV shifts subset
composition inside a coarse class (more effector-memory CD8, adaptive NK, memory B), and a coarse clock reads that
shift as age. Test: the same pipeline in Allen (ff4235bb) with the dataset's own fine `cell_type` labels (uniform
within this cohort) as systems (`--level fine`), each its own system: naive CD8 T, effector memory CD8 T, naive CD4 T,
central memory CD4 T, effector memory CD4 T, memory Treg, MAIT, gamma-delta T, CD16+ CD56-dim NK, CD56-bright NK,
naive B, memory B, classical (CD14+) monocyte, CD16+ monocyte (≥ 20 cells in most donors). Same case definition,
clocks on CMV-negative donors only, same fold and case-assignment rules, age, age², sex, `batch_id`; gene-half guard
(5 splits × 2) on the counted predictions. Scoring as in the CMV pre-registration: "accelerates" holds if the 95 % CI
is above 0; "within ±2 y" holds if the 90 % CI lies inside ±2 y and fails if the 95 % CI lies wholly beyond it.
Predictions: (P1) effector memory CD8 T accelerates in CMV+; (P2) naive B and (P3) memory B within ±2 y (the coarse
B "younger" is composition); (P4) CD16+ CD56-dim NK within ±2 y (the coarse NK "younger" is composition); (P5)
classical monocytes within ±2 y. Exploratory, not counted: every other fine type, and composition: each fine type's
share of its coarse class, CMV+ − CMV−, adjusted for age, age², sex and batch (difference in share with a person-
bootstrap CI), to show which shifts drive the coarse results. Outputs: `level` column (coarse / fine) in
`sys_gap_type`, `sys_gap_contrast`, `sys_gap_predictions`; `sys_gap_composition.parquet`.
CMV fine-type results (2026-11-20, `rna-age sys-gap --cohorts ff4235bb… --level both --guards`; the coarse Allen rows
reproduce the committed ones exactly). All 14 fine clocks measured (reliability 0.78-0.98, slopes 0.15-0.54). CMV+ −
CMV− in years [95 % CI]: EM CD8 T +5.7 [−0.0, 11.8], naive CD8 T −1.9 [−6.4, 3.7], naive CD4 T −1.0 [−3.8, 1.7], CM
CD4 T −4.1 [−7.6, −0.9], EM CD4 T +0.2 [−2.6, 3.2], memory Treg −3.2 [−7.7, 0.4], MAIT +2.7 [−1.1, 7.7], gd T +3.1
[−1.8, 8.5], CD56dim NK −5.5 [−10.2, −1.6], CD56bright NK −9.0 [−17.1, −2.7], naive B −4.3 [−12.5, 1.7], memory B
−10.4 [−18.6, −4.7], classical monocyte −6.5 [−17.7, 0.5], CD16 monocyte −2.9 [−12.2, 4.8]; EM CD8 T − naive CD8 T
+7.5 [1.3, 13.7]. Verdicts (gene halves, 10): P1 EM CD8 T inconclusive (95 % CI touches 0; halves 0 hold, median
+0.2 y), P2 naive B inconclusive (10 inconclusive, median −5.4), P3 memory B fail (8 fail), P4 CD56dim NK
inconclusive (90 % CI −9.5 to −2.1; 10 inconclusive, median −4.5), P5 classical monocyte inconclusive (10). 0 of 5
hold, 1 fails. Composition (share of the coarse class, percentage points): CD8 T EM +15.2 [10.6, 19.7], naive −12.9
[−17.3, −8.4]; other T gd +15.3 [9.3, 21.1], MAIT −12.9 [−18.7, −7.2]; naive CD4 −4.5 [−8.7, −0.2], "CD4 memory T"
+6.1 [4.7, 7.7]; but B (memory +0.2 [−4.1, 5.1]), NK (CD56dim +0.9 [−0.8, 2.6]) and monocytes (classical −0.9)
do not shift. Reading: the hypothesis fails for B and NK: their labelled subsets do not move with CMV, and every B and
NK subset reads younger by itself (memory B reproducibly), so the coarse B / NK "younger" is not composition at this
label resolution (it may be a state inside a label, e.g. NKG2C+ adaptive NK within CD56dim, which Allen does not
label, or CMV programs that run against the age trend). For CD8 the composition story holds: the EM shift is large and
EM CD8 by itself is only weakly older (not robust to gene halves), so the coarse CD8 +4.9 y is partly composition.
Four more controls: pre-registration (2026-11-20, written before any run on these cohorts; only donors per arm and
which labels exist were looked at). Scoring as in the CMV pre-registration: "accelerates" holds if the 95 % CI is
above 0, fails if it is below 0 or the 90 % CI lies inside ±2 y, else inconclusive; "exploratory" is scored the same
way and not counted. Single cell (`sys-gap`, stage-0 rules unchanged: per-type ridge clocks on the cohort's own
controls, `min_controls` 20, ≥ 20 cells per donor and type, 5 folds by person, cases scored by their fold's model,
`accel ~ case + age + age² + sex [+ batch]` inside the arms' common age range, 2,000-draw person bootstrap; gene-half
guard, 5 splits × 2, on the counted predictions):
(A) Type 2 diabetes, islets (e51bae9a): cases "type 2 diabetes mellitus", controls `normal`, prediabetes donors out
of the counted contrast. Systems (dataset labels): beta, alpha, delta, PP, ductal, acinar, stellate, vascular
(endothelial). (T1) beta accelerates in T2D; (T2) beta − acinar > 0. Exploratory: every other type; prediabetes vs
normal. The cohort has 17 control donors, below `min_controls` (20): under the stage-0 rules no type gets a clock, so
T1 and T2 are scored inconclusive ("unmeasurable: 17 controls") and the bar is not lowered.
(B) Parkinson disease, five brain regions (d3cb449b: prefrontal, primary motor and visual cortex, medial globus
pallidus, dorsal motor nucleus of the vagus; 73 PD, 24 controls, 84-92 donors per region). Regions: one unit per
donor, each type's counts summed over all of the donor's regions (no region covariate; the regions a donor lacks
differ a little between donors). Systems: the PsychAD coarse classes; the dataset has no microglia label, its
"central nervous system macrophage" counts as microglia; "central nervous system neuron", ependymal, mural and
leukocyte are "other". Batch: `Brain_bank` (donor metadata; UD holds PD donors only) as covariate. (P1) microglia
accelerate in PD (counted). Exploratory: oligodendrocyte − OPC, microglia − oligodendrocyte, microglia − OPC, every
other type. Dopaminergic neurons are not labelled and the substantia nigra is not sampled: the DA-neuron prediction
is not measurable and not registered.
Bulk (whole tissue as one system, existing bulk clocks, no retraining). Gap: prediction minus the bias line of
prediction on age fitted on the study's own controls, in predicted years (one clock in one tissue: not divided by
the line's slope, which a narrow age range makes unstable; the slope is reported); case − control by OLS `gap ~ case
+ age + age² + sex [+ batch]` on the donors inside the arms' common age range, 2,000-draw donor bootstrap with the
control line refitted in every draw (the single-cell `contrast`).
(C) Down syndrome, whole blood (GSE190125, NCBI counts; Entrez → Ensembl by NCBI's annotation as `ncbi_geo.parse`;
never in a training table). The headline ensemble `20261111-0747-ens-mlp3t2-plus-atlasft2` cannot score new samples:
its three MLP members kept no weights, and refitting them is retraining. The clock here is its other half, the
Atlas fine-tune pair `20261110-1329-ens-atlasft-u4u6` (mean of `20261110-0555-atlas-ft-u4-all` and
`20261110-0533-atlas-ft-u6-all`, saved best checkpoints, test MAE 10.1 y against the headline's 7.5), applied as
trained (GPU). Batch: GEO's processing batch (A-D) as covariate. (D1) adults (≥ 18 y, line on adult controls):
trisomy-21 blood reads older (counted). Exploratory: children (< 18 y, line on child controls).
(D) Sarcopenia, skeletal muscle (GSE111016, GSE167186; ARCHS4 counts, labels in `bulk_labels.parquet`): the headline
ensemble's own predictions (`20261111-0747-ens-mlp3t2-plus-atlasft2`, commit d025d51), reused as they are. Every
labelled sample of both series is in the val split (none in train; val served early stopping and ensemble choice
only), so neither series counts as contaminated. No batch (one platform per series). (S1) GSE111016 and (S2)
GSE167186: sarcopenic muscle reads older than age-matched healthy muscle (counted, each). Exploratory: the same with
the Atlas fine-tune pair's predictions.
The overall tally after these runs counts every pre-registered counted prediction so far: AD stage 0 (the glia bar as
one prediction), CMV coarse (5), CMV fine (5), T2D (2), PD (1), Down syndrome (1), sarcopenia (2).
Four more controls: results (2026-11-20, `rna-age sys-gap --cohorts more --guards`, `rna-age bulk-controls-score`;
rows in the sys_gap tables, bulk ones with `level` `bulk` and the clock named). (A) T2D: 17 controls (16 with ≥ 20
endothelial cells, 9 with PP cells), every type below `min_controls`: no clock, T1 and T2 inconclusive
(unmeasurable), prediabetes not measurable either. (B) PD: 70 PD / 22-24 controls per type inside the common age
range (64-101; `Brain_bank` as batch). The controls give no age clock: out-of-fold r with age −0.33 to −0.06 and
slope ≤ 0 in every type but OPC (r 0.33, slope 0.12, so its years scale is wide: +20 y [3, 161], exploratory "hold",
not read). P1 microglia: slope ≤ 0, inconclusive (unmeasured), in the plain run and in all 10 gene halves. An
exploratory check per region (one region at a time, 17-22 controls) gives no clock either (r −0.62 to +0.21), so
pooling the regions is not what kills it: 24 controls aged 64-101 (median 74) are too few and too old. (D) Sarcopenia,
headline ensemble's own val predictions (gap in predicted years, case − control [95 % CI], donors in the common age
range): GSE111016 +1.6 y [−0.7, 3.8] (20 vs 16, ages 66-78; clock r with age on controls 0.26, slope 0.23), GSE167186
+0.9 [−1.6, 3.3] (20 vs 19, 67-87; r 0.94, slope 0.32): S1 and S2 inconclusive (both point older, neither beyond the
CI nor inside ±2 y); the Atlas fine-tune pair gives the same (+1.0 [−0.8, 2.9]; +1.1 [−3.4, 5.4]). (C) Down syndrome:
not run here. Scoring GSE190125 needs a GPU (the Atlas fine-tune pair) and NCBI's annotation (not on disk yet;
`bulk-controls-predict` fetches it); code and tests are in (`rna-age bulk-controls-predict GSE190125` as a GPU job, then
`rna-age bulk-controls-score`), D1 is pending.
Overall tally of counted predictions (16 scored, 1 pending): hold 3 (AD glia bar, plain run only, 6 of 10 gene halves;
CMV CD8 T; CMV CD8 T − monocyte), fail 2 (CMV coarse B, CMV fine memory B: both reproducible, reported as findings),
inconclusive 11 (CMV CD4 T and monocyte; CMV fine P1, P2, P4, P5; T2D T1, T2; PD P1; sarcopenia S1, S2), pending 1
(Down syndrome D1). Of the 5 decided, 3 hold; but most predictions are undecided, and every new control so far was
undecided for want of power (T2D, PD: too few controls for a cohort's own clock; sarcopenia: 16-19 controls in the
common age range with CIs of ±2-3 y). RM33 does not pass on this count; the limiting factor is controls per cohort,
not a contrary result. Next: the Down syndrome GPU job (96 adult pairs, the best-powered bulk control); for small
single-cell cohorts, a clock trained on other cohorts' healthy donors of the same tissue (a design change, to be
pre-registered before use) instead of the cohort's own controls.
External clocks: design and pre-registration (2026-11-20, written before any run with them; only donors per arm,
regions and labels were looked at). For a target cohort, each coarse type's ridge clock is trained on the healthy
(`normal`) donors of *other* cohorts of the same tissue, never on a donor of the target: brain pool PsychAD 37a17b78 +
HBCC 5c97eeeb (for a target that is one of them, the other only); blood pool OneK1K 3faad104 + AIDA c838aec3 +
Terekhova 2023 (loaded as stage 0 loads it). Training donors: exact ages, adults (≥ 18 y; HBCC's controls reach down
to infancy and every target but COVID is adult), ≥ 20 cells of the type. Genes: the intersection of the pool cohorts'
and the target's genes; log-CPM per unit over that intersection; the 2,000 most variable genes chosen and
standardised on the training donors; RidgeCV on age (stage-0 alphas). One clock per type and target scores every
target unit, cases and controls alike (no folds: nothing of the target is in training). Bias line and years scale
(slope) on the target's own controls, so platform, region and batch offsets are absorbed within study; contrast as
stage 0 (`accel ~ case + age + age² + sex [+ batch]`, arms' common age range, 2,000-draw person bootstrap with the line
refitted per draw). A type is measurable only if, in the target's controls (≥ 10 with the type), the line's slope is
> 0 and the reliability (binomial thinning of the target's counts, both halves scored by the same external clock,
Spearman-Brown) is ≥ 0.5; a counted prediction touching an unmeasured type is inconclusive whatever its CI. Gene-half
guard (5 splits × 2 of the common genes, each half its own external clock) on the counted predictions. Scoring as in
the CMV pre-registration. Rows carry `clock` (`own` for every earlier row, `external:brain` / `external:blood`).
Targets and predictions (counted unless marked; replications counted separately from first tests):
(X1) PD brain d3cb449b, regions summed per donor and `Brain_bank` as batch as before: microglia accelerate in PD
(P1, now measured with an external clock) and microglia − OPC > 0 (new, counted). First tests.
(X2) AD replication in RADC 5e57cd50 (exact ages only: 18 controls; donors aged "90 and over" leave clock line and
contrast) and (X3) in cff99df2 (Brodmann area 9 only, 14 controls / 28 AD: the region the DLPFC pool was trained on;
areas 17 and 7 left out rather than summed, since donors have 1-3 regions; cff99df2 gave DE genes for the PsychAD
guard, which does not touch this contrast): astrocytes accelerate in AD and astrocyte − OPC > 0, in each cohort
(4 replication predictions; the PsychAD stage-0 result).
(X4) CMV replication in ALTRA 789ad837 (case definition, first visits and persons as in the CMV run): CD8 T
accelerates, CD8 T − monocyte > 0, B within ±2 y (3 replication predictions; B is expected to fail as in Allen: a
reproducible failure is a finding). Exploratory: CD4 T, monocyte, NK.
(X5) COVID-19 9dbab10c, blood units only (157 cases, 25 controls): exploratory, per-type deltas, nothing counted
(acute infection). (X6) Allen ff4235bb with the external blood clock: the CMV coarse predictions scored but not
counted (robustness: does CD8 T hold with a clock never trained on Allen?).
T2D islets e51bae9a stays inconclusive: no second islet cohort is on disk (not downloaded in this step).
External clocks: results (2026-11-20, `rna-age sys-gap-external`, rows with `clock` `external:brain` /
`external:blood` in `sys_gap_type`, `_contrast`, `_guards`, `_predictions`; every earlier row unchanged, its clock now
`own`). Pools: brain 271-305 healthy adults per type (PsychAD 214 + HBCC), blood 1,497-1,912 (OneK1K 981 + AIDA 625 +
Terekhova 317; Terekhova's gene symbols mapped to Ensembl through the ARCHS4 gene table, 21.6k of 36.6k); 16.5k-34k
common genes. The external clocks read age where the targets' own controls could not: PD controls now give slopes
0.15-0.51 (r 0.13-0.69, reliability 0.77-0.98, every type measurable; own clocks had slope ≤ 0 in all but OPC). But 17-24
controls still make the years scale wide. Case − control, years [95 % CI]:
(X1) PD (70 PD / 21-24 controls, ages 64-101, `Brain_bank`): microglia +4.9 [−22.3, 61.4] (z +0.12 [−0.60, 0.60]),
microglia − OPC +0.3 [−47.9, 55.7]: both inconclusive, in all 10 gene halves too (medians +3.7 and −1.2).
Exploratory: excitatory neurons +7.2 [1.5, 16.9], oligodendrocytes +16 [2, 171] older in PD; astrocytes +4.8, OPC
+4.7 inside the CI. (X2) RADC (42 AD / 17 controls, 65-89; vascular unmeasurable, slope ≤ 0): astrocyte +4.6 [−1.3,
18.9] (z +0.48 [−0.16, 1.29]): inconclusive in the plain run, but beyond the CI in 9 of 10 gene halves (median +7.8 y,
6.7-12.6); astrocyte − OPC −9.1 [−105, 11.9]: inconclusive (10 of 10 halves; median −4.7), because OPC are older in AD
here (+13.6 [1.2, 109]); microglia +5.6 [−2.5, 38]. As in PsychAD, the glia point older in AD; astrocytes ahead of OPC
does not replicate. (X3) cff99df2, area 9: only 7-9 controls have ≥ 20 cells of a glial type in that region, so every
glial type is unmeasurable (< 10 controls) and both predictions are inconclusive (unmeasurable; summing the regions
would give up to 15 controls but was not pre-registered). (X4) ALTRA (28 CMV+ / 23 CMV−; CD4 T, CD8 T, NK, B, monocyte
measurable, B and monocyte slopes 0.05-0.06): CD8 T +2.4 [−6.9, 16.8], CD8 T − monocyte +6.1 [−43.7, 37.9], B −14.7
[−91.7, 11.9] (90 % CI −60 to 5): all inconclusive (gene halves: CD8 T 0 of 10 hold, median +4.0; CD8 T − monocyte 1 of
10; B 0 fail, median −13.7). Neither replicates nor contradicts Allen. (X5) COVID-19 (156 / 25 blood units; B, NK, DC
unmeasurable, slope ≤ 0): CD8 T −3.7 [−15.1, 10.6], monocyte +4.1 [−37, 66], other T −7.9 [−84, 53]: nothing beyond
the CI. (X6) Allen with the external blood clock (127 / 96, `batch_id`; robustness, not counted): CD8 T +11.4 [7.3,
17.2] holds, but so do CD4 T +4.7 [2.1, 7.5], NK +12.6 [7.3, 19.5] and other T +19.7 [12.2, 34.4]; monocyte +7.3 [−1.2,
19.4], B −2.1 [−7.8, 3.4] (90 % CI −6.9 to 2.5: inconclusive, no longer a fail); CD8 T − monocyte +4.1 [−8.0, 14.1]
inconclusive (own clock: +11.6, hold); CD8 T − B +13.5 [7.3, 21.1]. Reading: CD8 T older in CMV+ holds with a clock
never trained on Allen; the CD8-specific contrast against monocytes does not, and the own-clock "B and NK younger in
CMV+" reverses or vanishes with the external clock (NK −5.4 → +12.6). So the B / NK failures are clock-dependent, not
reproducible across clocks; they stay counted as failed under the own-clock pre-registration but are no longer read as
findings about CMV biology. The external clock sees a broad CMV+ shift in every lymphoid type.
Overall tally (counted predictions; external-clock ones listed apart, replications apart): own clocks 16 scored + 1
pending as before (hold 3, fail 2, inconclusive 11; Down syndrome D1 pending). External clocks 9 scored: first tests 2
(PD P1 microglia, PD microglia − OPC) both inconclusive; replications 7 (RADC astrocyte, astrocyte − OPC; cff99df2 the
same two; ALTRA CD8 T, CD8 T − monocyte, B) all inconclusive, none failed. All told 25 scored: hold 3, fail 2,
inconclusive 20, pending 1. RM33 does not pass; external clocks make small cohorts measurable (slopes > 0) but do not
narrow their CIs enough to decide, since the years scale is still fitted on 17-24 controls. Next: the Down syndrome GPU
job; a pre-registered pooled-regions rerun of cff99df2; and reading contrasts in z (CI widths here are set by small
slopes) as a pre-registered alternative scale.

Design (Anton, same topic: "we have to modify design to allow idea of seeing age difference per system"): his
individual + group loss with the system (cell type; tissue in bulk) as the unit. (0) One clock per system on
chronological age; the person's age is a learned non-negative weighted sum of the system ages; loss = person error +
λ × each system's error; output per person: overall age, each system's bias-corrected gap with a CI split into the shared person-level part and the system-specific deviation, its weight. Bar:
the system-sum model stays within the paired CI of the whole-sample clock in at least 5 of 7 cohorts (RM31's plain
mean lost 0.3-0.7 y). Unit (Anton: "pseudocells ... make it balanced ... save computation but still provide per system distributions"):
a fixed number of 15-cell pseudocells per donor × system (e.g. 30, with replacement for small donors), so every
donor and system weighs the same and compute is fixed; each system's age per person is the mean over its pseudocells,
the spread gives its CI and shows mixed systems. Read by ridge and TabICLv2 on summed expression (Buckley 2023's
setting), against the per-type pseudobulk of RM31; similarity metacells (SEACells-style) as the variant that keeps
sub-states apart.
Annotation bias (Anton: "is it not biased on cell type detection and attribution of cell types to subsystems?"):
coarse classes first; a second, uniform annotation of every cohort by reference mapping (e.g. CellTypist, one
reference) beside the authors' labels, a system gap reported only where the two agree (r ≥ 0.7 across donors); each
type's share and the unassigned share against age, a type that drifts with age flagged; and label-free arms (Anton: "approaches that do not depend on how authors labeled cells"):
clusters of all cohorts' cells on RM28's cell embedding as systems, named afterwards by marker genes; covarying
neighbourhood analysis (CNA, Reshef 2022) for where in cell space age sits; gene programs (cNMF) as functional
systems if the clusters hold; learned soft groups last. Then the known-cause tests
below, on its system gaps.

RM31's per-cell-type clocks (out of fold, TabICLv2) give each donor an age per cell type; their age-adjusted gaps
correlate at r 0.2-0.5 between types, so part of a gap is type-specific, real or noise. Tests where the answer is
known: (1) Alzheimer donors vs controls in the brain cohorts 37a17b78 and 5e57cd50, within processing batch (D9). Bar:
at least one glial type (microglia, astrocyte) shows a larger AD gap than OPCs and oligodendrocytes, beyond a donor
bootstrap CI, in both cohorts. (2) CMV serostatus in Terekhova 2023, if its donor metadata carries it. Bar: the CD8 T
gap is higher in CMV+ beyond the CI and the monocyte gap is not. (3) GTEx per-donor tissue gaps from the bulk clock,
descriptive (how much organ ages agree within a person). CPU only.
Next (proposed to Anton 2026-11-20 in #rna-age > per-cell clock; built and run 2026-11-20, see "External clocks"): for cohorts too small for
own-control clocks, each cell type's clock is trained on other cohorts' healthy donors of the same tissue (pancreas:
islet atlases; brain: PsychAD and HBCC controls; blood: OneK1K, AIDA, Terekhova), the small cohort's cases and controls
scored with it and contrasted within study; its predictions pre-registered before the run. Down syndrome (D1) waits
on the runner's GPU job.
Down syndrome (D1, 2026-11-20, runner's jobs 6552585-6552586, 89d1366): GSE190125 blood, adults, trisomy 21 −
controls +11.7 y [10.3, 13.2] (202 vs 66) with the Atlas fine-tune ensemble `20261110-1329-ens-atlasft-u4u6`: holds;
children (exploratory) +7.3 y [5.6, 9.3]. Tally: 26 scored, 4 hold, 2 fail (the clock-dependent CMV B result), 20
inconclusive.
Z-unit scale (pre-registered 2026-11-21, before any rerun; desk #79, its default applied while Anton is away, the
other option being years on cohorts with ≥ 50 controls only): every counted prediction is also scored on the gap in
control residual SDs (`delta_z`, already in the contrast) with the same rules: `accelerates` holds if the 95 % CI is
above 0, fails if below 0 or the 90 % CI lies inside ±0.11 z; `no_acceleration` holds if the 90 % CI lies inside
±0.11 z, fails if the 95 % CI lies wholly beyond it (0.11 z: the ±2 y band converted at the median slope / residual SD
of the 108 measured types, IQR 0.07-0.17; the first commit, 0c8275c, said 0.3 z with a wrong claim that it matched
±2 y, corrected in the next commit before any rerun). The z verdict counts only where every type it touches is measured (positive
control slope, reliability ≥ 0.5): the z scale drops the division by the slope, not the rule that the clock tracks
age. The year verdicts stay as they are and are reported beside. Plus the pooled-regions rerun of cff99df2 (external
brain clock, every region a donor has summed per type; tag `cff99df2-pooled`) with the area-9 run's predictions
(astrocyte, astrocyte − OPC counted). Disclosure: the 95 % z intervals were already in `sys_gap_contrast` and the lead
had seen year-scale results; the 90 % z intervals and the gated z verdicts are new. Bar for RM33 as Anton set it: most
counted predictions hold on the z scale, and the failures are reproducible (they fail on both scales and in the
gene-half guards), read as findings. Code: `verdict_z`, `gate_z`, `Z_MARGIN` in `sys_gap.py`. Reruns (runner): the
commands that wrote the current own-clock, external and bulk-score rows, plus `sys-gap-external --targets
cff99df2_pooled`; the year verdicts must come out identical (seeded), which doubles as a reproducibility check.
Z-unit outcome (2026-11-21, runner's reruns from 8b511e6, logged 7809f8d; read by the lead): year verdicts reproduced
exactly (781 of 781 rows). Counted predictions (31, guard none): z verdicts hold 3 (Allen CD8 T, Allen CD8 T −
monocyte, Down syndrome blood), fail 3 (Allen B, Allen memory B, and one new: Allen CD56dim NK, inconclusive in years),
inconclusive 25. Every verdict but that one matches the year scale. The pooled cff99df2 run does not help: astrocytes
become unmeasured (reliability < 0.5). Reading: the small cohorts are underpowered on any scale, not slope-limited:
the inconclusive predictions have a median 95 % CI width of 1.34 z with a median 22 controls, against expected effects
of a few tenths of a z. Neither scale (desk #79's two options) decides them. What can: pooling cohorts per condition
(RM34, desk #39's per-condition meta-analysis, default yes), so RM33's next step is that, not another scale. RM33's bar
(most counted predictions hold) is not met; the decided results are the large cohorts' (AD astrocytes in PsychAD,
CMV in Allen, Down syndrome).
Per-condition pooling (pre-registered 2026-11-21 before it was computed; desk #39 default; code `sys_gap_meta.py`, CLI
`sys-gap-meta`): every counted prediction measured in ≥ 2 cohorts is pooled on the z scale by random-effects
meta-analysis (DerSimonian-Laird; SE = bootstrap 95 % CI width / 3.92), one estimate per cohort: its own clock where
every type involved is measured, else the external clock where it is. Pools: Alzheimer's (PsychAD, RADC, cff99df2
area 9): astrocyte, astrocyte − OPC, microglia, all `accelerates`; CMV (Allen, ALTRA): CD8 T, CD4 T, CD8 T − monocyte
`accelerates`, monocyte, B `no_acceleration`; sarcopenia (GSE111016, GSE167186, the headline bulk ensemble): muscle
`accelerates`. Scored with the z rules (±0.11 z). Disclosure: each cohort's estimate was already seen; what is new is
whether they add up. Next after it: more cohorts per condition from RM34's downloads (SEA-AD for Alzheimer's, HIHA for
CMV) run through the same clocks, pre-registered as replications.
Pooling outcome (2026-11-21, lead, `sys_gap_meta.parquet`): 9 predictions pooled from 2 cohorts each (cff99df2 had no
measured astrocyte or microglia; I² = 0 everywhere). Hold 5: Alzheimer's astrocyte +0.71 z [0.50, 0.93], astrocyte −
OPC +0.33 [0.09, 0.56], microglia +0.44 [0.26, 0.61]; CMV CD8 T +0.33 [0.09, 0.56], CD8 T − monocyte +0.44 [0.17,
0.72]. Fail 1: CMV B −0.36 [−0.59, −0.14] (predicted no change; it reads younger in both cohorts, a reproducible
finding). Inconclusive 3: CMV CD4 T −0.06 [−0.30, 0.18], monocyte −0.15 [−0.37, 0.07], sarcopenia muscle +0.38
[−0.14, 0.90]. Caveat: the Alzheimer's pools are carried by PsychAD (≈ 450 donors against RADC's ≈ 40), which held on
its own; pooling's new information is that the smaller cohorts agree in direction (no heterogeneity), and that CMV's
CD8 T and B results replicate. With pooling, the pooled predictions meet Anton's bar for these systems (most hold, the
failure reproducible); the conditions with one cohort (T2D, Parkinson's, Down syndrome) stay as they were.
Replications (pre-registered 2026-11-23 by the lead, Anton away, before any download or computation).
- **HIHA dropped as a CMV replication.**
  - Its adult cells are all `is_primary_data` false: they duplicate another Census dataset. Very likely the Allen
    cohort (ff4235bb) that already carries the CMV result, under other donor ids.
  - Its 16 primary donors are 11-12 years old.
  - The CMV pool stays Allen + ALTRA.
- **SEA-AD (DLPFC, "Whole Taxonomy", 6f7fd0f1, 1.40 M cells, 83 donors, 53 GB) as an Alzheimer's replication.**
  - Its donors (Seattle ACT/ADRC) share no cohort with PsychAD, RADC or cff99df2.
  - Cases and controls by neuropathology if the obs carries ADNC: Intermediate or High against Not AD, Low left out.
    Else the clinical label, dementia against normal. Which one applied is said with the result.
  - Read by the external brain clock (`sys-gap-external`, a new target `seaad`), with AD_EXT's counted predictions:
    astrocyte `accelerates`, astrocyte − OPC `accelerates`; microglia exploratory as in RADC.
  - Scored with the z rules, then added to the Alzheimer's pools (`sys-gap-meta`).
  - Bar: a replication holds if SEA-AD's own verdict is not a fail and the pooled verdict stays `holds` with SEA-AD in.
    Inconclusive alone (expected with ~80 donors and few young controls) is reported as such.
  - Steps: runner fetches (`positive-controls-fetch 6f7fd0f1-a2ed-4ff1-80d3-33dde731cbc3`), then `census-donor-obs` and
    `census-pseudobulk --by-cell-type` for it. The lead adds the target once the obs columns are seen.
  - Amendment (2026-11-23, after the donor table, before any gap was computed). The obs carries ADNC: High 39,
    Intermediate 20, Low 12, Not AD 9, Reference 3 (young neurotypical).
    - Exact ages: 45 donors are 90+ (binned). Not AD has only 4 exact ages, below `min_controls` 10, so the arm as
      pre-registered is expected to be unmeasurable.
    - Added and reported beside it: the NIA-AA split, Not AD + Low + Reference against Intermediate + High
      (24 controls, 14 with exact ages; 59 cases).
    - Built in 6c66b27: targets `seaad` (as pre-registered) and `seaad_niaaa`, plus the pools "Alzheimer disease +
      SEA-AD (adnc|niaaa)".
    - Commands: `sys-gap-external --targets seaad,seaad_niaaa`, then `sys-gap-meta`.
  - **Outcome (2026-11-23, DECISIONS): holds.**
    - The ADNC arm is unmeasurable (4 controls).
    - The NIA-AA arm (24 vs 11) is inconclusive alone, in the predicted direction: astrocyte +0.74 z, astrocyte − OPC
      +0.46, microglia +0.55.
    - All three Alzheimer's pools hold with SEA-AD in, I² 0.
    - RM33's open work is now the conditions with one cohort (T2D, Parkinson's, Down syndrome) and a CMV
      replication. No independent adult CMV cohort is on disk.
Second cohorts for type 2 diabetes and Parkinson's disease (pre-registered 2026-12-26 by the lead, Anton away,
before any gap was computed; only arm sizes, ages, labels, timepoints and splits were looked at).
- **How they were picked.** From the inventory (`positive_controls_inventory.parquet`, 26 passing T2D and 33 passing
  Parkinson's rows), keep a study that is already on disk, does not share donors with the first cohort, has at least
  15 controls with exact ages, and, for a bulk study, has no sample in the clock's train split.
  - Left out: GSE184050 (T2D blood) and GSE68719 (Parkinson's BA9 bulk), because both are in the train split.
    GSE81608 and E-MTAB-5061 (islets), because they have fewer than 15 donors per arm. The cerebellum set e88a8e7c,
    because it has 16 controls and our brain pool holds no cerebellum. The ASAP and Zenodo brain sets, because they are
    not on disk; they wait for a later download.
- **Type 2 diabetes, skeletal muscle bulk (GSE202295, vastus lateralis, ARCHS4 counts).**
  - Donors: 21 T2D and 17 with normal glucose tolerance (NGT), all men, aged 46-68. Each was biopsied three times
    around one exercise bout (basal, post, recovery): 111 samples, 38 donors.
  - Clock: the headline ensemble `20261111-0747-ens-mlp3t2-plus-atlasft2`, its own saved predictions reused as they are.
    Every sample of the series is in the test split, so nothing of it trained or tuned the clock.
  - Unit: one per donor, the basal sample. The post and recovery samples give each donor's test-retest reliability
    (Pearson r of basal and recovery gaps, NGT donors).
  - Gap and contrast: the bulk rules above (bias line on NGT donors, `gap ~ case + age + age²`, no sex term because all
    are men, no batch because there is one platform; 2,000-draw donor bootstrap with the line refitted per draw).
  - Prediction (counted, a first measurable T2D test, since the islet cohort could not be measured): T2D muscle reads
    older than NGT muscle. It holds if the 95 % CI is above 0, fails if it is below 0 or the 90 % CI lies inside ±2 y,
    and is inconclusive otherwise. It also gets a z-unit verdict for pooling.
  - Exploratory: the mean gap over a donor's three samples as the unit; BMI added as a covariate; the Atlas fine-tune
    pair's predictions, if it has saved predictions for these samples.
  - Expected power: low. The sarcopenia cohorts, with 16 to 20 per arm, gave CIs of ±2-3 y. Inconclusive would be
    reported as inconclusive.
- **Parkinson's disease, dorsolateral prefrontal cortex single cell (PsychAD 37a17b78).**
  - Cases: donors whose labels are only Parkinson's disease, with or without "dementia" (26: 7 and 19). Donors who also
    carry Alzheimer's disease, schizophrenia or progressive supranuclear palsy leave (7: 4 schizophrenia, 2 AD, 1 PSP; first written as 6, corrected before any run). Controls: `normal`. Donors with
    binned ages leave clock line and contrast, as in stage 0.
  - Donors: PsychAD shares none with the first Parkinson's cohort (d3cb449b, five regions, other brain banks).
  - Clock: PsychAD's own stage-0 clocks, the same folds, fold models and bootstrap draws as the Alzheimer's run. Each
    Parkinson's case is scored by its fold's model, so no new training happens. PsychAD's batch covariate is unchanged.
  - Predictions (counted, replications of the first cohort's two counted predictions): microglia accelerate in
    Parkinson's; microglia − OPC > 0. Rules as in the CMV pre-registration, and z-unit verdicts. Each is then pooled with
    d3cb449b's external-clock rows (`sys-gap-meta`, pools "Parkinson disease"). A replication holds if PsychAD's own
    verdict is not a fail and the pooled verdict holds.
  - Exploratory: every other coarse type; Parkinson's without the dementia label alone (7 donors); the gene-half guard
    on the two counted predictions.
  - Caveat: the first cohort sampled motor, visual and prefrontal cortex, the globus pallidus and the vagal nucleus,
    summed per donor. This one is prefrontal cortex only, so a difference between them may be regional.
- **Steps.** The lead builds both, on a `build/` branch with tests: a GSE202295 label rule in
  `positive_controls_bulk.py` and its `BulkControl` rows; a second PsychAD condition in `sys_gap.py`; the new pool in
  `sys_gap_meta.py`. Then the runner runs `positive-controls-bulk-labels`, `bulk-controls-score`,
  `sys-gap --cohorts pd2 --guards` and `sys-gap-meta`, all CPU.
- **Outcome (2026-12-26, run by the runner in f488f7b, read by the lead): both counted predictions are inconclusive,
  and neither fails.** Rows are in `sys_gap_predictions` (cohorts `GSE202295` and `37a17b78-pd`), `sys_gap_type` and
  `sys_gap_meta`.
  - Type 2 diabetes muscle shows no age gap. The clock reads age well in this cohort (r 0.70 with age on the NGT
    donors, line slope 0.83, basal-to-recovery test-retest r 0.59), but the counted gap is +0.04 y [−3.6, 4.2]. The
    exploratory variants agree: the donor mean is +1.0 y [−1.8, 3.9], with BMI it is −0.3 y, and the Atlas fine-tune
    pair gives +0.4 y. It is inconclusive because the 90 % CI is wider than ±2 y. With 21 against 17 donors this was
    expected.
  - In PsychAD, Parkinson's microglia read younger, not older, but not beyond the CI: −4.4 y [−10.7, 2.6]. Microglia −
    OPC is −5.4 y [−12.1, 2.0]. Every type's own clock reads age (r 0.48-0.80), and all 10 gene halves give
    inconclusive for both predictions.
  - Pooled with the first cohort (d3cb449b, external brain clock, 91 cases and 100 controls in all, I² ≈ 0), microglia
    score −0.14 z [−0.48, 0.20] and microglia − OPC −0.26 z [−0.64, 0.12]. Both are inconclusive. The upper bounds do
    say that a microglia acceleration larger than about 0.2 z is unlikely in these cortical regions.
  - Exploratory only, not read as a result: PsychAD's vascular cells read +15.6 y, with a 90 % CI above 0 but a 95 % CI
    that crosses it, on a weak clock (slope 0.24).
  - Tally of counted predictions: these three join the 11 inconclusive. The bar is unchanged: most decided predictions
    hold, but most predictions are undecided.
  - Next for these two conditions: nothing on disk has more power. A larger Parkinson's cohort that samples the
    substantia nigra (the ASAP brain atlas, 8 regions, in the inventory's web search) would be the next test, after a
    download and a pre-registration. Type 2 diabetes waits for an islet or muscle cohort with at least 40 donors per arm.

## RM13 — A manuscript draft of the results (plan line 5)

**State:** unattended (kept in the private repository longevity-genie/rna-age-manuscript since 2026-12-31, desk #279's default applied): draft v0.2 done 2026-12-27 (prose in every section; accuracy on the clean test set, ridge 10.36 y and training
median 18.7 y; headline clock against tAge and ClockBase, 6b00053; disease-gap intervals from the health-eval rerun at
3a15212; seven figures by `rna-age manuscript-figures`, 1ae8cb8; about 60 numbers checked against their tables). Kept
outside git, the repository being public (desk #23's default applied 2026-11-13). Citations in 2026-12-28: 56
references, each checked against its DOI record, and the claims they did not support reworded (methylation clocks
"most accurate", transcriptomic clocks all relative, ClockBase as a second clock, the Parkinson's midbrain, heart
failure on small-RNA data). Open before any submission: four references to settle (GTEx v10, Bgee 15.2, the
BulkFormer-Atlas checkpoint, two cohort papers), a reporting-guideline pass, venue and authors · **Owner:** lead

Outline, methods and figures regenerated from the recorded runs (D4 clean table, D6 health clock, RM10 tests),
kept in the private repository longevity-genie/rna-age-manuscript until Anton decides where it is published.

## RM38 — Leave small-RNA libraries out of the merged table

**State:** building (exclusion landed on the build branch; takes effect at the next `rna-age parse archs4` and merge) · **Owner:** lead

ARCHS4 holds 515 size-fractionated (small-RNA) libraries in 7 studies; 421 passed the exclusions and sit in every split
(85 train, 139 validation, 197 test). A gene-level clock does not read them: on the 197 test samples the headline
clock's predictions do not follow age (r −0.11). Without them the headline's test error is unchanged (median 5.31 y;
mean 7.50 against 7.46, run 20261111-0747-ens-mlp3t2-plus-atlasft2), so no reported number moves. The disease-stage test
on heart-failure class (GSE53080) rests only on such libraries and is given no weight in the draft. Build: an
exclusion reason `small_rna` in the merge, keyed on ARCHS4's `library_type` containing "size fractionation", with a
test; applied when the table is next rebuilt, never mid-comparison.
