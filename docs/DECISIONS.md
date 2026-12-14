# Decisions

The calls settled with the maintainers, one section each, `## Dn — the call (date)`, newest last: what was decided,
why, and the alternative it rejected. A call is never edited after the fact; a later one that changes it says which
it amends.

## D1 — Seats: a runner and a lead, tracked, on genie's organisation (2026-11-10)

The repository adopts the seats kit (agent-seat-blueprints, v0.1.168), with the kit's adoption wizard run by
winternewt from a laptop. The answers, as given:

- **Maintainers:** antonkulaga, the author, and winternewt. Either one's word decides.
- **Where the seats run:** on the cluster's login node, where the pipeline's jobs are submitted. The laptop the
  wizard ran on only drafted: no leak gate, no site id and no chat account were set up on it.
- **The organisation and the desk:** genie's (Anton's Zulip organisation, the desk `longevity-genie/desk`, whose
  secretary makes the seats' accounts). Rejected: no organisation, which would leave the seats' questions in their
  sessions, unseen from a phone.
- **Seats:**
  - `runner` (`docs/seats/RUNNER.md`): keeps the pipeline's jobs running, logs every run in `docs/experiments.md`
    and `data/output/runs/`, keeps `STATUS.md` and the report current, and judges nothing a result means beyond its
    correctness gates. Grant: commit, `git pull --ff-only`, push `main` as a fast-forward, its own jobs within its
    share, the report's private page. Designed from the kit's seat draft for this repository. The overnight loop
    already working the repository on the cluster becomes the runner, in place.
  - `lead` (`docs/seats/LEAD.md`), added by winternewt during the wizard ("add lead also"): owns the plan, a new
    `docs/ROADMAP.md`, and this file, designs what is built next with the maintainers and builds it. Grant: commit,
    push `main` as a fast-forward, release tags. Taken by a new session on the cluster. Rejected: the plan kept in
    `STATUS.md`, shared with the runner (two seats writing one file, which the kit's plan watcher cannot read).
- **Tracked, not an overlay:** `.claude/settings.json` pins the kit and `.blueprints.toml` is committed, so every
  clone, and every collaborator's agent, loads the kit. Winternewt's call, made although every commit of the last 30
  days is antonkulaga's (his agent's loop): the seats change those sessions too. Going to an overlay later is
  `bin/overlay.py untrack`, a pull request.
- **The team file** is on the desk (`teams/rna-age.toml`), not here: the repository is public.
- **Cluster facts stay off the trunk:** the runner's share is a placeholder until the organisation's rigger proposes
  it and the maintainers decide; partitions, the account and nodes stay in the git-ignored `slurm/env.local.sh`.

## D2 — A KronLSTM expression encoder, Geneformer-style ranks first, bulk first (2026-11-11)

Anton (#rna-age, 2026-11-11 ~01:00): "kronlstm is fast to train so no needs to make it neccesary small. Also, in
geneformers there were other ideas, like they use scRNA-Seq and then trained transfromers on gene symbols ordered by
expresison ranks, can you run investigation (not neccessary in bulk but maybe in sc,, depends on what works) if we
can use kronlstm with similar approach". The lead's proposal before it (a small genome-ordered model first, its
bar, three attempts) was answered by this message; the lead settled the rest as its defaults:

- **Two input encodings, one model:** Geneformer's rank-value encoding (each sample's genes sorted by expression
  normalised by the gene's training-set median, the top 2,048 gene ids as tokens) and a genome-ordered encoding
  (the 20k HVGs along the genome, each token a gene embedding plus its log-CPM). A bidirectional KronLSTM
  (kron-fm's `kron_core`) reads either; a mean over tokens feeds an age head.
- **Bulk first**, because the labelled splits, the MLP reference and the evaluation exist there; single cells
  after, through the same rank tokenizer, if bulk says the encoder is worth it.
- **Supervised from scratch first, masked-gene pretraining on all ARCHS4 second**, the second only if the first
  is within reach of the bar: pretraining is days of GPU, and Geneformer's gain came from it.
- **The bar:** a single model beats the single MLP on 20k HVGs on validation by more than 0.5 y (run-to-run noise);
  three attempts with no gain above it end the line as a reported negative.
- **kron-fm as an optional dependency** (`uv sync --extra kron`), pinned to a commit: kron-fm is public, and the
  kernels need CUDA, so the base install stays without it.
- Rejected: a deliberately small model (Anton: no need); single cells first (no labelled split or reference yet).

## D3 — D2 amended after its critic: leakage, the bar, ablations, pretraining not conditional (2026-11-11)

A fresh critic read D2 alone (the lead's step before building); its must-fixes, as the lead settled them (Anton away;
each reversible, listed for his review):

- **No leakage:** every tokenizer statistic (the per-gene medians of the rank encoding, the HVGs, the value scaling)
  is computed on training samples only; masked-gene pretraining reads only training-split studies, never a
  validation or test study, although ARCHS4 holds them.
- **The bar is paired and by study:** three seeds of each KronLSTM arm against three seeds of the 20k-HVG MLP
  trained on all health states (same samples, same splits); the arm passes only if its mean validation MAE is lower
  and the 95 % CI of the difference, bootstrapped over validation studies, excludes 0. Reported per source (GTEx,
  ARCHS4, Bgee) and on pseudobulk transfer, never only pooled. Test is read once, for the arm that passed. Replaces
  D2's fixed 0.5 y margin and "three attempts".
- **The encoder is separated from the encoding:** an MLP on the same rank encoding (each gene's rank score, 0 when
  outside the top L), and the genome-ordered arm against the same genes in a shuffled order. A result is the
  KronLSTM's only where it beats both its own ablation and the MLP.
- **The context length is swept**, 512 / 2,048 / 4,096 tokens on the rank arm, one seed each, before the three-seed
  runs; parameter counts and epochs are recorded with every run.
- **Pretraining is not conditional:** a masked-gene pretraining probe on training studies runs whatever the
  from-scratch result, since Geneformer's gain came from pretraining; a from-scratch failure is reported as
  "from scratch", never as the line's end. It is its own plan item, after the from-scratch code lands.
- Single cells stay out of this item: the bulk medians do not carry to cells (mostly zero); a cell tokenizer needs
  its own statistics (non-zero medians, as Geneformer) and is planned only on a bulk result.

## D4 — A plate single-cell series is excluded whole; meningioma is a tumour (2026-11-11)

Found by the lead while building RM10 and RM11 (Anton away; both follow the repository's rules, the threshold is a
constant the lead picked, listed for his review):

- **Single cells:** ARCHS4's per-sample single-cell probability (> 0.5 excluded) misses plate-based protocols,
  whose cells score just under it: GSE116672 (viscRNA-seq, 1,161 cells of 10 dengue patients, median 0.45) was
  11 % of the exact-age test set; GSE152197 (1,215, 32 donors) and GSE249746 (545, 3 donors) were in training. A
  series whose samples' median probability exceeds **0.4** is now excluded whole: 169 series with then-eligible
  samples, 5,308 samples (3,866 train, 132 val, 1,310 test). Rejected: 0.3 (39 more series, 866 samples, more
  borderline low-input bulk among them); a samples-per-donor rule (donor ids are mostly missing).
- **Tumours:** meningioma (471 eligible samples, 5 studies) and other benign or CNS tumour names join the tumour
  flag; the no-cancer rule already required it.
- Both take effect at one re-parse of ARCHS4 and a re-merge (RM12). Splits are hashed per study, so no remaining
  study changes side. Every result before RM12 includes these samples; `kron-compare` and `robustness` read only
  currently eligible samples, and the headline is re-scored on the new table before it is quoted again.

## D5 — Ablations dropped; KronLSTM from scratch is behind (2026-11-11)

Anton (#rna-age, 12:41): "do not resume ablation, we have more important stuff to do than numerous ablation
experiments". The rank-MLP ablation of D3 is cancelled; D3's other ablation (the shuffled genome order) is dropped
with it. The from-scratch context sweep ended at validation MAE 13.95 y (2,048 tokens; 512: 14.41; 4,096 stopped at
epoch 3, 14.52) against ~8.7 for the 20k-HVG MLP, so the KronLSTM line is behind by ~5 y without telling encoding
from model apart. What comes next for it (one pretraining run, or stop) is asked of Anton; until he answers, no new
KronLSTM run starts.

## D6 — The reported health clock: the three-seed health-aware fine-tune; KronLSTM stopped (2026-11-12)

The lead's calls (Anton away; each reversible, listed for his review):

- **The reported health clock is the mean of the three health-aware Atlas fine-tunes on the clean table**
  (`20261112-0022-ens-atlasft-rank1-3s`): aging-linked within-study gap +2.94 y [1.24, 4.74] over 33 unseen studies,
  0 of 200 label shuffles reach it, neurodegenerative +4.68 [1.46, 7.96], test MAE 10.6. The gap is the stable
  part (+2.85 to +3.09 across seeds); accuracy moves ~0.9 y. Rejected: the health ensemble with the MLPs (test 9.5,
  gap +2.79, but the MLPs dilute the neurodegenerative signal to n.s.), kept as the accuracy-balanced variant; and
  the earlier health ensemble (its fine-tune trained on the pre-D4 table). The plain headline stays the age clock.
- **KronLSTM for rna-age is stopped** (RM8, RM9 canceled): the question to Anton (#rna-age > decisions, asked
  2026-11-11 12:42) went unanswered to its date, and its default was to stop. From scratch it trailed the plain MLP
  by ~5 y on validation; the pretraining code (412030a) stays in the tree for a later try.

## D7 — Tabular foundation models as single-cell aging clocks (2026-11-12)

Anton (#rna-age, 2026-11-12 ~01:10): "let's make some tests and see", to the lead's proposal: single-cell cohorts are
small tables (the label is the donor's age, a cohort has a few hundred donors), the regime in-context tabular models
are built for, unlike bulk where they lost (200 PCs of 20k genes, ~47k samples).

- **Data:** the seven cohorts with per-donor cell-type pseudobulk on disk (blood: 981, 625, 261 donors and Terekhova's
  166 people; brain: 1,042, 300, 152 donors). Per representation: the donor's whole pseudobulk and each cell class
  alone (≥ 20 cells in ≥ 50 donors).
- **Protocol:** 5-fold cross-validation grouped by person; inside each training fold the 500 most variable genes,
  standardised on the fold (500 fits TabICLv2's feature budget); models TabICLv2 (no licence key needed), ridge and a
  small network (128-32).
- **The bar:** TabICLv2's MAE minus ridge's on the same donors, 95 % CI from resampling donors, excludes 0 in its
  favour, in at least two cohorts. Reported per cohort and cell class.
- Rejected: TabPFN (needs a Prior Labs key, D5's context); more genes through PCA (what failed on bulk).

## D8 — Scoring the CD4 T-cell Perturb-seq with the CD4 T clock (2026-11-12)

On Anton's word ("download virtual cell data", 2026-11-12), the lead's design, written before any screen profile is
scored:

- **Clock:** ridge on the CD4 T-cell pseudobulk of all 981 donors of the largest blood cohort (`3faad104…`), genes
  shared with the screen's probe panel, the 2,000 most variable. Ridge, not TabICLv2: one model scores ~100k
  profiles, and RM16 found ridge within ~0.8 y of TabICLv2 in that cohort.
- **Readout:** relative only. Each profile's shift = its prediction minus the mean of the non-targeting guides of
  the same donor and condition; per gene and condition the mean shift, with an empirical p against the
  non-targeting guides' own shifts. Absolute ages in the screen are not read (cultured cells, Flex probes).
- **The check, before reading any hit:** per condition, the per-gene shifts correlate (Spearman, two-sided p < 0.05)
  with the paper's own predicted aging effects of the same perturbations
  (`aging_prediction_condition_comparison_regulator_coefficients.csv`, their CD4 T rows). If they do not, the hit
  list is reported as not validated. The sign of their coefficients is read from their paper before the comparison.
- Rejected: the per-cell files (~1.8 TB); absolute predicted ages.

**D8 outcome (2026-11-12, RM17 done, 5ecdf24):** the check passed in every condition: Spearman ρ 0.26 of the per-gene
shifts against the paper's coefficients (p < 1e-36, ~2,400 regulators each; ρ ≈ 0.4 on their strongest fifth), in
the same direction (their positive coefficient is a knockdown that looks older: the preprint's Fig. 5B and the authors'
code), and within each cell-count tertile (ρ 0.23-0.32). No single gene passes FDR 5 % with the empirical null; the
hit list waits for RM19's fitness correction.

## D9 — Patients-vs-controls tests on single-cell cohorts are read within processing batch (2026-11-12)

RM18's lupus gap (+4.8 y on every clock, p 0.001) vanished within the balanced processing batch: batch 1 held only
controls and batch 2 mostly patients. From now on, a single-cell disease gap counts as a finding only when it is
tested within batch (labels shuffled within batch), with the batch read from the dataset's own per-cell metadata
(`donor_obs/*.mixed.parquet`). Where the release has no batch, the result is reported as unadjusted, never as a
finding. Sex and ancestry are checked too, but they did not stand in for batch here.

**D8, RM19 outcome (2026-11-12, `rna-age perturb-hits`, 1efb19b):** after removing each knockdown's cell-loss trend
(shift on log cells over the non-targeting median; the trend turned out nearly flat), 16 genes pass FDR 5 % in two or
more conditions with one sign. Older: CCT3, HSPE1, UQCRC1, NSMCE3, GSPT1, METAP2, MTHFD1, TSG101, PRCC, EFR3A, and the
TCR genes CD3D and ZAP70 (when stimulated). Younger: SOD1, LSM8, FBXO5, KIF18B, RBSN. Of the 20 hit × condition pairs
the paper also scores, 19 agree with its sign. Most are essential genes, and cell count is a weak fitness proxy; read
them as candidates, not as findings.

**RM21 outcome (2026-11-12, runner, 3487491/ea8cdd9; reviewed by the lead):** an ESM-2 (650M) embedding of the
knocked-down gene's protein does not predict a knockdown's age effect. The bar (beat the training mean and a ridge on
shuffled embeddings, both CIs above 0) is met in 2 of 12 tests, both trivially (ρ 0.03-0.05 for our clock's Stim48hr
shifts, skill ≤ 0.005), and in none for the study's coefficients; label-shuffle |ρ| ≤ 0.04. Failed: what the protein
is says almost nothing about what its knockdown does to age here, and per-gene shifts resting on one guide cap any
predictor. RM20 should not lean on gene embeddings for its held-out genes.

**RM20 outcome (2026-11-12, runner, fdf1310/8050fc1; reviewed by the lead):** the multitask network (age + Marson
knockdown Δ, DEG-weighted) fails its bar. Δ on held-out genes: DEG recall@50 0.052, below the training mean's 0.085 and
ridge's 0.091. Age MAE: 10.64, level with the network without the Δ head, while a ridge gets 8.17. Predicted shifts
against the paper's coefficients: ρ −0.03. One lead remains, RM24: the rank arm's clock on measured profiles, ρ 0.30
vs placebo 0.23 vs RM17's ridge 0.25, on one seed.

**RM24 outcome (2026-11-12, runner, aad5a37; read by the lead):** RM20's rank term passes both bars fixed before the
run, over 5 seed pairs: rank minus placebo ρ +0.056 [0.035, 0.071], rank minus RM17's ridge +0.029 [0.009, 0.049]
(seed 2 by 0.001), at age MAE 8.66-8.78 against ridge's 8.17. Read with what the term trains on: it ranks the
training genes' knockdowns by the paper's own coefficients, so the held-out ρ is that axis generalising to new genes,
not an independent check like D8's. Lead's reading: real but small (+0.03 ρ for −0.5 y of accuracy); the multitask
line is parked, not adopted. The clock stays ridge / TabICLv2; the rank term returns only if a use needs the paper's
perturbation axis inside the clock.

**RM23 outcome (2026-11-12, runner, 0c93566/07352db/388433b; read by the lead):** canceled: no released MaxToki can
be tested fairly. The temporal 217M's age answer does not track true age (Spearman 0.02-0.10 on 150 validation
prompts; the paper's 217M answers through a regression head not released), and its knockdown effects sit inside the
shuffle null against the screen (ρ −0.03 to +0.01). Neither released 1B has time tokens (a stage-1 model, and a
training checkpoint with genes and query tokens only), so the age gate cannot be computed; no 1B was downloaded. It
returns only with the 217M head or a temporal 1B from the authors (an outside contact: Anton's call; default none).

**RM22 outcome (2026-11-12, runner, 705332b/8c9766c; reviewed by the lead):** fails its bar, 0 of 7 cohorts. Frozen
Geneformer V2-104M start-token embeddings (at most 200 cells per donor, averaged per donor) into TabICLv2, against the
2,000-gene pseudobulk TabICLv2 on the D7 folds: MAE worse in 5 cohorts (+0.43 to +2.08 y, CIs above 0) and tied in 2
(+0.09, −0.07); the CD4 T rows are worse in all 4 blood cohorts. Limits: one model and seed, no fine-tuning, a
200-cell cap against all cells for pseudobulk; Tahoe-x1 was not run (it needs bf16 and FlashAttention). Reading: on
these cohorts a frozen single-cell model's embedding carries less age than the genes it reads; the expression clocks
stay on genes, and continued pretraining of an expression encoder is not planned on this evidence.

**RM25 outcome (2026-11-13, runner, job 6439059, 0cd6a88; read by the lead):** fails its bar by far. TabICLv2 on 2,000
standardised HVGs with a nearest-study context (4,000 training samples, at most 200 per study): test MAE 15.30 y,
r 0.51, bias slope −0.69 (8,843 samples), against the bar of 9.1 (the 20k-HVG MLP's 8.1 plus 1 y); the first try
(200 PCs, random 10k context) was 15.7. Predictions shrink to the context mean. Reading: on bulk, with tens of
thousands of heterogeneous samples, an in-context regressor cannot replace a trained network; TabICLv2 stays a
single-cell clock (D7), where tables are a few hundred donors. No fine-tuning step.

**RM18 outcome (2026-11-13, lead; steps 1-2 above in the plan's history, `clock_compare_same_donors.parquet`,
`clock_compare_disease.parquet`):** done with step 3 canceled for want of data. Accuracy: on the same blood donors the
bulk clock, never trained on them, ranks age as well as the single-cell clock or better (r 0.80-0.92 vs 0.77-0.85);
it reads single-nucleus cortex 10-39 y young; gap agreement between the two 0.35-0.64. Unhealthy cohorts: no clock
shows a patient-control gap that survives processing batch (COVID none; lupus withdrawn, D9). Interventions: a search
of CELLxGENE, GEO, ArrayExpress and the literature (2026-11-13) found no public paired before/after single-cell blood
data for calorie restriction, fasting, exercise training, metformin, rapalogs, senolytics, NAD precursors, plasma
exchange, thymus regeneration, bariatric surgery or smoking cessation; those designs exist only in bulk or cytometry,
and the bulk ones were RM10's tests. What exists: long-COVID recovery series (GSE262861, 20 donors × 3 time points,
time confounded with pooling batch; GSE270479), autologous transplant series of 3 patients each, and gender-affirming
testosterone (Lakshmikanth et al. 2024, 23 donors, mostly stimulated PBMC). None is an aging intervention with enough
donors and clean pairing; they stay ideas, not plan items.

**RM26 outcome (2026-11-13, runner, 7afe44c/c624a5c/35d2685; read by the lead):** fails its bar, narrowly. The 20k-HVG
MLP (3 seeds per arm, genes recount3 measures) trained with recount3's 3,289 new adult samples against the same recipe
without them, on the unchanged test (8,843 samples, 212 studies): 7.73 vs 7.90, −0.17 y [−0.39, +0.02]; per seed the
arm is 7.99 / 7.87 / 7.80 against 7.92 / 8.32 / 7.99 (better in 2 of 3 pairings), not resolved by study. Bgee's 4 test studies gain −0.64 [−1.64, −0.20].
Against the 7.46 headline the arm alone is +0.27 [−0.14, +0.69] (it lacks the two fine-tunes). The 494 recount3
samples of new test studies score 11.2 y, far worse than the old test: those studies are harder or their labels
noisier, and they are the honest estimate for studies outside ARCHS4. Reading: 3 % more samples buys at most ~0.2 y;
the headline stays on the old table, no fine-tune retrain, and the recount3 source stays in the tree for later use
(e.g. as an external test). More data of the same kind is not where the next year of error is.

**RM27 outcome (2026-11-13, lead's code cefc4fc, runner's job 6470599; read by the lead):** fails its gap bar. The
health MLP (within-study ranking + disease head) with a Pasta-style age-order term (81k same study × tissue control
pairs ≥ 20 y apart) against the same recipe without it, 3 seeds each: aging-linked within-study gap 2.69 vs 2.55 y
(seeds 2.71 / 2.95 / 2.40 vs 2.30 / 2.44 / 2.92), below the bar of 2.9 and inside the seed spread; control test MAE
9.12 vs 9.39, so the term costs nothing and may help accuracy slightly (not tested for significance). Best seed:
200 within-study shuffles, null +0.01, p 0.005. Reading: ordering ages within a study does not sharpen the disease
gap; the health clock stays D6's. The term may return as a cheap regulariser where accuracy is the aim.

**RM28 outcome (2026-11-13, lead's code ee227b2, runner's jobs; read by the lead):** fails every bar. Our own
single-cell encoder (a masked autoencoder over 2,000 genes, 15M parameters, pretrained on 696k healthy cells of 513
donors outside the evaluation cohorts), in three arms, read out on the 7 cohorts against the best pseudobulk clock,
mean MAE difference in years (0 of 7 cohorts better in every column):

| arm | frozen + ridge | frozen + TabICLv2 | fine-tuned on donor age |
|---|---|---|---|
| masking | +1.71 | +1.41 | +1.78 |
| masking + perturbation | +1.76 | +1.61 | +1.85 |
| universal (+ age, health heads) | +1.83 | +1.25 | +1.97 |

The universal arm's bulk test MAE is 18.7 y (bar: within 1 y of the MLP's 8.1), so its health gap (+6.0 y on a
control MAE of 14.9) is not readable; its perturbation head is barely above no change (Δ r 0.045). The perturbation
objective did not help the clock (masking + perturbation is worse than masking alone). Caveat: these ran in emulated
bf16 (fixed in e25363a afterwards), which has bf16's precision, so the conclusion stands. Reading, with RM22: on
these cohorts a cell representation learned without labels, ours or Geneformer's, carries less age than summed
expression read by TabICLv2; the single-cell clock stays TabICLv2 on donor pseudobulk. RM29 is retargeted to RM30's
perturbation task.

**RM31 outcome (2026-11-13, lead's code fcdca9c/e52b2ae, runner's job 6479183, logged 3e92738; read by the lead):**
fails its bar, narrowly. Donors with ≥ 20 cells in each of 5 cell classes, D7 folds; arms against the whole-sample
clock rerun on the same donors, cohorts of 7 better beyond the paired CI (mean MAE difference, y):

| model | concat (5 classes + composition) | mean of class clocks | mean incl. whole |
|---|---|---|---|
| TabICLv2 | 3 (−0.31) | 1 (+0.53) | 1 (+0.32) |
| ridge | 1 (+0.24) | 1 (+0.71) | 2 (+0.43) |

TabICLv2 `concat` wins in the lupus cohort (6.72 vs 7.44) and both larger brain cohorts (5.99 vs 7.01; 5.13 vs 5.97),
leans its way in Terekhova (6.70 vs 7.28) and 5e57cd50, and loses in c838aec3 (6.73 vs 5.88), where a single CD4 T
clock still beats whole blood. Reading: giving the in-context model each cell class side by side helps on average
(−0.31 y) but not in enough cohorts to replace the whole-sample clock; averaging per-class clocks loses. The bigger
set-model version is not started on this result; RM32 tests the per-cell form of the same idea.

**RM32 outcome (2026-11-13, lead's code 331e85c, runner's jobs 6479293-6479296, logged c5ded58; read by the lead):**
fails its bar in every arm (0 of 7 cohorts). Anton's per-cell clock: each cell gets an age from a head on RM28's
masked encoder, the donor's age is the pooled sum, loss = donor error + λ × each cell's (or 15-cell pseudocell's)
error against the donor's age. Mean MAE difference against the best pseudobulk clock, with the mean slope and r of
predicted vs true age over the 7 cohorts:

| arm | pool | λ (pseudocells) | vs pseudobulk | slope | r |
|---|---|---|---|---|---|
| reference | mean | 0 | +1.78 | 0.43 | 0.58 |
| a | attention | 0 | +1.81 | 0.43 | 0.57 |
| b | mean | 0.1 (15) | +2.22 | 0.38 | 0.54 |
| c | attention | 0.1 (15) | +2.41 | 0.38 | 0.52 |
| d | attention | 0.5 (15) | +2.32 | 0.37 | 0.53 |

Gated attention learns nothing beyond the mean. The per-cell term costs 0.4-0.6 y at either weight, and it lowers
both the slope (shrinkage, as Javanmard et al. predict: it penalises within-donor spread) and the ranking (r), so it
is not only a calibration loss. Reading: on this encoder, asking cells to agree with their donor's age removes the
spread the donor clock needs; per-cell ages are not kept, and the pseudocell head without an encoder (the follow-up
had either part helped) is not started. The encoder itself is the floor here (RM28: +1.78 against summed expression).

**RM29 outcome (2026-11-14, lead; canceled on its gate):** RM29 (score a perturbation model on the Virtual Cell
Challenge H1 set) was to start only if RM30's model predicted held-out knockdowns better than no change. On 24,422
held-out knockdowns (12 donor × condition contexts, 100 read-out genes; runner's job 6479918) it ties the mean-change
baseline: r 0.0488 vs 0.0502 (−0.0014 [−0.0021, −0.0006]), MAE 0.4931 vs 0.4939. Neither RM28's perturbation head
(Δr 0.045) nor RM30 learned a knockdown-specific response, so there is nothing of ours to score; the VCC leaders'
released code (PRiMeFlow, State) stays the reference if the challenge is taken up again.

**RM30 outcome (2026-11-14, lead's code 8232415 and fixes, runner's jobs 6479218 training and 6479915-6480061
read-outs, logged ca26aa9; read by the lead):** fails all four bars. One model initialised from the TabICLv2 regressor
(29M parameters) and trained 10,000 steps on expression episodes (age, health, masked gene, perturbation) on an 11 GB
card in fp16 with gradient checkpointing; held-out quick evals flat from step 4-6k.

| bar | result |
|---|---|
| single cell: beat TabICLv2 in ≥ 4 of 7 cohorts | 0 of 7, worse beyond the CI in 5 (+0.6 to +1.7 y in blood) |
| bulk test MAE ≤ 10.1 | 13.99 (r 0.59, n 8,843); RM25's TabICLv2 15.3, the MLP 8.1 |
| health gap ≥ +2.9 y | −0.05 [−1.38, 1.27], 33 studies, null p 0.55 |
| perturbation vs mean-change baseline | ties (r 0.049 vs 0.050) |

Reading: continued training of the in-context regressor on our expression episodes moved it a little toward bulk age
but away from what made it the best single-cell clock, and taught it no disease or knockdown signal. With RM28 (own
encoder) and RM22 (Geneformer), the third pretraining route that loses to TabICLv2 read-out of summed expression; the
single-cell clock stays D7's, and pretraining is not pursued further without a new idea. Run cost: ~6 h on one 2080 Ti.

**RM35 step 1 outcome (2026-11-21, lead's code f926f81, runner's jobs 6575132-6575136, logged 2f931ed; read by the
lead):** fails its bar in every arm. A pseudocell (15 cells) age head on raw panel expression, pooled per donor, RM14's
folds; mean over the 7 cohorts, MAE difference against TabICLv2 pseudobulk (0 of 7 cohorts better in every arm):

| arm | MAE | r | slope | vs pseudobulk |
|---|---|---|---|---|
| mse (control) | 8.08 | 0.631 | 0.42 | +1.46 |
| nll w 0.1 | 8.12 | 0.629 | 0.41 | +1.50 |
| nll w 1 | 8.32 | 0.624 | 0.37 | +1.70 |
| ccc w 0.5 | 8.04 | 0.635 | 0.43 | +1.42 |
| rank w 0.5 | 8.08 | 0.630 | 0.44 | +1.46 |
| RM32 reference (RM28 encoder) | 8.40 | 0.576 | | +1.78 |

The bar (r ≥ 0.05 above `mse` at no worse MAE) is missed by every arm (best +0.004, ccc). No loss moved the slope
more than ±0.05; the per-unit NLL lowered it, as RM32's per-cell term did. Raw expression beats the pretrained
encoder (r 0.63 vs 0.58, −0.32 y) and is still 1.4 y behind TabICLv2 on summed expression. Reading: the shrinkage is
set by how much age the input carries at this resolution, not by the loss; changing the objective cannot recover it.
Step 1b (more and better-chosen information: bootstrap pseudocells, age-selected genes, stacked per-type clocks, the
literature's working recipe) goes next; step 2 (SIGReg-JEPA) stays a falsification run after it. Run cost: ~9 h on
one 2080 Ti.

**RM35 step 1b outcome (2026-11-21, lead's code c2ebeb6, runner's jobs 6575656 and 6575863-6575867, logged b51a1ad;
read by the lead):** passes. The recipe of published single-cell clocks, on RM14's folds and donors, against TabICLv2
on the 2,000-gene pseudobulk (D7's best clock; mean over 7 cohorts, MAE 6.62); bar: ≥ 0.3 y better on average and
better beyond the paired CI in ≥ 4 of 7:

| arm | model | MAE | r | vs TabICLv2 pseudobulk | cohorts better | bar |
|---|---|---|---|---|---|---|
| genes chosen for age per cell class, side by side | TabICLv2 | 5.47 | 0.79 | −1.15 | 4 | pass |
| per-class clocks, stacked out of fold | TabICLv2 | 5.78 | 0.79 | −0.84 | 6 | pass |
| genes chosen for age per cell class | ridge | 5.97 | 0.78 | −0.65 | 4 | pass |
| genes chosen for age (whole pseudobulk) | TabICLv2 | 6.07 | 0.75 | −0.55 | 4 | pass |
| genes chosen for age (whole pseudobulk) | ridge | 6.13 | 0.75 | −0.48 | 3 | fail |
| per-class clocks, stacked | ridge | 6.40 | 0.75 | −0.22 | 1 | fail |
| bootstrap pseudobulks (20 × 100 cached cells) | ridge | 7.88 | 0.67 | +1.26 | 0 | fail |
| one mean of the cached cells (its control) | ridge / TabICLv2 | 8.09 / 8.06 | 0.60 / 0.62 | +1.47 / +1.44 | 0 | |
| bootstrap pseudobulks (5 × 100) | TabICLv2 | 8.74 | 0.57 | +2.12 | 0 | fail |

The best arm gains most in brain and Terekhova (PsychAD −2.58 [−2.98, −2.21], HBCC −2.31, Terekhova −1.81) and
little in the two large blood cohorts (OneK1K −0.17 n.s., AIDA −0.38). Its mean slope is 0.62 (stack 0.65), against
the cell-level arms' 0.37-0.44: ranking improved, so the shrinkage eased with it, as step 1's reading predicted. Folds
checked: one row per person in every cohort (Terekhova's visits grouped), so no person is on both sides. Bootstrap
resampling helps ridge a little against its own control (−0.21 y) but the cached 200-cell, 2,000-gene panel loses
~1.4 y against full pseudobulk, so it is not a fair test of BootstrapCell; it is not pursued on this cache. Reading:
what the clock reads matters more than how it is trained. Genes chosen for their age association within each cell
class, rather than for variance, are the largest single-cell gain since D7. The new best single-cell clock is TabICLv2
on age-chosen genes per cell class (`recipe-agesel_class-tabicl`). Step 2 (SIGReg-JEPA) stays a falsification run.

**RM7 outcome (2026-11-21, lead's code 31f525f / c7526bb / 21ef01b, runner's fetch chain 6554876-6554886 and scoring
jobs, logged fa7338f; read by the lead):** done. NCBI-generated GEO counts (4,035 series texts, 979 count files, no
NCBI refusals): 22,415 kept samples, none entering the age table, splits or training (RM26: 3 % more samples bought at
most 0.2 y). As an external test of the headline clock, 4,212 exact-age samples in 251 studies ARCHS4 does not hold:

| model | MAE (95 % CI, by study) | median | r | healthy (406) |
|---|---|---|---|---|
| headline ensemble | 10.97 [9.68, 12.49] | 8.9 | 0.76 | 14.7 |
| its MLP half (retrained on NCBI-measured genes) | 13.05 [11.24, 14.98] | 10.4 | 0.69 | 17.0 |
| its Atlas half | 11.34 [9.89, 12.87] | 9.1 | 0.74 | 14.1 |

Pipeline cross-check, the same samples counted by NCBI and by ARCHS4, same models: ensemble r 0.95 between the two,
NCBI 0.67 y younger on average (SD 5.2); Atlas r 0.97, −2.3 y; MLP r 0.95, +1.2 y. Two fixes were needed and both were
chosen after seeing results: the MLP half retrained on the gene axis NCBI measures (test MAE 7.75 / 8.10 / 7.96 against
the originals' 8.03 / 8.24 / 8.14), and, for a source from another counting pipeline, each feature clipped to its
training range (0.03 % of values), because a few small RNAs NCBI counts and ARCHS4 barely does (7SK, RN7SL3, histone
RNAs) standardised to extremes and the network extrapolated (up to 3,051 y). Reading: on studies outside ARCHS4 the
clock's error is ~11 y (r 0.76) against 7.46 on ARCHS4's held-out studies, in line with RM26's recount3 new studies
(11.2): the honest external number for the manuscript. The counting pipeline itself moves a prediction by ~5 y SD and
little on average. Any model fed counts from another pipeline needs the same range clip.

**RM36 arm 1 outcome (2026-11-21, runner's chains 6587352-6587365 at ea5c46e, logged 6cb33c4; read by the lead):**
fails its bar. TabPFN-3.5 against TabICLv2 at the same gene count, whole-sample pseudobulk, D7 folds, TabICLv2 rows
reused from `sc_tabular_*`: better beyond the paired 95 % CI in 3 of 7 cohorts at 500 genes and 3 of 7 at 2,000 (bar 4),
worse beyond it in none; mean −0.29 y (500) and −0.33 y (2,000), lower or level in 13 of 14 cohort × gene cells, two
more at the CI edge (`rm36_arm1_sc.parquet`). Reading: a small, consistent gain that the pre-registered bar does not
count, not a new clock. Whether it carries into the best single-cell recipe (age-chosen genes per cell class, RM35
step 1b) is tested next as arm 1b.

**RM35 step 1c outcome (2026-11-21, runner's chains at c2ebeb6 / 4f0f13d, logged 1ada161 / 12c2565; read by the
lead):** passes. Against TabICLv2 on pseudobulk (D7 folds, cohorts beaten beyond the paired CI, of 7):

| variant | TabICLv2 head | mean diff | mean MAE |
|---|---|---|---|
| agesel_class, 500 genes (step 1b) | 4/7 | −1.15 | 5.47 |
| seed 1 / seed 2 | 4/7, 4/7 | −1.12 / −1.08 | 5.50 / 5.54 |
| 1,000 / 2,000 genes | 4/7, 4/7 | −0.92 / −0.81 | 5.70 / 5.80 |
| stack_agesel | 6/7 | −1.39 | 5.23 |

(i) The recipe is robust: all four variants pass with TabICLv2 (ridge fails at 1,000 and 2,000 genes); fewer genes are
better. (ii) Stacked per-class clocks, each on its own age-chosen genes, pass 6 of 7 at 5.23 y, below both `stack`
(5.78) and `agesel_class` (5.47): **the new best single-cell clock is `recipe-stack_agesel-tabicl`.** (iii) Descriptive:
RM33's per-type clocks on age-chosen genes raise the controls' r with age in 44 of 71 type rows; PsychAD's AD contrast
is beyond the CI in 9 of 11 rows with either gene set; 8 contrast verdicts change (lupus B, AD microglia on the
external brain pool, six CMV rows with wide CIs). The HVG verdicts stand; the age-gene rows sit beside them.

**RM36 arm 1b outcome (2026-11-21, runner's job 6587449 at b0714f6, logged 1ada161; read by the lead):** fails.
Inside the age-chosen-genes recipe, TabPFN-3.5 ties TabICLv2: better beyond the paired CI in 1 of 7 (Terekhova −0.29),
worse in 1 (5e57cd50, +0.68), mean +0.02 y (5.49 vs 5.47; `rm36_arm1b_recipe.parquet`). Reading: arm 1's small edge
over TabICLv2 on variance-chosen genes disappears once the genes are chosen for age. TabICLv2 stays the single-cell
read-out (open weights, equal accuracy).

**RM35 step 2 outcome and RM35 closed (2026-11-21, lead's code 0833d82, runner's job 6587488 and read-out chain,
logged 68726e6; read by the lead):** fails. The SIGReg-JEPA encoder (two gene views per cell, RM28's encoder, pool and
budget, λ = 0.05, run 20261121-1651-scpre-jepa-s0, 6 min on a 2080 Ti) against RM28's masking arm (reused, run
20261113-1942-scpre-mask-s0), mean MAE minus pseudobulk TabICLv2: frozen + ridge +2.63 vs +1.71, frozen + TabICLv2
+2.59 vs +1.41, fine-tuned +3.29 vs +1.78; 0 of 7 cohorts better than pseudobulk. The bar (≥ 1 y better than masking in
each) is missed by 1.9-2.5 y. No full collapse (validation effective rank 17.4 of 256) but a partial one, and held-out
donors' embeddings sit far from the Gaussian SIGReg fits on training cells (statistic 1,060 vs 40; the held-out chunk
is 4x larger, so ~6x per cell). Tuning λ or the views would be a new pre-registered run; none is planned. Reading, with
RM28 and RM32: self-supervised cell encoders trained on our pool learn cell identity, not age. RM35 is closed: the
single-cell gain came from what the clock reads (age-chosen genes per cell class, stacked: 5.23 y, steps 1b-1c), not
from losses or encoders (steps 1 and 2).

**RM36 bulk arms outcome and RM36 closed (2026-11-22, runner's jobs 6587366 / 6587367 / 6587406, logged fc76748,
21d3710, 756263e; read by the lead):** both fail. Every eligible training row as context (43,958 rows, 1,572 studies),
test MAE against the bar of ≤ 9.1 y:

| model | genes | test MAE | r | bias slope |
|---|---|---|---|---|
| TabPFN-3.5 | 2,000 HVG | 14.99 | 0.55 | −0.69 |
| TabPFN-3.5 | 20,000 HVG (≤ 6,144 read: 8 estimators × 768) | 15.48 | 0.50 | −0.71 |
| TabICLv2 | 2,000 HVG | 15.94 | 0.48 | −0.73 |
| reused: TabICLv2, 4k nearest-study rows (RM25) | 2,000 HVG | 15.30 | | |
| reused: 20k-HVG MLP | 20,000 HVG | 8.1 | | |

Reading: ten times the context does not help a tabular foundation model on bulk; TabICLv2 is 0.64 y worse at 44k rows
than at 4k. Both stay ~7 y behind the trained MLP, with strong shrinkage. The full-coverage 20,000-gene TabPFN run
(≥ 27 estimators, ~4.7 h) was not run: at 2,000 genes, with every feature read, it is 6 y off the bar. With arms 1 and
1b (single cell: TabPFN-3.5 a small, unbarred edge on variance-chosen genes and a tie on age-chosen genes), RM36 is
closed: TabICLv2 stays the read-out, TabPFN-3.5 adds nothing we use. The condition the lead set for a linear-memory
(KronLSTM) in-context model, that more context helps, is not met on bulk; it stays open only for cell-level context,
untested.

**RM37 step (c) outcome (2026-11-23, runner's jobs 6593818 pretraining, 6594422 read-out, 6594423-6594429 fine-tunes,
logged 7809bcf; read by the lead): fails.** MCT's architecture was pretrained from scratch on our pool: 19 datasets,
2,347 samples ≥ 50 cells, 1.03 M cells, full Tabula Sapiens included, evaluation cohorts held out.

- **Run 1 (post-norm, MCT's layout) learned nothing.** Not even a visible id was copied.
- **Run 2 (pre-norm, the amendment) learned.** Masked-id validation accuracy reached 0.22 and loss 5.64. Most of that
  is the 20 % of targets with a visible id; little was inferred.

Read-out on our 7 cohorts, against `recipe-stack_agesel-tabicl` (bar: ≤ −0.3 y and ≥ 4 of 7):

| read-out | mean MAE | mean r | diff vs stack_agesel | beats (of 7) | diff vs pseudobulk TabICLv2 |
|---|---|---|---|---|---|
| per-gene vectors, age-chosen 500, TabICLv2 | 7.06 | 0.69 | +1.83 | 0 | +0.44 |
| per-gene vectors, ridge | 7.20 | 0.68 | +1.97 | 0 | +0.58 |
| mean over genes, TabICLv2 | 9.57 | 0.47 | +4.35 | 0 | +2.95 |
| mean over genes, ridge | 10.41 | 0.34 | +5.19 | 0 | +3.79 |

- **Fine-tune:** top 4 layers plus a head never fit. Training MSE stayed near 0.94 on standardised age; MAE was
  10-21 y in the cohorts the logs show.
- **Falsification clause:** not triggered. The per-gene read-out (+0.44 y vs pseudobulk TabICLv2) trails less than
  RM28's masked encoder (+1.4 to +1.8 y).
- **Corpus split:** none here, since nothing in the evaluation cohorts was seen in pretraining.

Reading: a donor-bag encoder trained 3 GPU-hours on our data gives per-gene vectors about as informative as pseudobulk,
and no better. Its pretraining barely went past copying. The age-chosen-gene recipe stays the single-cell clock.

What remains of RM37 is step (a)/(b) on MCT's own checkpoint (14 M cells, a far longer pretraining), once Anton has
downloaded it. Step (c) at larger scale would need either many more steps or a working masked objective first; it
is not planned.

**RM33 SEA-AD replication outcome (2026-11-23, runner's jobs 6596030 / 6596031 at 8e74d51, logged 2c74626; read by the
lead): holds by the pre-registered bar.** SEA-AD DLPFC (83 donors, 38 with exact ages; 45 are only "90+") was read by
the external brain clock.

- **ADNC arm as pre-registered (Intermediate/High vs Not AD):** unmeasurable. It had 4 controls, below the minimum
  of 10.
- **NIA-AA arm (added before any gap was computed):** 24 cases against 11 controls with measured types. Every own
  verdict is inconclusive, all pointing the predicted way:

| type | SEA-AD Δz [95 % CI] | pool without SEA-AD | pool with SEA-AD (3 cohorts) |
|---|---|---|---|
| astrocyte | +0.74 [−0.10, 1.83] | +0.71 [0.50, 0.93] holds | +0.71 [0.50, 0.92] holds |
| astrocyte − OPC | +0.46 [−0.51, 1.63] | +0.33 [0.09, 0.56] holds | +0.33 [0.11, 0.56] holds |
| microglia | +0.55 [−0.21, 1.47] | +0.44 [0.26, 0.61] holds | +0.44 [0.27, 0.62] holds |

I² stays 0. Reading: a third, independent Alzheimer's cohort, defined by neuropathology rather than diagnosis, agrees
in direction and size with PsychAD and RADC. It is too small to narrow the pooled intervals. The CMV pool has no
independent replication on disk: HIHA's adult cells duplicate Allen, and its primary donors are children.

## D10 — BulkFormer only where it earns its place (2026-12-11)

Desk #18 (https://github.com/longevity-genie/desk/issues/18) closed unanswered on 2026-12-11, so its default
applies; Anton gave no words on it. BulkFormer stays in the two models where it helps: the health-aware fine-tune
(+2.9 y patients-vs-controls gap) and the combined model (9.2 y). A new BulkFormer-only run goes ahead only if it
beats the plain network on 20,000 genes (10.4 y) on validation by more than run-to-run noise. Why: retrained
BulkFormer only ties that network (10.3 to 10.4 y), and its frozen embeddings alone are worse (13.7 y). Rejected:
a week of one GPU on a full 16-layer retrain and more seeds; dropping BulkFormer from new work entirely.

## D11 — No PRIMO leaderboard submission (2026-12-12)

Desk #9 (https://github.com/longevity-genie/desk/issues/9) closed unanswered, so its default applies; Anton gave no
words on it. Nothing is submitted, and RM5 is canceled. Why: scored locally on PRIMO's 16 public tasks, the
age-tuned BulkFormer matches the original pretrained one (mean difference about −0.006), so a submission would
show no gain, and it would go out under Anton's account. Rejected: submitting.

## D12 — No letter to the MaxToki authors (2026-12-13)

Desk #37 (https://github.com/longevity-genie/desk/issues/37) reached the end of its term unanswered, so its default
applies; Anton gave no words on it. Nobody writes to the authors. The draft reports the result as our own reading:
in our hands, the released model's age does not track the donors' ages on our public blood cohorts, with the exact
steps we used. Why: it is a minor point in the paper, and the letter would go out in Anton's name. Rejected: the
lead drafting a letter for Anton to send.

## D13 — Tahoe-x1 is not tested (2026-12-13)

Desk #38 (https://github.com/longevity-genie/desk/issues/38) reached the end of its term unanswered, so its default
applies; Anton gave no words on it. The paper says two single-cell foundation models were tested. Why: Geneformer
and our own encoder pretrained on 696,000 cells both lost to summed expression read by a tabular model in all
seven cohorts, by 0.4 to 2 y. A third model would test the same idea, and at about 3 billion parameters it needs
extra work to fit on 11 GB cards. Rejected: a frozen test on the same seven cohorts, about a day of GPU time.

## D14 — Disease controls are scored per disease, by meta-analysis of small studies (2026-12-14)

Desk #39 (https://github.com/longevity-genie/desk/issues/39) closed unanswered, so its default applies; Anton gave no
words on it. A disease counts as a positive control per disease, not per study: each study compares its patients
with its own controls, and the studies are pooled by random-effects meta-analysis (study as the random effect);
studies with at least 3 donors per group count, and per-donor ages may come from a paper's supplement. Already in
use since 2026-11-21 (`sys-gap-meta`, RM33): 5 of 9 pooled predictions hold, among them Alzheimer's astrocytes and
CMV CD8 T cells, and SEA-AD replicated the astrocyte result. Why: most single-cell disease studies have 3–8 donors
per group and fail a per-study bar, while within-study comparisons keep batch and site differences out. Rejected:
the per-study bar of 10 matched patient–control pairs.

## D15 — The pretrained Multicellular Transformer is not tested (2026-12-14)

Desk #107 (https://github.com/longevity-genie/desk/issues/107) reached the end of its term unanswered and the weights
were never downloaded, so its default applies; Anton gave no words on it. RM37's steps (a) (frozen read-out) and (b)
(fine-tuned) are dropped and recorded as not run; the code stays in `src/rna_age/train/mct.py`. RM37 ends canceled:
its step (c), the same architecture pretrained from scratch on our data, already failed (7.06 y, 0 of 7 cohorts
against the 5.23 y clock, DECISIONS 2026-11-23). Why: the weights sit behind a Google sign-in no agent can pass, the
from-scratch run lost by 1.8 y, and MCT's pretraining data overlaps three of our seven test cohorts, so a win would
be hard to read. Rejected: Anton downloading the weights; asking the authors in public under his account. The paper
leaves the pretrained MCT untested.
