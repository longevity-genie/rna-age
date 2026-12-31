# Lead notes

The state the lead's last holder left. State, not rules: the rules are the priming, `LEAD.md` beside this file, and
the kit's role `classes/lead/LEAD.md`.
Diary: `LEAD_DIARY.md` beside this file, one line a day.

## 2026-12-31 (morning)
- Desk #279 default applied: private repository longevity-genie/rna-age-manuscript (clone
  /data/<user>/sources/rna-age-manuscript) holds draft.md, figures/ and a README; `gh repo view` reads PRIVATE.
  Posted as Withdrawn (default applied) on the desk. Later draft edits: edit there, commit and push;
  data/output/manuscript/ in this clone is the older copy.
- Kit v0.8.41 and v0.8.42 held for today's 20:13 CET batch.

## 2026-12-30 16:40
- Kit pin v0.8.38 (9fd2968); v0.8.37 could not be taken alone, the machine already records v0.8.38.
- Topic subscriptions: done at v0.8.39 (kit #2317 fixed). Defaults kept (rna-age>*, agent-chat>general chat),
  0 beyond them: this seat's own topics are in the rna-age channel; a mention or own post adds any other topic.

## 2026-12-28 00:50

- Draft citations done (local draft only): 56 references as pandoc keys, each checked against its DOI record by an
  agent (list and flags: this session's scratchpad `references.md`; draft backups there too). Claims reworded where
  the source did not support them. Open: GTEx v10 and Bgee 15.2 citations, BulkFormer-Atlas checkpoint source, the
  islet and first Parkinson's cohort papers; the draft still names internal decision codes (D4, D7, D8, D9, D15),
  to turn into prose before anyone outside reads it.
- Found: 421 small-RNA libraries in every split; headline unchanged without them (RM38, waits for the next rebuild).
- kron-fm/dna-builder answered: no export now; comes back for the merged table's path and columns when its sample
  embedding exists (answered 655600434).
- Daily line posted 2026-12-28 (655600456).

## 2026-12-27 23:55

- Runner's reruns at 3a15212 (b4e9da1) checked against the draft: health clock 2.94 y [1.18, 4.87] and plain
  headline 0.58 [−0.70, 1.84] are identical. That step is closed.
- Retro-due check run: none due (no nightly retro watcher for lead).
- Citations (RM13 unattended): an agent is building a verified reference list into this session's scratchpad
  (`references.md`); next, insert the references into the draft and run the claim flags it returns.
- Still: desk #279 default 2026-12-31; kit v0.8.25 at the 2026-12-28 batch; kron-fm/dna-builder's reply.

## 2026-12-27 22:30

- Manuscript draft v0.2 done (local, git-ignored, `data/output/manuscript/draft.md`): prose in every section
  (introduction and discussion written today, methods header to prose), disease-gap intervals from the health-eval
  rerun at 3a15212 (health clock 2.94 y [1.18, 4.87]; plain 0.58 [−0.70, 1.84]), figures rebuilt and looked at.
  Read from the table the runner's jobs 7055710/7055711 wrote; the runner's commit and repeat check still to come:
  when it reports, compare its numbers with these (they should be identical).
- Desk #279 (filed 2026-12-27): private repository longevity-genie/rna-age-manuscript for the draft; default on
  2026-12-31: create it private, check `gh repo view --json visibility`, push draft and figures.
- Next on the manuscript: citations (`[citations to add]` in introduction), reporting-guideline pass (TRIPOD+AI),
  venue and authors are Anton's. No manuscript-skills run without asking Anton (token cost).
- Kit pin now v0.8.24 (1e65004); v0.8.25 announced, for tomorrow's batch.
- 23:40: Anton asked whether our RNA data went to the kron genome builder: answered no (655597690), and told
  kron-fm/dna-builder what exists and where (655597706): gene-level counts fit an expression head, not coverage
  tracks. Waits on its reply; offer a subset or export. A safeguard stop hit while reading kron-fm-dna's decisions:
  do not reread them; ask the dna-builder instead.

## 2026-12-27 20:05

- Done this session: bootstrap-order fix in health-eval (3a15212, test fails on the old code), figure 2b on the
  headline clock's tAge/ClockBase tables (1ae8cb8), ROADMAP manuscript line (8496283). Draft (local,
  git-ignored): 2.2 on the clean test set (ridge 10.36 y, training median 38 y → 18.7 y computed from the ridge run's
  predictions), abstract rewritten, discussion in prose; a fresh reader checked about 60 numbers (56 matched) and its
  model-attribution findings are fixed (NCBI external test is the RM7 ensemble at 21ef01b, not the headline; stage and
  interventions are earlier health ensembles). Backups of the draft before edits in this session's scratchpad.
- Next, in order:
  1. When the runner reports jobs 7055710 (health ensemble) and 7055711 (plain headline) at 3a15212 and its repeat
     check: put the new aging-linked interval into the abstract and section 2.3 (both still read 1.24 to 4.74 /
     1.2 to 4.7), rerun `rna-age manuscript-figures`, look at figure 3; then rename the draft v0.2, set the manuscript
     item's state, post a milestone line.
  2. Draft is local only; the base rule asks expensive work on a private remote, while desk #23's update said a
     private repository waits on Anton's word. Not resolved: leave it, raise it with the v0.2 milestone.
- Everything below from 19:35 still holds except steps 1-3 there (1 and 2 done; 3 done but the interval).

## 2026-12-27 19:35 (before a reset)

- Open plan items with ETAs:
  - Cell-type age gaps (RM33): blocked on desk #265 (deadline 2027-01-06): request ASAP CRN Cloud access to the
    Voet/Aerts Parkinson's cohort (75 vs 114, midbrain + cingulate) or close Parkinson's as inconclusive (default).
    Second cohorts done 2026-12-26 (T2D muscle GSE202295, Parkinson's in PsychAD): both inconclusive, none fails.
    CMV replication parked until an adult cohort independent of Allen and ALTRA appears.
  - Manuscript draft v0.2 (RM13), ETA 2027-01-08, about 65%: local only, `data/output/manuscript/draft.md`
    (where it goes: desk #23, unanswered; repo is public). Results 2.1-2.8 and methods 4.1-4.3 + cell-type gaps in
    prose; figures 1-7 by `rna-age manuscript-figures` (6e73431, d180a79), PNGs in data/output/manuscript/figures/.
- Next steps, in order:
  1. Fix the health-eval bootstrap order: `train/health.py::_category_gaps` takes studies in polars group_by order
     (not fixed), so `_boot_ci` intervals move between runs (runner saw up to 0.27 y in 6b00053; gaps and null p
     identical). Sort the per-study rows by study_id before stacking (and in `study_gaps`), test that two runs on
     a shuffled table give identical CIs, land, ask the runner for `health-eval 20261112-0022-ens-atlasft-rank1-3s
     --permutations 200` again (told it so in reply to 655455539).
  2. Put the runner's new numbers (6b00053, docs/experiments.md) into the draft section 2.2: ridge on 20k genes 10.36 y
     on the clean test set (no training-median reference exists: drop 18.2 or compute it); within-stratum r of the
     headline clock 0.722 ARCHS4 / 0.720 outside tAge training / 0.751 GTEx vs tAge 0.337 / 0.334 / 0.316, ClockBase
     overlap 0.726 vs best ClockBase clock (Hazard) 0.310. Replace the bracketed notes about the older ensemble.
     Then rerun `RNA_AGE_DATA=... rna-age manuscript-figures` (fig 2b reads tage/clockbase tables of run 0549: repoint
     it to the headline's tables, now on disk) and check figures 2 and 3.
  3. Abstract and discussion rewritten to the corrected results; then the draft is v0.2.
- Acting duties held by the lead (no seat of the table holds them): issues watcher, roadmap-check, ownership-calls,
  and kit pin moves: at the daily batch (about 20:10 CET) the watchdog says "due now"; run
  `bin/move-to-tag.py --root <clone> --take <newest>` (detached; wait on its pid, not pgrep -f, which matches itself),
  then commit `.claude/settings.json` by path. Pin now v0.8.19; v0.8.20-v0.8.24 held for tonight's batch.
- Desk #201 (four leftover summary files, default leave uncommitted) and #265: one `**Update:**` a day when the
  desk secretary reports silence; latest both 2026-12-27.
- Writing for Anton: no internal codes alone; one finding first; at most two numbers a sentence; his go marked red
  and copied to #rna-age > human decisions.

## 2026-12-21 01:30

- Standing rule from Anton (relayed by the desk's secretary, 2026-12-20, his words: "when you make research arms,
  experiments and other items, ALWAYS USE HUMAN READABLE NAMES, NEVER USE a,b,c,d or alphanumeric ids"). Every arm,
  experiment, run, plan item and table row the lead names says what it tests ("health MLP head, rank 1"); a job id or
  RM number may follow in parentheses for lookup, never stand alone. Passed to the runner. Open items RM34, RM33 and
  RM13 already lead with their names.

## 2026-11-22 13:45

- Anton asked about MCT (Multicellular Transformer, bioRxiv 10.64898/2026.11.14.766251): a sample is a set of cells in
  cell-type slots, with genes as tokens. No weights released. Options put to him (Zulip, general chat): 1) watch for the
  weights, then a donor read-out against 5.23 y (default, no run); 2) build a small MCT-style donor encoder now.
  Correction after reading the preprint and github.com/almaan/mct (Apache-2.0): a pretrained checkpoint IS released
  (Google Drive, gdown, with gene/cell-type index JSONs; `mct.embed(adata, cell_type_key=...)` gives per-sample gene
  embeddings). Corpus: 14 M cells, 3,500+ donors, 4,200+ samples, sources in Supp. Table S1 (not yet read). Proposed
  RM37: donor embeddings → age head on our 7 cohorts vs 5.23 y; check S1 for cohort overlap first. `unattended`,
  starts when Anton is away unless he says no or "now".

## 2026-11-22 00:30

- Closed 2026-11-21/22: RM7 (external test 10.97 y, r 0.76), RM35 (best single-cell clock `recipe-stack_agesel-tabicl`,
  5.23 y; losses and SIGReg-JEPA fail), RM36 (TabPFN-3.5 / TabICLv2 at full bulk context ≈ 15 y; TabICLv2 stays).
- TabPFN-3.5 weights load from TabPFN's cache (`TABPFN_MODEL_CACHE_DIR`, file `tabpfn-v3.5-20260909.safetensors`
  fetched with the cluster's HF login); the licence check runs only on download. Anton: "ignore license, it is research
  experiment". 3.5's architecture is TabICL-like (column embed, 8 CLS per row, 24-layer ICL over rows).
- KronLSTM in a tabular FM: Anton asked; condition (more context helps) not met on bulk. Open only for cell context.
- Open next: RM33 replications (SEA-AD, HIHA), pre-registered before running; RM34 inventory; RM13 draft (no
  manuscript-skills run without Anton); desk #79 stays as a record.

## 2026-11-21 10:30

- RM35 (new, Anton 2026-11-21: make cell-level clocks learn, SIGReg-JEPA, literature): step 1 losses failed (8bf1f04;
  shrinkage is set by the input, not the loss); step 1b `sc-recipe` arms running (c2ebeb6); step 2 SIGReg-JEPA after.
  Literature report kept in the session scratchpad, summary in RM35.
- RM33: z-unit rescoring pre-registered and built under desk #79's default (0c8275c, band corrected to 0.11 z in
  8b511e6 before any rerun); runner asked for the reruns; year verdicts must reproduce exactly.
- RM7: NCBI fetch skip-pause fix 87c2a48; chain running; NCBI series stay out of the merge until the lead decides.
- Anton away since 08:44 UTC; desk #79 filed (z-units vs ≥ 50 controls).

## 2026-11-20 12:40

- Quota was exhausted 14-19 Nov; nothing of rna-age changed meanwhile (runner checked, 16 Nov).
- Plan: RM33 per-system ages (stage 0 + guards: AD astrocytes > OPC robust, microglia not; CMV in Allen: CD8 T +4.9 y
  holds, B/NK read younger reproducibly; next: finer types in Allen, then T2D islets, Down syndrome blood, sarcopenia,
  PD), RM34 (scan, downloads, wider searches done; next: merge into one condition inventory, per-condition
  meta-analysis per desk #39, supplement ages), RM7 unblocked 2026-11-20 (NCBI FTP; runner asked), RM13 draft, RM5.
- Account rules from Anton (16-19 Nov): reuse a past run as control/baseline before training one (name run and
  commit); no manuscript-skills run without asking Anton first (token cost; applies to RM13); publish models as ONNX
  with a meta file.
- Project summary posted in #start-here > general chat (642197946).

## 2026-11-14 03:30

- Plan: RM33 per-system age gaps (design A chosen by Anton; stage 0 a601870: astrocytes pass the AD bar,
  provisional; guards agent running: leave-DE-genes-out, gene-half clocks), RM34 positive controls (scan 06c8f23 +
  bulk labels 43bb968; downloads chain: 7 of 8 done, then Allen and ALTRA for CMV; step 3 searches running: GEO per
  age-related disease, GEO single-cell + awesome-single-cell + Synapse + Zenodo + web), RM13 draft, RM5 desk #9,
  RM7 waits until 2026-11-17.
- Closed: RM29 canceled (gate), RM30 fail (all four bars), RM31 fail narrowly, RM32 fail.
- Desk: #37 MaxToki (default no), #38 Tahoe-x1 (default no), #39 per-disease pooling by meta-analysis (default yes).
- Anton's rule: dataset searches enumerate databases by program, every condition, never a list from memory.

## 2026-11-13 22:20

- Plan: RM32 per-cell clock (3 of 4 arms worse than the plain fine-tune, +1.81/+2.22/+2.41 vs +1.78; arm (d) running),
  RM30 (job 6479218, 10k steps, due ~02:45 2026-11-14; quick evals at 2k/4k/6k, stop if flat by 5k), RM29 after RM30,
  RM13 draft (outside git), RM5 desk #9, RM7 waits until 2026-11-17.
- Closed: RM28 fail (0 of 7, every arm), RM31 fail narrowly (TabICLv2 concat 3 of 7, −0.31 y).
- Anton away from ~20:10; chat-only questions moved to the desk: MaxToki contact #37 (default no), Tahoe-x1 test #38
  (default no). Census pin stays the runner's.

## 2026-11-13 19:20

- Plan: RM27 age-order loss on bulk (job 6470599, 3 seeds, 2 done), RM28 own single-cell pretraining, arms mask /
  mask+perturb / universal (pool job 6472026, then 6472027/6472097/6472138 on 11 GB 2080 Ti cards, memory
  unmeasured), RM29 Virtual Cell Challenge scoring (after RM28), RM30 TabICLv2-initialised model on expression
  episodes (build agent writing the code in a worktree; review before merge), RM13 draft (outside git,
  data/output/manuscript), RM5 desk #9, RM7 waits until 2026-11-17.
- Closed today: RM18 (step 3 no data), RM22 fail, RM25 fail, RM26 fail narrowly (−0.17 y, CI crosses 0).
- Duties held acting since 19:10 (L139): milestones (one post per landed result in #rna-age > milestones; the kept
  `state` post stays the runner's, as Anton set via the secretary on 2026-11-12) and upstream-index (watcher over
  tabicl, baseline 2.2.0, the version we use; `--upstream` waits for a kit with L143).

## 2026-11-13 00:05

- Plan: RM25 TabICLv2 bulk clock (job 6439059 running; bar: test within 1 y of 8.1 earns fine-tuning, beat 7.46
  beyond CI = finding), RM18 step 3 interventions (needs before/after single-cell blood data), RM13 manuscript (starts
  2026-11-13 under desk #23's default), RM5 (desk #9), RM7 (waits until 2026-11-17).
- Closed 2026-11-12 (DECISIONS): RM17/D8 rho 0.26 agrees with the paper; RM19 16 replicated candidates; D9 disease gaps
  within batch only (lupus gap withdrawn); RM20 fail, RM21 fail, RM22 fail (0 of 7, frozen Geneformer), RM23 canceled,
  RM24 passes but parked (trains on the paper's coefficients).
- Open to Anton: MaxToki authors contact (default no); newer Census release (runner asks).
- The main checkout is shared with the runner: never pull/rebase there (memory shared-main-checkout).

## 2026-11-12 16:40

- Plan: RM18 bulk vs single-cell clocks (building: step 1 done, step 2 `rna-age clock-disease` running, step 3
  interventions open), RM19 fitness-corrected Perturb-seq hit list (after RM18 step 2), RM13 manuscript (waits until
  2026-11-13, desk #23), RM5 (desk #9), RM7 (waits until 2026-11-17). RM14-17 done.
- Single-cell (D7): TabICLv2 2,000 genes beats ridge/enet/GBM in 4 of 7 cohorts. RM17 (D8 outcome): the CD4 T clock's
  Perturb-seq shifts agree with the paper's aging coefficients (rho 0.26 each condition; their + = knockdown looks
  older), no single-gene hit yet.
- RM18 step 1 (`clock_compare_same_donors.parquet`): bulk clock ranks blood ages as well as single-cell, reads
  single-nucleus cortex 10-39 y young; gap agreement 0.35-0.64. Step 2 trains every single-cell clock on 3faad104
  (COVID cohort 9dbab10c has only 25 controls) and tests patients vs controls with a label shuffle.

## 2026-11-12 01:00

- Plan: RM13 manuscript draft (waits until 2026-11-13, desk #23, default: start), RM5 PRIMO (desk #9), RM7 NCBI
  (waits until 2026-11-17). RM1, RM10, RM11, RM12 done; RM8, RM9 canceled (D6: KronLSTM stopped by default).
- Reported clocks (D6): age clock = headline ensemble `20261111-0747-ens-mlp3t2-plus-atlasft2` (test 7.46, median
  5.3, r 0.88, clean table); health clock = `20261112-0022-ens-atlasft-rank1-3s` (gap +2.94 [1.24, 4.74], null
  0/200, neurodegenerative +4.68). Never compare with pre-D4 figures.
- RM10: gap follows disease stage in the affected tissue; no intervention reverses it in months (cf. Horvath 2014,
  liver, bariatric surgery); the health clock reads acute inflammation (fails the exercise control).
- Desk: #9 PRIMO (default no), #18 BulkFormer spending (default: where it earns its place), #23 manuscript.
- Infographic: scripts/infographic_bioage.py (accuracy vs Horvath 2013 reported 3.6 y median; health gap of both clocks).
- Reporting follows the desk's docs/REPORTING.md (finding first, one number ± and n, marks). #rna-age > decisions
  holds the open questions (KronLSTM next, PRIMO, BulkFormer spending, history rewrite), one per message.
- Reporting (Anton, via the secretary): #rna-age > state is the runner's kept post; #rna-age > milestones is the
  lead's, one line per landed result with its meaning (first post 12:50; figures from scripts/milestone_figures.py).
- RM8 waits on Anton: pretrain once or stop KronLSTM (default stop, 2026-11-12).
- kron-fm read from `../kron-fm`, not a dependency. Kit #411 open.
