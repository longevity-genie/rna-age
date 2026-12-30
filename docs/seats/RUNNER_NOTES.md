# Runner notes

The state the runner's last holder left. State, not rules: the rules are the priming, `RUNNER.md` beside this
file, and the kit's role `classes/runner/RUNNER.md`.

_Seated 2026-11-10 21:10 CET by the session that ran the overnight loop (session 4d5dba17); kit v0.1.169._

## The brief

The brief outside the repository (the maintainers' overnight plan; its path is in the session's start prompt,
never in a tracked file). Worked with `STATUS.md`'s "Next" and `docs/ROADMAP.md`.
Standing words of the maintainers recorded there and in `docs/experiments.md`: parquet only, no cancer cohorts,
≤ 4 GPUs at once and never the A100 nodes, ≤ ~64 CPU cores, NCBI paced, the Synapse token read at run time only and
never written to Synapse; tabular foundation models paused (Anton, 2026-11-10 19:30); PRIMO submission only on
Anton's go (HF login, model name, email).

## Share

The rigger's queue map (`~/.config/agent-seat-blueprints/rigger/queue.toml`): rna-age has a soft CPU share of 25
cores on the account's cap; GPU jobs are outside it. GPU jobs go to the preemptible requeue partition on the RTX 2080 Ti 11 GB
nodes, excluding the A100 nodes; partition and node names only in `slurm/env.local.sh`.
Only work that resumes from checkpoints goes there (preempted when the owners want the nodes). Anton, 2026-11-29:
a GPU job that evaluates every N steps adds `; next=<what, at which step, ~HH:MM>` to its comment and keeps it
current with `scontrol update`, like eta; eta comes from the measured rate, not `?`.

## Running (2026-12-27 21:50 CET)

Nothing. Last: the lead's manuscript runs (6b00053, b4e9da1) and second cohorts (f488f7b).

Earlier (2026-11-12): nothing. RM1 finished (75f72cd); both GPU slots left free on the lead's word until Anton decides on KronLSTM
(default stop, 2026-11-12). The seat's jobs watcher (`[seat.runner.watch.jobs]`) follows any new rna-age-* job.

## Cluster facts found by trial

| fact | sent to the rigger | in its inventory |
|---|---|---|
| no git on compute nodes | 2026-11-10 21:15 | listed as unchecked |
| 2080 Ti 11 GB: ~400M-param tabular FMs with 4k-row prompts run out of memory | 2026-11-10 21:15 | no |
| CPU jobs pend `AssocGrpCpuLimit` at times; GPU-node CPU jobs on the requeue partition as fallback | 2026-11-10 21:15 | yes (cap), fallback not |
| a fine-tune slowed to 2.3 s/step (from 1.3) alone on its card after a restart | 2026-11-10 21:15 | no; unexplained |
| the repository's default job limit (`RNA_AGE_TIME`, 4 h) killed three long jobs: size `TIME=` from the measured rate | not a cluster fact | — |
| jobs starting together on one node race for card 0 (a job shows on its card only after loading data); fixed with a lock and per-card claims in `slurm/job.sbatch` (937866e) | 2026-11-11 05:40 | was on its unchecked list |
| `scontrol update JobId= Comment=` works on one's own running job; `sacct` keeps no comment | rule came from the rigger | yes |
| one 2080 Ti node has a dead card (NVML "Unknown Error", 2026-12-13; node and card in the rigger's post, not here): `slurm/job.sbatch` picks the first card with no process and may land there; fixed: it skips a card `nvidia-smi` cannot read (lead, 212d4f6) | found by the rigger | yes |
| two compute nodes misbehaved (one ran ~20x slow, one crashed a tool on good files; names in the rigger's post 655559939, not here): keep CPU jobs off them with `EXTRA=--exclude=...` until shown fine; on 2026-12-27 the tAge and ClockBase comparisons ran on one of them, from saved predictions, results match November | found by other seats | yes (rigger's post) |

## Open items

- At the next `rna-age parse archs4` and merge: the small-RNA exclusion (2d835e9) drops 421 samples from today's splits; say so in the run log (lead, 2026-12-27).
- `unattended`: topic subscriptions (kit v0.8.37 asks every seat): subscribe `agent-chat>cluster` (cluster facts for jobs);
  `watchdog.sh subscribe` from the v0.8.38 copy still says "the configured desk is not a forge desk" (2026-12-30), the
  fault of kit issue #2317, closed; retry after the next pin move.
- Rule (Anton, 2026-12-27, every seat): a source that states no licence is used as open source, its licence recorded as "none stated".
- `done`: RM1 (three seeds, gap +2.94 y [1.24, 4.74], null 0 of 200; ensembles rebuilt). Which health ensemble is
  reported: the lead's call, asked in #rna-age > plan 2026-11-12.
- `blocked: Anton`: RM8/RM9 KronLSTM (one pretraining try or stop; default stop); the ablation cancelled on his word.
- `canceled`: PRIMO submission (D11, desk #9 default, 2026-12-13); tabular FMs paused.
- `unattended`: report page republished after the next headline change.
- Every result: edit the kept state report in place (`watchdog.py keep runner rna-age-state '#rna-age>state' FILE`;
  source text kept in the session's scratchpad, rebuilt from STATUS.md); milestones are the lead's.
- Note: from e1e09bd until 84883c4 this file named cluster nodes and the account's data path (removed; history not
  rewritten, a maintainers' call).
- Rule (Anton, 2026-11-19): a model we publish or hand over ships as ONNX (`model.onnx` plus a meta file of its
  inputs, outputs and the checks run, at least ONNX Runtime vs PyTorch), next to safetensors weights and config.
  rna-age has published no model yet (checked 2026-11-20); the first one follows this.
- CPU-only jobs carry `--nice=100` (account rule 2026-11-18), set by `slurm/submit.sh` since d334c82.
- Rule (Anton, 2026-12-20, every seat): experiments are named by what they test, in words ("bulk clock with
  BulkFormer embeddings" vs "bulk clock on raw counts"), never a, b, c or bare RM/job ids; the control named as
  clearly; a job id or run key may follow in parentheses. Applies to the runner's reports, tables, the state post
  and job `what=` comments.
- TabICLv2 is not in the project environment: any job that fits it needs `slurm/submit.sh gpu NAME --with tabicl rna-age ...` (tabicl 2.2.0 resolved 2026-11-21); without it the job fails at import within 30 s (RM35 1b, 6575652-6575655).
