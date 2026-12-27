# Project plan: HCSD P12, IDperturb in StyleGAN W space

Status as of 27 Dec 2026. Owner: project lead. Group size per handout: 2–4 students.

## 1. Goal and scope

Answer the handout's research question with a reproducible pipeline and an honest comparison:
does the IDperturb angular rule, transferred to StyleGAN2-ADA latents, give a better identity-retention versus
variation trade-off than Gaussian noise of the same magnitude? The handout's protocol is the minimum scope; the
extensions in section 5 are what a 3–4 person group is expected to add.

Out of scope: training generators or recognizers, real-person datasets.

## 2. Deliverables (from the handout) and status

| # | Expected outcome | Status | Next step |
|---|---|---|---|
| D1 | Perturbation variants in Z, W and W+ | **Done**: `Z_ang`, `W_ang`, `W_gauss`, `Wp_*`, `W_ang_safe` in the notebook | unit tests for the geometry (P12-04) |
| D2 | Image grids for multiple anchors and strengths | **Done**: grids and sweeps in `results/full_run_2026-12-09/figs` | more anchors if needed |
| D3 | Retention-vs-variation curves against matched Gaussian noise | **Done**: full run of 9 Dec with CIs, LPIPS, rank-1, EER/FNMR/FDR (`results/full_run_2026-12-09`) | second recognizer (P12-05) |
| D4 | Recommendation of latent space, layer group, perturbation range | Draft report, shared with the group directly (confirmed with CIs): W-space Gaussian or W+ layer groups; angular rule not better | cross-check with a second recognizer (P12-05) |
| D5 | Discussion of geometric assumptions and suitability for synthetic FR data | Draft report, shared with the group directly | radial/tangential ablation (P12-07), report chapter (P12-12) |
| opt | FIQA as biometric-utility measure | Not started | P12-08 |

## 3. Roles

| Role | Responsibilities | 4 people | 3 people | 2 people |
|---|---|---|---|---|
| R1 Lead and integration | plan, repo, reviews, notebook builder, final run, report editing | A | A | A |
| R2 Generation | latent spaces, perturbation methods, ablations, grids | B | B | A |
| R3 Evaluation | recognizers, threshold calibration, LPIPS, FIQA, cross-checks | C | C | B |
| R4 Analysis and reporting | statistics, figures, write-up, presentation | D | B + C | B |

Every pull request is reviewed by one other member; R1 owns `tools/build_notebook.py` merges so the notebook stays
consistent.

## 4. Milestones

Submission deadline: **15 Feb 2027**; presentations on 17 and 24 Feb 2027 (instructor announcement of 9 Dec). The other dates
are proposals.

| Milestone | Content | Target |
|---|---|---|
| M0 Kickoff | repo live, roles assigned, everyone can run quick mode on Colab | week of 7 Dec 2026 |
| M1 Baseline complete | full run with saved artifacts: SUMMARY.csv, CIs, plots, grids (D2, D3) | 13 Dec 2026 |
| M2 Robustness | ElasticFace cross-check, K = 20, threshold sensitivity, tests | 3 Jan 2027 |
| M3 Extensions | radial/tangential ablation, alternative norm rules, ψ sweep, optional FIQA | 17 Jan 2027 |
| M4 Analysis freeze | final figures and tables, recommendation (D4), discussion (D5) | 24 Jan 2027 |
| M5 Submission | report, slides, tagged release `v1.0` with the exact notebook used | 15 Feb 2027 |

## 5. Work packages and backlog

Labels: `experiment`, `evaluation`, `infra`, `analysis`, `docs`; priority `P0` (blocks a deliverable) to `P2`.
P12-01 and P12-02 are done. The rest can become GitHub issues once the group agrees on them.

| ID | Title | Labels | Role | Milestone |
|---|---|---|---|---|
| P12-01 | Re-run full protocol with results saved to Drive; commit SUMMARY.csv, CIs, figures, grids | experiment, P0 | R1 | M1 |
| P12-02 | Make results survive runtime loss: default `USE_DRIVE=True`, write per-condition files to Drive | infra, P0 | R1 | M1 |
| P12-03 | Add a "run remaining cells" helper so the main loop and analysis run back to back | infra, P1 | R1 | M1 |
| P12-04 | Unit tests for `angular_perturb`, `eq6_lower_bound` and Gaussian norm matching (CPU, pytest) | infra, P1 | R2 | M2 |
| P12-05 | Cross-check retention with ElasticFace (handout resource) as a second, independent recognizer | evaluation, P0 | R3 | M2 |
| P12-06 | K = 20 variants per anchor (handout allows 10–20); check that conclusions are stable | experiment, P1 | R2 | M2 |
| P12-07 | Ablation: split the W_ang step into its radial part (toward w̄) and tangential part at matched norm | experiment, P0 | R2 | M3 |
| P12-08 | Optional FIQA (CR-FIQA) score per variant as a biometric-utility measure | evaluation, P2 | R3 | M3 |
| P12-09 | Alternative norm rules: keep ‖w‖, keep ‖d‖ (current), no rule; and ψ ∈ {0.5, 0.7, 1.0} | experiment, P1 | R2 | M3 |
| P12-10 | Threshold sensitivity: report results at FMR 1e-2 and 1e-4 as well as 1e-3 | evaluation, P1 | R3 | M2 |
| P12-11 | Eq. 6 bound in recognizer space: accept/reject variants by ArcFace cosine instead of W cosine | experiment, P2 | R2 | M3 |
| P12-12 | Report: method, protocol, results with CIs, negative-result discussion, limitations | docs, P0 | R4 | M4 |
| P12-13 | Slides and demo grid figure for the presentation | docs, P1 | R4 | M5 |
| P12-14 | Refactor notebook logic into a small `p12/` package so experiments are scriptable | infra, P2 | R1 | M3 |

Why P12-07 matters: for a rotation by cosine c, a fraction (1 − c)/2 of the squared step points toward the average
latent (30% at c = 0.4), against about 1/512 for an isotropic step. Separating the two parts tests whether that pull
toward the average face explains why `W_ang` loses identity faster than `W_gauss`.

## 6. Working agreements (proposal)

- `main` is protected: changes go through pull requests with one review.
- The notebook is generated: edit `tools/build_notebook.py`, regenerate, commit both. No outputs in committed notebooks.
- Every run that is reported gets a folder `results/<run>_<date>/` with config, `env.json`, `calibration.json`,
  `SUMMARY.csv` and figures. Raw parquet files and images stay on Drive.
- Report negative results; never tune the method on the test anchors.
- Weekly 30-minute sync; decisions and run results are recorded in the GitHub issue they belong to.

## 7. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Colab reclaims idle runtimes and deletes `/content` (already happened once) | lost runs | P12-02 (Drive), resumable loop, download zip right away |
| No GPU available on Colab | delays | quick mode fits small sessions; any member can run; Colab Pro account as fallback |
| CUDA/toolchain changes break StyleGAN plugins | setup failure | reference ops already forced; pin versions in `env.json` |
| Single recognizer bias (ArcFace sets τ and scores retention) | weaker claims | ElasticFace cross-check (P12-05) |
| Synthetic-only threshold differs from real data | τ not representative | report FMR sensitivity (P12-10); state limitation |
| Licences (NVIDIA, InsightFace non-commercial) | redistribution issues | never commit weights; fetch at runtime |

## 8. Definition of done

A deliverable is done when its numbers come from a saved run folder, have 95% CIs, are reproducible from a tagged
commit, and are written up in the report with the corresponding figure.
