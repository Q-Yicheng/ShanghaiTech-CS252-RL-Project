# When Does a Network of Small Specialists Beat a Single Large Model?

**SI252 Reinforcement Learning · Networked Model Collaboration**

A dispatcher sees a task and the progress of its first model call. Should it submit the draft, retry locally, or spend one message to send it to a complementary expert? A single large model faces the same task, progress channel, stopping decision and two-call ceiling. This project solves both systems under explicit quality and communication constraints, then trains and evaluates a finite-state SC-WNPG dispatcher using simulated interactions.

At specialization 0.9 and communication price 0.15, the minimum mean capacity for matching the generalist’s successes per unit cost is 0.135 messages per task. Matching its overall and hard-task success within its cost requires 0.623. The latter contract needs 4.63 times as much capacity. With a hard inventory for a batch of 100 independent tasks, the efficiency threshold is 14 messages. These quantities depend on the specified workload, cost model and service target.

## Read or present

| Artifact | Contents |
| --- | --- |
| [中文主报告](deliverables/report-zh.pdf) · [English paper](deliverables/report-en.pdf) | Parallel preprints with the motivating scenario, prior-work inventory, MDP and information structure, mathematical proofs, worked example, algorithm pseudocode, experiment design, tables and limitations |
| [中文结果专题分析](deliverables/results-analysis-zh.pdf) · [English results analysis](deliverables/results-analysis-en.pdf) | Eight figures with an interpretation of the effects of tariffs, service targets, inventories, signal error, training and deployment |
| [English oral presentation](slides/slides.pdf) · [LaTeX](slides/slides.tex) · [Speaker notes](slides/speaker-notes.md) | 19-slide widescreen talk with pacing, an explanation for each slide and references to the underlying measurements |
| [Research inventory and study plan](STUDY_PLAN.md) · [Epoch handover protocol](READOUT_PROTOCOL.md) · [Fitted deployment protocol](DECODE_PROTOCOL.md) | Sources for COLD and SC-WNPG, design decisions, chronology, seed blocks, endpoints and controls |
| [Result catalogue](results/README.md) · [Numerical checksums](results/SHA256SUMS) | Scenario-level optima, training-seed results, paired contrasts, finite inventories and observed SC checkpoints |

The four supplied manuscripts provide the research background. The two-call simulator, generalist and locked-router controls, capacity and signal thresholds, and finite-training deployment experiments form the course study. All task probabilities and costs are synthetic. Reproduction uses CPU and requires no model endpoints, credentials or datasets.

## Reproduce the project

The tested setup uses Linux, Python 3.12, the versions in [requirements.txt](requirements.txt), GNU Make, latexmk, XeLaTeX and pdfLaTeX. The papers use Liberation Serif and Noto Serif/Sans CJK SC. The slides use Latin Modern, Beamer and TikZ. Figures use Matplotlib and fontTools; Chinese plots use a Noto CJK font installed on the system. With the TeX installation and fonts available, run the following from the extracted project root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce
sha256sum -c results/SHA256SUMS
```

| Command | What it reproduces |
| --- | --- |
| `make structural` | Exact price, service and skill comparisons, expected and hard communication budgets, noisy and blind progress comparisons |
| `make learning` | Original pilot, held-out and transfer experiments, fixed-time and event-based actor handover studies, and two fitted deployment checkpoints in five regimes |
| `make verify` | Independent quality, analytic and inventory checks, dense-history learner replay, handover verification, fitted-model input separation and paired statistical checks |
| `make figures` | Eight vector figures in both languages from the archived numerical data |
| `make products` | Both main reports, both results analyses and the slides from the included tables, data and figures |

`make reproduce` runs the five stages in this order and replaces generated files in place. The default is two workers with single-threaded BLAS. A different numerical software stack can change the last digits. To explore the second deployment experiment with the included observations, run `python code/decode_experiment.py --counts results/decode_counts`. It refits and scores the policies from the archived training counts.

## Locate an implementation

| Topic | Entry points |
| --- | --- |
| Simulator, actions, costs and task mix | [world.py](code/world.py) |
| Bellman–Dinkelbach optimization and quality LP | [oracle.py](code/oracle.py), [matched_quality.py](code/matched_quality.py) |
| Capacity, finite inventory and noisy diagnostics | [bandwidth.py](code/bandwidth.py), [window_budget.py](code/window_budget.py), [observation.py](code/observation.py) |
| Online COLD and SC-WNPG | [learning.py](code/learning.py), [run_learning.py](code/run_learning.py), [learn_transfer.py](code/learn_transfer.py) |
| Deploying a policy across actor resets | [readout.py](code/readout.py), [run_readout.py](code/run_readout.py), [readout_events.py](code/readout_events.py) |
| Fitting a workflow from the same trajectories | [decode.py](code/decode.py), [decode_train.py](code/decode_train.py), [decode_experiment.py](code/decode_experiment.py) |
| LaTeX sources for the reports | [English](report/en.tex), [中文](report/zh.tex), [shared paper structure](report/paper.tex), [results analysis](report/analysis_body.tex) |

## Authorship

The actual student names and team contribution statement belong in [authors.tex](report/authors.tex). The default is anonymous because the team details were not supplied. Use English or romanized names and an English contribution statement for compatibility with the English talk. Rebuilding with `make products` updates both reports and adds a twentieth slide for a supplied contribution statement.
