# AI assistance declaration

Tool: Claude Code (Anthropic, Claude Opus model) used inside the Claude desktop
app with access to this project folder, following the course guidance on agentic
AI (small chunks, tests as acceptance criteria, human review).

| Date | Chunk | What the AI did | What I did |
|---|---|---|---|
| 27 Nov | Planning | Summarised the brief and maths guide, compared tracks, proposed a plan | Chose Track B and NLMS; set the timeline |
| 28 Nov | Data generator | Wrote `src/data.py` from the guide's generator and tests comparing against it | _Reviewed / changed: …_ |
| 28 Nov | Metrics | Wrote MSE, SNR and CI functions with hand-computed tests | _Reviewed / changed: …_ |
| 28 Nov | LMS baseline | Wrote `src/baseline.py` and tests (guide hand example, 2-tap example) | _Checked hand examples on paper: …_ |
| 28 Nov | NLMS | Wrote `src/modified.py` and tests (scale invariance, ablation = LMS) | _Reviewed / changed: …_ |
| 29 Nov | Experiments | Wrote the tuning/testing protocol, runner, figures and smoke test; widened the tuning grids after spotting an edge choice; fixed the wins count for error metrics | _Reviewed / changed: …_ |

All code was run and tested locally. I am responsible for, and can explain,
every line of code and every claim in the report and video.

> TODO (student): fill in the right-hand column honestly before submission.
