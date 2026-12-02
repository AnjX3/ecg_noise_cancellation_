# AI assistance declaration

Tool: Claude Code (Anthropic, Claude Opus model) used inside the Claude desktop
app with access to this project folder, following the course guidance on agentic
AI (small chunks, tests as acceptance criteria, human review).

| Chunk | What the AI did | What I did |
|---|---|---|
| Planning | Summarised the brief and maths guide, compared the five tracks, proposed a plan | Chose Track B and NLMS as the change; set the timeline around my deadlines |
| Repository setup | Created the folder structure, pinned requirements and setup instructions | Created the public GitHub repository, set up my Git identity, and pushed the commits |
| Data generator | Wrote `src/data.py` from the guide's generator and tests comparing against it | Read the code and ran the tests to confirm it matches the course guide's generator |
| Metrics | Wrote MSE, SNR and CI functions with hand-computed tests | Read the functions and checked the SNR and confidence-interval definitions against the guide |
| LMS baseline | Wrote `src/baseline.py` and tests (guide hand example, 2-tap example) | Worked through the guide's hand example step by step and ran the tests |
| NLMS | Wrote `src/modified.py` and tests (scale invariance, ablation = LMS) | Agreed the hypothesis and the ablation design before any testing; reviewed the update equation |
| Experiments | Wrote the tuning/testing protocol, runner, figures and smoke test; widened the tuning grids after spotting an edge choice; fixed the wins count for error metrics | Approved the protocol, ran the experiments, and went through every result and figure until I could explain the cause of each one |
| Report | Drafted the 3-page report from the results and built the PDF | Reviewed the report before it was pushed and checked its numbers against the results |
| Slides and video | Drafted a slide plan and voice-over script, and a 4-slide version | Made my own slides in Google Slides from the plan |

All code was run and tested locally.
