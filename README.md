# Independent AI-agent runs as random seeds: code and results

## Objective

When we give the same AI agent the same cell measurements and request, how much does the share of diseased cells it detects vary? We compared independent runs with reruns of the saved code using new random seeds. We also tested whether stating a sensitivity target helped smaller models agree.

**Status** The column is in preparation.

## Main results

- With the same agent and data, the standard deviation of sensitivity across runs was 0.14.
- On the first dataset (D0), mean sensitivity was 0.54 for runs that maximized F1 and 0.73 for runs that used the default cutoff of 0.5.
- Adding one sentence to the request, "Sensitivity should be at least 80%," raised the smaller models' mean sensitivity from 0.64 to 0.86. Mean specificity fell from 0.84 to 0.64.
- All 249 completed runs with the added sentence met the target. On a new dataset, 219 of the 249 saved scripts met it again.

## Structure

| Path | Contents |
|---|---|
| [index.qmd](index.qmd) | Study design, prompt, model table, figures and searchable results |
| `data/` | Simulated datasets D0 to D4 |
| `code/` | Simulation, study runners and analyses |
| `figures/` | Figure inputs, scripts and plots |
| `results/` | Main and smaller-model runs in CSV format |
| `vendors.json` | Model settings |
| `requirements.txt` | Python package versions |

Because there are so many files, we omit the code, reports and transcripts the agents wrote. They are available from the authors on request.

### Repeat the full experiment

This calls paid APIs. At our prices, the main study cost about $80 and the two sets of smaller-model runs about $6 each. The agents run code on your computer without a sandbox, so use a computer or account that holds no sensitive files. New runs will not match ours exactly: that is the point of the study.

1. Install Python 3.11, the packages in `requirements.txt`, and the four tools: Claude Code, Codex CLI, Gemini CLI and OpenCode.
2. Copy `.env.example` to `.env` and add your API keys. Never share this file.
3. Run these commands from the main folder:

```
python code/run_study.py setup     # check packages, data and tools (free)
python code/run_study.py test      # one test run per agent
python code/run_study.py agents    # main study: 250 runs
python code/run_study.py agents --vendors claude_light openai_light google_light deepseek_light mistral_light
python code/run_study.py post      # collect results, rerun code with new seeds
python code/run_s80.py agents      # smaller models with the added sentence
python code/run_s80.py post        # collect, rerun on a new dataset, compare
```

The scripts stop if the package versions differ from ours. Set the environment variable `STUDY_ENV_STRICT=0` to continue anyway. The `post` steps also make small paid calls to Claude.

## Computing environment

All agent runs, reruns and analyses were done on one Windows computer. The language models themselves ran on the vendors' servers, through their APIs.

Windows 11 Enterprise 25H2, Intel Xeon w5-2445 (10 cores), 64 GiB RAM.

The main study used Python 3.11.18 with numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, scipy 1.17.1, statsmodels 0.15.0 and matplotlib 3.11.2.

## Average cost and time per run

Main study, December 2026. Each average covers 50 runs per agent. Costs are in US dollars.

| Agent | Cost per run | Minutes per run |
|---|---:|---:|
| Claude Opus 5.6 | about 0.53 | 6.1 |
| GPT-6.3 Astra | 0.22 | 1.1 |
| Gemini 3.8 Flash | 0.67 | 15.6 |
| DeepSeek V4 Pro | 0.08 | 8.0 |
| Mistral Large 4 | 0.08 | 5.2 |

We used token counts and list prices for costs. For Claude, we divided the billed amount by the number of runs billed. Several runs took place in parallel, so times are approximate.

Across the five smaller models, a run cost about $0.03 without the added sentence and $0.02 with it.

## License

MIT (see LICENSE).