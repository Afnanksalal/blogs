---
title: "My Wearable Model Trusted a Frozen Sensor, So I Wrote a Paper About It"
date: 2026-12-25
description: "MTMK: a benchmark and a set of tiny wearable and ECG models for one question. What should a model do when its sensors go missing, or worse, keep reporting the same number?"
tags:
  - MTMK
  - Machine Learning
  - Wearables
  - ECG
  - Selective Prediction
  - Edge AI
  - Research
---

A wearable doesn't fail the way a benchmark does.

In a dataset, missing data is a neat blank cell. On a wrist, a channel just disappears. Or a chunk of signal drops out for a while. Or, my favourite, the sensor stops changing and keeps sending its last value like nothing happened.

That last one bothered me the most. A reading frozen at its last value looks fully observed. If your model only checks "is this value missing?", a dead sensor passes the check every single time.

So I spent a while building MTMK to answer two questions separately:

1. How wrong does a small model get when its inputs go bad?
2. When it's unsure, can it tell, and step back instead of guessing?

The second one has a name: selective prediction. The model is allowed to defer a prediction, and you judge it by the error on the cases it keeps. It's the polite version of "I don't know".

It ended up as a full paper: [*Selective Prediction Under Sensor Missingness: A Benchmark for Compact Wearable and ECG Models*](https://github.com/Afnanksalal/MTMK/blob/master/paper/manuscript.pdf). The code is all in [the MTMK repo on GitHub](https://github.com/Afnanksalal/MTMK).

## Twelve tasks

I didn't want a result that only works on one dataset. So the benchmark has 12 tasks across sleep, activity, lab stress, next-day trend forecasting and ECG:

- sleep staging from wearable-style heart rate and motion summaries, from EEG features, and pooled across several cohorts
- lab stress vs baseline, dynamic vs static activity, and free-living behaviour from CAPTURE-24
- an HbA1c group from daily activity in NHANES, and next-day forecasting of NHANES and Fitbit (LifeSnaps) channels
- single-lead ECG rhythm (CinC 2017) and 12-lead normal vs abnormal (PTB-XL)

Every split is grouped by person where the dataset gives me person IDs, so the model never gets graded on someone it trained on.

Then I break the inputs on purpose, and both models see exactly the same broken windows:

- drop whole channels
- cut out a contiguous block covering about 40% of a channel
- fill a span with the last observed value and keep the "observed" flag on, which is the stale sensor case
- for ECG, specific lead subsets and held-out fault mixtures

Because the frozen model and the new model see the same corruptions, I can compare them pair by pair instead of eyeballing two averages.

## The models

The baseline (I call it frozen C) is a small causal temporal CNN that gets the readings plus an explicit mask saying what's actually there.

The new one, v2, is a compact student trained with a pile of stuff stacked together:

- a conditioner that robust-scales the input and, for ECG, masks long runs of exactly repeated values and removes a mask-aware baseline
- a partial convolution, so the first layer normalises over what's actually observed instead of treating blanks as zeros
- masked pretraining, where the encoder learns to reconstruct hidden parts of the signal
- missingness augmentation during training
- teacher-student distillation from bigger models

![Training and deployment paths for the distilled student](/posts/mtmk/pipeline.png)

The distillation part has one detail I like. The teacher scores each training window with its original, untouched inputs. The student often gets a corrupted copy of the same window. So the student learns to give the answer the teacher would give if the sensor hadn't died.

The loss is the standard one, with $T=2$ and $\alpha=0.5$:

$$
\mathcal{L}=(1-\alpha)\mathcal{L}_{\mathrm{sup}}+\alpha T^2 D_{\mathrm{KL}}(\bar p_{t,T}\,\|\,p_{s,T})
$$

To judge deferral I use AURC, the area under the risk-coverage curve. Sort predictions by confidence, keep the top $k$, average the error, and do that for every $k$. Lower is better. AURC mixes up "is the model accurate" with "does it know when it's wrong", so I always report accuracy next to it.

## What worked: a better model under bad inputs

With a block of input missing, the distilled v2 student beat frozen C on all ten classification tasks. On eight of them the paired 95% interval stays clear of zero.

| Task | Frozen C, full input | v2 distilled, full input | Gain with a block missing |
|---|---|---|---|
| Wearable sleep (E1) | 58.2% | 61.4% | +4.0 points |
| Pooled sleep (E1multi) | 62.1% | 64.3% | +2.9 points |
| Pooled wrist stress (E2multi) | 74.7% | 76.3% | +5.3 points |
| 12-lead ECG (ECG12) | 83.3% | 85.7% | +3.0 points |

The full table with all 12 tasks and intervals is in the paper.

![Paired effects of the distilled model compared with frozen C](/posts/mtmk/paired_effects.png)

The ECG one surprised me most. Give PTB-XL only lead I, and the v2 student is 13.4 points more accurate than the frozen model.

Distillation itself was a smaller deal than I expected. The undistilled v2 student already gets most of the gain on ECG12 and pooled stress. Teacher targets add a bit on top in some places, like +1.5 points on wearable sleep with a block missing, and almost nothing in others. Most of the work is done by the conditioning, pretraining and augmentation.

It's not a clean win everywhere either. On external cohorts the pooled sleep model went from 56.0% to 58.8% on BIDSleep and from 62.9% to 64.4% on PSGWatch, but its balanced accuracy there is still only 43.9% and 35.1%. The EEG sleep model got slightly worse on its external telemetry test, 83.8% down to 82.5%.

## What didn't work: my deferral rule

This is the part I'm actually proud of writing down, because it mostly failed.

My first deferral score mixed model confidence with how much of the input was present. Across 47 Holm-corrected comparisons it won once and lost six times.

So I built CCD v2. It marks suspicious flat or repeated ECG values as missing, checks whether the remaining channel layout is one the model supports, scores confidence under repeated test-time masks, and routes unsupported layouts to a fallback predictor. Then I preregistered two studies and committed the score hashes before joining the labels, so I couldn't fool myself afterwards.

On simulated ECG faults it passed three of four criteria. On Chapman-Shaoxing/Ningbo, AURC dropped from 0.159 to 0.085 with stale input. But under the all-tests rule I set in advance, the overall hypothesis is unsupported.

Then came real faults, graded by humans. It passed one of three. On CinC 2011 it improved fault ranking from 0.494 to 0.724 AUROC. Not bad, until you notice that just counting the fraction of missing samples scores 0.864.

My clever rule lost to counting blanks.

On Noise Holter it was worse. CCD v2 barely beat chance at ranking noisy recordings, and the plain model confidence did better. Meanwhile the v2 student's explicit "this is noisy" class probability scored 0.993 for heavy noise.

![Fault ranking on human-graded ECG recordings](/posts/mtmk/fault_ranking.png)

The lesson took me way too long to see. A dead lead and a noisy waveform are different failures. A rule that's good at spotting a missing lead can be useless when the signal is still there but full of junk. If you treat them as the same thing, you get a false sense of safety exactly when the system is choosing which predictions to trust.

So my conclusion is boring and I'll stand by it: report accuracy, deferral and input-quality checks separately, for each kind of fault, on recordings someone else collected.

## Small enough for a watch

All 12 students export to TensorFlow Lite at 51.9 to 73.4 thousand parameters, 238 to 331 KiB per file. Median inference is 0.038 to 1.251 ms per window on one CPU thread. Every export matched PyTorch within tolerance on held-out windows, plus empty-input and flatline probes for ECG. Those timings cover only the model call on my machine, not a full wearable runtime.

Since the paper, the repo has turned into an on-device package: tiny mixture-of-experts gates over the frozen specialists, and an Android app that reads Health Connect and an ECG file.

## What this doesn't show

Plenty, and the paper says so. Lab stress, coarse activity labels and the HbA1c group are proxy endpoints. Some cohorts are small, like 15 people in PPG-DaLiA. Some datasets have no person IDs, so I can't account for within-person dependence there. The v2 comparisons are retrospective and exploratory, on cohorts I'd already looked at. My simulated faults don't tell you how often faults happen in the real world. And none of this says anything about clinical use or fairness across groups. It's research.

## Paper and code

- Paper: [*Selective Prediction Under Sensor Missingness: A Benchmark for Compact Wearable and ECG Models*](https://github.com/Afnanksalal/MTMK/blob/master/paper/manuscript.pdf) ([LaTeX source](https://github.com/Afnanksalal/MTMK/tree/master/paper)), CC BY 4.0
- Code: [github.com/Afnanksalal/MTMK](https://github.com/Afnanksalal/MTMK), MIT. The paper's results come from [commit `66289ac`](https://github.com/Afnanksalal/MTMK/tree/66289ac).

If you use it:

```bibtex
@misc{salal2026mtmk,
  author       = {Salal, Afnan K.},
  title        = {Selective Prediction Under Sensor Missingness: A Benchmark for Compact Wearable and {ECG} Models},
  year         = {2026},
  howpublished = {\url{https://github.com/Afnanksalal/MTMK/blob/master/paper/manuscript.pdf}},
  note         = {Code: \url{https://github.com/Afnanksalal/MTMK}}
}

@software{salal2026mtmk_code,
  author  = {Salal, Afnan K},
  title   = {{MTMK}: selective prediction under sensor missingness for lightweight wearable models},
  version = {0.3.0},
  date    = {2026-12-13},
  url     = {https://github.com/Afnanksalal/MTMK},
  license = {MIT}
}
```

And please cite the datasets you use too. The [dataset manifest](https://github.com/Afnanksalal/MTMK/blob/master/datasets/MANIFEST.md) lists every one, with its licence. Some, like DREAMT, need credentialed access.
