# Changelog

This changelog contains the most important changes in this project. Versions follow semantic versioning: a patch release fixes code without changing any result, a minor release adds features, a major release changes the model or the way it runs.

## Next

* The ablations of v3.0, at 2,500 steps on the schedule of the full run: `K=3` at every site and weight decay on every parameter, on the seed of the full run, and seeds 0 and 2, to set the gain against those of v2.3. The next runs of v3.0 evaluate 640 sequences.

* The recurrent form of v3.0 verified on its trained checkpoint, and v3.0 at about 200M parameters if the ablations hold.

* The v2.0 hybrid and v2.1 on the same benchmarks; the hybrid needs the classes of v2.0.0.

* The spikes of the trained model counted at every code and at the head, for v2.3 and the two runs of v3.0, to turn the additions of one token into an energy estimate.

* The v2.0 hybrid trained with the scheduled surrogate, to measure what spiking the inputs still costs with the same backward pass.

* The two stages of the surrogate gain, apart: from one checkpoint in the stable phase of a warmup, stable, decay schedule, two cooldowns, one narrowing the surrogate and one keeping it fixed.

* Decay as a shift: values of `γ` rounded to `1 - 2^-n`, so that the decay of the state becomes a shift. A model with this decay needs a new training run.

* Spiking RMSNorm in the model: the reciprocal square root as a product of factors `1 + 2^-k`, each chosen by a K=2 FS neuron, so far tested as a standalone module.

## v3.0.0: gated delta rule and K per site, a first attempt (2026-12-24)

A first attempt at a new attention: the state is written with a gated delta rule, and every code has its own number of timesteps. One seed, four changes at once, and the ablations that would attribute the gain still to run: the numbers will be refined when the compute is available. The scripts, the results and the published weights of the earlier versions are unchanged.

### Added

* **`v3.0.0/model.py`, the gated delta rule and K per site.** `ChunkDeltaSpikingSelfAttention` replaces the decay-weighted row normalisation: the state of each head decays by the data-dependent gate, then the key writes the error of the value it reads, at the rate `beta / |k|^2`, with `beta` per token and head read from the spikes of the input of `W_qkv`. Training runs in chunks of 64 tokens in the WY representation; the checks of the script find it equal to the recurrence and to `step()` in float64 within 1e-11, causal on a length that is not a multiple of the chunk, and with finite gradients through the triangular solve. `K_BALANCED` sets the timesteps per site: 3 at the input of `W_qkv`, 4 on `q`, `k` and `v`, 3 at the output of the attention, 3 at the input and at the activation of the MLP, 4 at the head. The surrogate half-width is set per rung, `c * max(T_i, h_i)`, and the weight decay of 0.15 applies to the matrices and to the decay gate, not to the FS ladders, the RMSNorms and the biases. 94,986,720 parameters. Best validation loss **3.5444** at step 9,500, perplexity **34.62**; at equal steps v3.0 is behind the dense control by 0.145, 0.104 and 0.116 nats over steps 1,500 to 3,000, 4,000 to 6,000 and 8,000 to 10,000, against 0.204, 0.175 and 0.189 for v2.3. History in `v3.0.0/results/history`, checkpoint on Hugging Face as `v3.0.0/model.pt`.

* **A variant with `K=2` at the MLP activation**, `bal3443-324` in its name: 94,876,128 parameters, best validation loss 3.5497 at step 9,750, perplexity 34.80, -0.004 ± 0.005 nats from v3.0 over the 37 evaluations from step 1,000. The same loss with `K` weighted by the matrix products at 3.10 instead of 3.33, against 3.00 for v2.3. History in `v3.0.0/results/history`.

* **`v3.0.0/zero_shot.py`**, the `zero_shot.py` of v2.4.0 with v3.0 as a fourth model; the log-likelihoods of the other three are those of v2.4.0 on every question. With `acc_norm`, on ARC-Easy, PIQA and HellaSwag, v3.0 reaches 39.60, 57.83 and 27.48 (mean 41.64). The dense control is ahead by 0.56 ± 0.77 points on the mean, no longer resolved, against 1.38 ± 0.81 for v2.3, and its margin on HellaSwag halves, from 1.00 to 0.50 nats per question. Results in `v3.0.0/results/zero_shot`.

* **`v3.0.0/generate.py`**, generation and probe margins against v2.3 and v2.2. In single completions v3.0 behaves as they do; its margins agree on both minimal pairs, and in the binding prompt it prefers `volcanoes` in all four orderings. Output in `v3.0.0/results/generate`.

* `v3.0.0/diagnostic.py`: the diagnostic of v2.4.0 for the two runs of v3.0, set against the dense control, v2.2 and v2.3. It prints the runs at equal steps and over three windows, and writes two figures to `v3.0.0/figures`: the validation loss of every run and the difference from the dense control above the learning rate.

### Changed

* The README gains a section on v3.0.0, its rows in the tables of the results, of the runs and of the operations of one token, and a v3.0 column in the probes; the trajectory and the roadmap record the scaling to about 200M parameters of [FS2-SSA-LM-200M](https://github.com/LRMTV94/FS2-SSA-LM-200M). The figure of the key results is the validation loss of `v3.0.0/figures`; the one of v2.4.0 moves to the section on the dense control. The README of v2.4.0 is kept in `docs/v2.4.md`, unchanged apart from its relative links.

### Known limits

* One seed, and four changes at once: the gated delta rule, `K` per site, the surrogate per rung and the groups of weight decay.

* The dense control was trained with weight decay on every parameter, v3.0 without it on the FS ladders, the RMSNorms and the biases: the recipe is not the same.

* The evaluations of the two runs average 320 sequences, 80 batches of 4, against 640 for the other runs, so one evaluation scatters by about 0.020 nats against 0.010 and the best is optimistic: the means over the windows are the measure.

* The spikes of the trained model are not counted, and the recurrent form is verified on random weights, not yet on the trained checkpoint.

## FS2-SSA-LM-200M v1.0.0: scaling to about 200M parameters (2026-12-09)

The model of v2.3.0 at about 200M parameters, trained next to a dense control of the same size and evaluated as in v2.4.0, in its own repository, [FS2-SSA-LM-200M](https://github.com/LRMTV94/FS2-SSA-LM-200M). The model scales: the gap to the dense control holds with size, and at 200M the spiking model is ahead of the dense control of v2.4.0. The scripts, the results and the published weights of this repository are unchanged.

### Added

* **The spiking model at about 200M parameters and its dense control.** The model of v2.3.0 with width 896, 14 heads of 64 and 16 layers, 202,529,376 parameters, and Softmax + GELU, 200,247,040 parameters, both trained on the same 20,000 steps of 64 sequences of 1024 tokens, the same learning rate, schedule and data. Best validation loss **3.4038** at step 19,750 for the spiking model, perplexity **30.08**, and **3.2028** at step 18,750 for the dense control, perplexity **24.60**: 0.201 nats, against 0.184 in v2.4.0. In perplexity points the gap narrows, 5.48 against 6.40, as the ratio of the perplexities holds, 1.22 against 1.20. At equal steps it is 0.16 nats up to step 8,000 and 0.21 from step 12,000 to the end. Checkpoints on Hugging Face, [Matt-94/FS2-SSA-LM-200M](https://huggingface.co/Matt-94/FS2-SSA-LM-200M), as `v1.0.0/model.pt` and `Dense_Baseline/model.pt`.

* **Zero-shot benchmarks**, with the `zero_shot.py` of v2.4.0 set to the two models. With `acc_norm`, on ARC-Easy, PIQA and HellaSwag: the dense control 44.70, 61.04 and 30.58 (mean 45.44), the spiking model 42.00, 58.49 and 29.06 (43.18). Paired, the dense control is ahead by 2.26 ± 0.82 points on the mean of the three, against 1.38 ± 0.81 in v2.4.0, two gaps that differ inside their interval. At 200M the spiking model is ahead of the dense control of v2.4.0, 43.18 against 42.20.

* **Fluency test**, with the `fluency.py` of v2.3.0 set to the two models: the spiking model loops in 6.0% of its continuations against 15.3%, with a rep-4 lower by 0.066 ± 0.030, and GPT-2 large finds the dense continuations more likely by 0.29 ± 0.09 nats per token; the two hold the topic of the prompt alike.

* `diagnostic.py`: the diagnostic of v2.4.0 for the two runs, each found by the name, the seed and the number of steps it stores, since two runs of this repository carry the same names on 10,000 steps.

### Known limits

* One seed for each of the two runs.

* The two runs draw 1.31B tokens from a training split of 450M, about 2.9 passes, and the dense control fits the repeated tokens more.

* From step 17,250 the gradient norm of the spiking run stays above 1, so the clip at 1.0 is active over its last 2,750 steps; a run resumed with the clip at 2.0 is to be reported apart.

* The recurrent form is not verified on the checkpoint at 200M yet.

## v2.4.0: dense control on 10,000 steps, zero-shot benchmarks (2026-11-24)

A dense control trained on the recipe of v2.2 and v2.3, and the dense control, v2.2 and v2.3 evaluated zero-shot on ARC-Easy, PIQA and HellaSwag. The model does not change. The new dense control replaces the one of v1 as the reference of the comparisons; the scripts, the results and the published weights of the earlier versions are unchanged, apart from the fixes below.

### Added

* **`v2.4.0/model.py`, the dense control on 10,000 steps.** The `model.py` of v2.3.0 with one entry of `CONFIGS`, `softmax + gelu 10k`: Softmax + GELU on the 10,000 steps, the learning rate and the data of v2.2 and v2.3. Every class and the training loop are unchanged. 93,340,800 parameters. Best validation loss **3.4554** at step 9,500, perplexity **31.67**, 0.0845 nats below the control of v1, which was trained on a schedule of 7,500 steps. Against it v2.2 is 0.1591 nats behind and v2.3 0.1841; at equal steps the gaps are 0.183, 0.156 and 0.165 nats for v2.2 and 0.204, 0.175 and 0.189 for v2.3 over steps 1,500 to 3,000, 4,000 to 6,000 and 8,000 to 10,000. History in `v2.4.0/results/history`, checkpoint on Hugging Face as `Dense_Baseline/model.pt`, the one of step 9,500.

* **`v2.4.0/zero_shot.py`, zero-shot benchmarks.** ARC-Easy (test split, 2,376 questions), PIQA (validation, 1,838) and HellaSwag (validation, 10,042) through the LM Evaluation Harness, for the dense control, v2.2 and v2.3. Every choice is scored by its log-likelihood, one sequence per forward pass; `acc`, `acc_norm` and the margin of every question are compared pair by pair, question by question, with 95% intervals over the questions. Self-contained, with the classes of v2.3.0 and the weights from Hugging Face; it writes its files after every task of every model and starts again from the first one missing.

* `v2.4.0/diagnostic.py`: the diagnostic of v2.3.0 with the dense control of v2.4.0 as the reference. It reads the runs of `v2.2.0/results/history` and `v2.3.0/results/history` and the dense control, each found by the name and the seed it stores. It prints every run against the dense control, the paired table of v2.2 and v2.3 against it and the two dense controls at equal steps, and writes two figures to `v2.4.0/figures`: the validation loss of every run, the two dense controls included, and the difference of v2.2 and v2.3 from the dense control at equal steps, above the learning rate of the three runs and the shorter one of the control of v1.

* **Results** in `v2.4.0/results/zero_shot`: every question of every model with the log-likelihood of every choice, the accuracies as lm-eval reports them, and the printed report. With `acc_norm`, on ARC-Easy, PIQA and HellaSwag: the dense control 40.19, 58.43 and 27.98 (mean 42.20), v2.2 39.73, 57.45 and 27.39 (41.53), v2.3 38.51, 56.96 and 27.01 (40.83). Paired, the dense control is ahead of v2.3 by 1.38 ± 0.81 points on the mean of the three; the other pairs stay inside their intervals, while the margins put the dense control ahead of both spiking models on ARC-Easy and HellaSwag.

### Changed

* **The reference of every comparison is the dense control of v2.4.0.** The README measures every run against it: the gaps of v2.2 and v2.3, 0.0746 and 0.0996 nats against the control of v1, become 0.1591 and 0.1841.

* **The control of v1 was not saturated.** `docs/v1.md` stops it at step 7,500 because its validation loss had flattened, and reads the flattening as saturation. Its history records a schedule of 7,500 steps, so its learning rate had reached the minimum there: on the 10,000-step schedule the same model is at 3.5459 at step 7,500 and goes on to 3.4554 at step 9,500, 0.0845 nats below the control of v1. Nor did that control have the token budget of the spiking runs, as the entry of v1.0.0 says: 7,500 steps, 491M tokens, against 10,000 and 655M. `docs/v1.md` and the entries below stay as they were published; the README no longer calls that control compute-matched.

* The README is lighter: the results with the new reference, a section on the dense control, one on the zero-shot benchmarks and the spiking output head in brief. The sections on v2.1 and v2.2 leave it, since their READMEs are in `docs/`, and the tables of the recurrent form, the seeds, the fluency tests and the margins of v2.3 stay in its README, which moves to `docs/v2.3.md`, unchanged apart from its relative links. Its figures are those of `v2.4.0/figures`, with the paired difference of v2.3 and v2.2 from `v2.3.0/figures`.

### Fixed

* `v2.3.0/generate.py` and `v2.3.0/fluency.py` read the v2.3 checkpoint as `v2.3.0/model.pt`. They still had `v.2.3.0/model.pt`, the name of the folder on Hugging Face before it was renamed, and could not load it. `fluency.py` writes `fluency_samples.jsonl`, `fluency_blind.txt` and `fluency_blind_key.json`, the names of the files in `v2.3.0/results/fluency`, and both scripts name `v2.3.0/model.py` as the source of their classes.

* `v2.3.0/current_check.py` is renamed `v2.3.0/recurrent_check.py`, the name the README and this changelog give it.

* `v2.0.0/generate.py` builds its model again. `Block` and `FSGPT` called `SpikingRMSNorm`, a class the file does not define, and stopped with a `NameError` in a new session; they call `RMSNorm`, the class the file defines, with the same code and the same keys.

* `docs/v1.md` and `docs/v2.md` show their training curves again. They pointed to `figures/summary_grid.png`, which v2.1.0 moved to `v2.0.0/figures`, and point there now.

### Known limits

* One seed for the dense control, as for v2.2 and v2.3.

* The dense control does not see the batches of v2.2 and v2.3: its initialisation consumes the random state differently.

* The v2.0 hybrid and v2.1 are not evaluated on the benchmarks yet.

* At this scale HellaSwag stays near chance, 27 to 28% against 25%, and PIQA does not separate the three models.

## v2.3.0: spiking output head (2026-11-19)

The input of the output head is coded into spikes, so every matrix product of the model has a spike operand. The model gains 10,944 parameters; the scripts, the results and the published weights of v2.0, v2.1 and v2.2 are unchanged.

### Added

* **`v2.3.0/model.py`, the spiking output head.** On the SSA model `FSGPT` codes the final RMSNorm with a `SignedFSNeuron`, `fs_head` (K=3, the threshold scale of the reads, learnable per channel, gain `alpha1`), before `W_head`, which stays tied to the embedding. `read_head` serves `forward` and `step`, and `spike_stats` reports the head. `fs_head` is built after the initialisation with the random state put back, so every other weight and every batch are those of the v2.2 run: the two runs are paired. 94,761,936 parameters, 10,944 more than v2.2. The 28.95 million MACs per token of the head become additions; the multiplications left in floating point, about 813,000 per token, are 0.87% of the operations of the matrix products, 0.76% without the gains and the norm weights, which can be folded into the weights and thresholds that follow.

* **One run**, `ssa K=3 +/- L g var alpha app data decay width sched spike head`, the one entry of `CONFIGS`: validation loss **3.6395**, perplexity **38.07**, 0.0250 nats above v2.2 and 0.0177 below v2.1 at K=3. At equal steps the gap to v2.2 is 0.022, 0.019 and 0.024 nats over steps 1,500 to 3,000, 4,000 to 6,000 and 8,000 to 10,000. History in `v2.3.0/results/history`, checkpoint on Hugging Face as `v2.3.0/model.pt`.

* **Seeds 0 and 2** of the same run, on the same schedule, stopped at step 2,500, in `v2.3.0/results/stability_seed`: averaged over steps 1,500 to 2,500 the three seeds are 0.017, 0.023 and 0.039 nats behind v2.2, with a spread of 0.011 nats.

* `v2.3.0/diagnostic.py`: reads the four runs of `v2.2.0/results/history`, the v2.3 run, its seeds and the continuations of the fluency test, each history found by the name and the seed it stores. It prints the five runs against the dense control, the paired table of v2.3 and v2.2, v2.3 against v2.1, the three seeds, and the fluency test with every pair, the pairs without a loop and the reference loss at equal rep-4. It writes five figures to `v2.3.0/figures`: the validation loss, the last six evaluations, the paired difference above the half-width, the seeds, and the reference loss against rep-4.

* `v2.3.0/generate.py`, `v2.3.0/recurrent_check.py` and `v2.3.0/fluency.py`, self-contained: they carry the classes of `v2.3.0/model.py`, and a checkpoint without the head code, v2.2 or v2.1, loads into them with the head in floats, recognised from its keys. `generate.py` and `fluency.py` compare v2.3 with v2.2.

* **Verified on the published v2.3 checkpoint** by `v2.3.0/recurrent_check.py`, with no retraining: in float64 the parallel and the recurrent forms give identical logits, with the same argmax on 2 x 1024 tokens. In float32 85.4% of the tokens keep the same argmax, against 83.6% in v2.1, and the validation loss is the same (3.66596 against 3.66604); the two forms then sample different continuations from the same seed.

* **Fluency results** in `v2.3.0/results/fluency`: the continuations of the second run with their scores, the blind reading and its key, and the reports of both runs. Run 1 finds fewer loops in v2.3 (rep-4 -0.024 ± 0.018), run 2 does not (+0.006 ± 0.036), and the other differences are compatible with zero in both; at equal rep-4 the reference loss differs by -0.017 ± 0.045 nats.


### Changed

* **The scripts of v2.3.0 read every model from Hugging Face.** Google Drive could not be mounted in the runtime of the tests (a credential error of Colab), so loading from Drive was removed: the source switches and the Drive paths give way to the file of each model on Hugging Face, in `CONFIGS`. `fluency.py` and `recurrent_check.py` rebuild the validation split from the FineWeb-Edu stream as `model.py` builds it, the tokens from 450M to 500M, in about a minute and a half, and `fluency.py` writes its files to the working folder of the runtime.

* `v2.3.0/diagnostic.py` reads the runs it compares from `v2.2.0/results/history`, instead of keeping copies of them.

* The README is rewritten for v2.3: results, the section What is new in v2.3, a new section that counts the multiplications and additions of one token in v2.2 and v2.3, the probes of v2.3 with the verdicts of v2.2, v2.1 and v1 next to them, the log-prob margins with a column for v2.3, quick start, roadmap and repository tree. Its figures are those of `v2.3.0/figures`. The README of v2.2 moves to `docs/v2.2.md`, unchanged apart from its relative links.

### Known limits

* One full-length seed: seeds 0 and 2 stop at step 2,500, and v2.2 has a single seed.

* Generation is not reproducible bit for bit across sessions: the two runs of the fluency test drew different continuations with the same seeds, and the continuations of the first run were not kept.

* The spikes that reach the head are not counted yet, so the additions of the head give no energy estimate.

* In-context binding still fails: v2.3 prefers `volcanoes` for the word, in all four orderings of the prompt.

## v2.2.0: scheduled surrogate (2026-11-01)

The K=3 model of v2.1 is trained again with a surrogate gradient sized to the threshold of each neuron and narrowed by a scheduler. The forward pass and the number of parameters do not change; the scripts, the results and the published weights of v2.0 and v2.1 are unchanged.

### Added

* **`v2.2.0/model.py`, the scheduled surrogate.** `TriangularSpike` takes its half-width as a tensor, one value per channel, with peak `1 / width` and so area 1, as the step it stands for: narrowing it changes the shape of the gradient, not its scale. In `FSNeuron` and `LearnableFSNeuron` the half-width is `width · _WIDTH_SCALE · s`, with `s` the top threshold of each channel, detached in the learnable neuron so that no gradient flows through the width. `width_scale_at` and `set_width_scale` keep it at `WIDTH = 1.5` through the warmup and bring it down to `WIDTH_END = 1.0` along the cosine of the learning rate: below `1.0 s` the backward pass of a code would exceed the slope of its forward pass. The evaluation line prints the gradient norm of the last step, before clipping. The forward pass is the one of v2.1.0, so a v2.2 checkpoint loads into the classes of v2.1 and a v2.1 checkpoint into those of v2.2.

* **One run**, `ssa K=3 +/- L g var alpha app data decay width sched`, the one entry of `CONFIGS`, from the same initial weights and on the same batches as the K=3 run of v2.1.0: validation loss **3.6145**, perplexity **37.13**, 0.0427 nats below v2.1.0 and level with the v2.0 hybrid (3.6228, and 3.6147 in its rerun). At equal steps the gap is 0.022 nats up to step 6,000 and 0.039 nats over steps 8,000 to 10,000. History in `v2.2.0/results/history`, checkpoint on Hugging Face as `v2.2.0/model.pt`.

* `v2.2.0/diagnostic.py`: the best of the four runs (dense control, v2.0 hybrid, v2.1 at K=3, v2.2) against the dense control, and the paired table of the two K=3 runs, with the half-width at each step. It finds every history by the name it stores, in `v2.0.0/`, `v2.1.0/` and `v2.2.0/`, and writes three figures to `v2.2.0/figures`, one point per evaluation: the validation loss of the four runs, their last six evaluations, and the paired difference in perplexity above the half-width.

* `v2.2.0/fluency.py`: 30 prompts (the three of `generate.py`, twelve written by hand, fifteen beginnings of validation documents with their human continuation), five continuations of 250 tokens per prompt and model with the same random draws, scored with GPT-2 large by rep-4, reference loss and PMI with the prompt, paired by prompt with 95% intervals from the t distribution. Each model takes its weights from Hugging Face or from Drive (`"hf"` or `"drive"` in `CONFIGS`), with progress bars. It writes every continuation with its scores, and a blind copy with the two models under letters. Between v2.2 and v2.1 no difference is distinguishable from zero.

* `v2.2.0/generate.py` and `v2.2.0/recurrent_check.py`, self-contained like those of v2.1: they carry the classes of `v2.2.0/model.py` and take the checkpoint from Hugging Face (`HF_FILE`, `v2.2.0/model.pt`) or from Drive.

* **Log-prob margins** in the README: agreement and plural bias on two minimal pairs, and the name, position and word effects on the four orderings of the binding prompt, for the v2.0 hybrid, v2.1 and v2.2.

### Changed

* The README is rewritten for v2.2: results, the section What is new in v2.2, the probes of v2.2 with the verdicts of v2.1 and v1 next to them, quick start, roadmap and repository tree. Its figures are those of `v2.2.0/figures`. The README of v2.1 moves to `docs/v2.1.md`, unchanged apart from its relative links.

* The reading of the two probes that v2.1 failed is corrected: the margins show that its `were` came from a bias towards the plural in that construction, and its `glaciers` from a preference for the word, not from the most recent candidate.

### Known limits

* The output head reads floats: 576 x 50,257 MACs per token.

* One seed per run. The gain mixes the shape of the surrogate, present from the first steps, and its narrowing, which in this run cannot be told apart from the decay of the learning rate.

* The v2.0 hybrid was trained with the old surrogate: matching it does not show that the spiking inputs cost nothing.

* In-context binding still fails: v2.2 answers `volcanoes` for the position of the object and for the word, not for the name.

## v2.1.0: spiking residual highway (2026-10-21)

The projections of every block now read spikes, and the decay of each head can follow the tokens. The repository is now organised by version; the v2.0 scripts, the v2.0 model and its published weights are unchanged.

### Added

* **`v2.1.0/model.py`, the spiking residual highway.** The inputs of `W_qkv`, `W_proj` and `W_up` are coded into signed FS spikes (`fs_in`, `fs_o` after `norm_o`, `mlp.fs_in`), as the input of `W_down` already was. Each branch normalises and codes its own input; the residual stream stays a real-valued accumulator. The output head still reads floats.

* **Data-dependent decay** (`DataDecay`, `DataDecaySpikingSelfAttention`): `γ_t,h = exp(-softplus(w_h · s_t + b_h + β_h))`, computed from the spike input of `W_qkv` with 576 x 9 weights per block. `β` holds the fixed ladder and `w`, `b` start at zero, so at initialisation the model is the one with the fixed ladder. The parallel form uses the cumulative sum of `ln γ`; the recurrent form keeps the state of v2.0, `S_t = γ_t S_{t-1} + k_tᵀ v_t`, `Z_t = γ_t Z_{t-1} + 1`.

* `data_decay` in `CONFIGS` and in `FSGPT` chooses the fixed ladder or the data-dependent decay. `CONFIGS` lists the three runs of the results under their names; at small scale each one gives the same weights and history, bit for bit, as the script it was trained with.

* **Three runs**, with their histories in `v2.1.0/results/history`:
  * fixed ladder, K=2: validation loss 3.7542, perplexity 42.70;
  * data-dependent decay, K=2: 3.6991, perplexity 40.41;
  * data-dependent decay, K=3 for every FS neuron, one K for the whole model, with the same threshold scales as the K=2 runs: **3.6573**, perplexity **38.75**.

* `v2.1.0/diagnostic.py`, the diagnostic of v2.0 for the three v2.1.0 histories. It tells the runs apart by their exact names, which all carry `g var` and `alpha app` and fell into one category under the rules of v1, and compares them against the fixed-ladder run when the folder holds no dense control. It reads `results/history` and writes `figures/` next to itself, from any working folder and as a notebook cell.

* `v2.1.0/generate.py` and `v2.1.0/recurrent_check.py`, self-contained like those of v2.0: they carry the classes of `v2.1.0/model.py` and take the K=3 checkpoint from Hugging Face (`HF_FILE`, `v2.1.0/model.pt`) or from Drive. The recurrent form comes from the classes themselves (`set_recurrent`, `generate_recurrent`); the four checks and the prompt sets of v2.0 are unchanged.

* **Verified on the published K=3 checkpoint** by `v2.1.0/recurrent_check.py`, with no retraining: in float64 the parallel and the recurrent forms give identical logits, with the same argmax on 2 x 1024 tokens; every attention output goes through a spike read, which absorbs the rounding differences. In float32 83.6% of the tokens keep the same argmax, against 95.2% in v2.0, because v2.1 has more spike thresholds a rounding can cross; the validation loss is the same (3.69110 against 3.69117).

* **Qualitative probes** of the K=3 checkpoint in the README, next to those of v1: outputs of `v2.1.0/generate.py`, seed 1234, one completion per prompt. The plural agreement and the domain prose hold; the binding of Alvarez to volcanoes and the singular agreement across "along with the students", both passed by v1, now fail; induction, arithmetic and code fail as in v1.

* `v2.1.0/figures/validation.png`, with a dark variant: the validation curves of the three runs and of the v2.0 hybrid.

### Changed

* **The repository is organised by version.** `v2.0.0/` holds the scripts of v1 and v2.0 (`model.py`, `diagnostic.py`, `generate.py`, `recurrent_check.py`), unchanged, with their results and figures; `v2.1.0/` holds the v2.1 script with its histories and figure. README, CHANGELOG, LICENSE and `docs/` stay at the root.

* The README is rewritten for v2.1 and the v2.0 README moves to `docs/v2.md`. Its text is unchanged; its links and the paths in `docs/v1.md` follow the new layout.

* Training with the data-dependent decay runs at 8 sequences per forward pass and 8 accumulation steps, the same 65,536 tokens per step: the decay matrix is one per sequence, 341 MB of activations per sequence and block at 1024 tokens against 232 MB.

* `v2.1.0/model.py` resumes a run from the update of the step its checkpoint was saved at, without evaluating that step again, and stops instead of resuming when the history records a best that the checkpoint does not have.

### Known limits

* The output head reads floats: 576 x 50,257 MACs per token.

* One seed per run.

* In-context binding and long-range agreement regress against v1 in the qualitative probes: the model takes the most recent candidate.

## v2.0.0: FS²-SSA (2026-10-06)

The project is renamed **FS²-SSA** (`FS2-SSA` in file names and code). The square stands for the two FS of the design: **few-spike** coding and **softmax-free** attention.

### Added

* **Recurrent form of the attention.** `CausalSpikingSelfAttention` can now mix over time with a fixed state per head instead of the T x T matrix: `S_t = γ S_{t-1} + k_tᵀ v_t`, `Z_t = γ Z_{t-1} + 1`, `out_t = scale · (q_t S_t) / Z_t`. The cost per token no longer depends on how many tokens came before.

* `FSGPT.set_recurrent()`, `FSGPT.step()` and `FSGPT.generate_recurrent()` for inference one token at a time.

* **Verified on the published v1 checkpoint (perplexity 37.14)**, with no retraining: in float64 the parallel and the recurrent forms agree to a relative difference of `6e-16` on the logits, with the same argmax on 2 x 1024 tokens. In float32 a spike whose input sits within rounding distance of its threshold can fire in one form and not in the other: 95.2% of the tokens keep the same argmax, and the validation loss is the same (3.65808 against 3.65814).

* `recurrent_check.py`, the script behind those numbers. Self-contained: it carries the classes of the trained model and takes the weights from Hugging Face or from Drive.

### Changed

* The parallel forward is bit-identical to v1, so training is unchanged and v1 checkpoints load with `strict=True`.

* `generate.py` is self-contained too, with the weights from Hugging Face or from Drive.

* The README is rewritten for FS²-SSA and the v1 README moves to `docs/v1.md`, with three descriptive slips corrected and every number unchanged: the per-head decay ladder is fixed, not data-dependent; the loss gap in the takeaways is +0.0829, as in the results table; the channel gain α is a learnable multiplier initialised in (0.1, 1), not a bounded one.

### Fixed

* `SignedFSNeuron` names its gain `alpha1`, as in the checkpoints. In v1 `model.py` called it `alpha`, so the published weights did not load into it.

### Known limits

* Constant cost per token holds up to the trained context of 1024 tokens: the position embeddings are learned only up to there.

## v1.0.1 (2026-10-03)

Fixes reported in #1. Method, results and checkpoints are unchanged.

### Fixed

* `spike` was called by the FS neurons but not defined in `model.py`. The `TriangularSpike` surrogate used for every run is now included, so `model.py` runs on its own outside the original Colab session;

* Two rows of `CONFIGS` shared the same name, so the sweep would have skipped the per-head decay ladder. That row now has its own name;

* Comments brought in line with the code: the header, the `CONFIGS` legend, the `decay_stats` docstring and the `TARGET_TOKENS` comment.

## v1.0.0 (2026-09-26)

First release.

* A ~94M parameter autoregressive model on FineWeb-Edu with softmax-free causal attention: Q, K, V coded by few-spike neurons at K=2, rows normalised by a per-head decay ladder;

* Validation perplexity **37.44** against **34.46** for the dense softmax + GELU control at the same size, context and token budget (ΔLoss = +0.0829 nats);

* Ablation over five spiking variants, with the training histories in `results/history`;

* Evaluation scripts for diagnostics, figures and text generation.
