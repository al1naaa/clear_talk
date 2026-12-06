# Technical defense guide

This guide describes the deployed system and the evidence behind it, not an additional training run. The latest November experiments retained the Round 2 step-600 recognizer and the Libri2Mix separator.

## 1. Problem and task

ClearTalk is a local automatic speech recognition (ASR) and speaker-attributed transcription application for Kazakh, Russian and English meetings, interviews and study recordings. Its ML task is supervised sequence generation: input is speech audio, the target is the ordered transcript in its original languages, and the output is decoded text. The application adds approximate timestamps, anonymous speaker labels, language labels, review flags and optional separated audio. It does not translate speech or identify individuals.

The principal research question is whether adapting the decoder of a strong pretrained ASR model reduces words dropped at language transitions. Mixed-language sequential speech and simultaneous voices are different tasks and evaluated separately.

## 2. Dataset card and preprocessing

| Corpus | Original inspected utterances | Language/domain |
|---|---:|---|
| FLEURS | 11,761 | Kazakh, Russian, English read sentences |
| KSC2 | 13,973 | Kazakh reading/broadcast speech |
| Golos | 18,780 | Russian short phrases |
| Total | 44,514 | 85.9 hours inspected |

Labels are corpus-provided reference transcripts; this is not a fixed-class classification dataset. Language tags come from corpus metadata. Source and usage terms are listed in the [README](../README.md#acknowledgements). Training audio is not redistributed here.

- Cleaning: 20,979 training utterances before cleaning, 20,767 retained; excluded 166 shared sentences, 18 recordings over 30 s, 16 audio/text-length mismatches, 6 under 1 s and 6 demo sources. Validation/test excluded 98 empty Golos transcripts. No audio missing in the inspection.
- Split by corpus roles before mixing: official FLEURS/Golos train, validation and test roles; official KSC2 Test partitioned into validation/test halves within source using a seed. Validation comprised 369 kk + 356 ru + 394 en FLEURS, 400 KSC2, 400 Golos and 300 mixed units = 2,219. Test B reserved 170 units in each of six groups (1,020 total).
- Synthetic mixed example: concatenate 2–4 source clips from alternating languages (maximum 29 s), concatenate transcripts in spoken order. Round 2 uses 5,400 single + 9,000 mixed examples per epoch (14,400). Recipe IDs and source utterance IDs stay within the designated split. These are sequential utterances, not natural intra-sentence code-switching.
- Leakage caveats: speaker identifiers were unavailable for the multilingual manifest; a later saved-recipe audit found one shared normalized train/validation transcript despite no shared utterance IDs. The follow-up removed text collisions; historical metrics are not recomputed. The Kazakh checkpoint's prior exposure to official KSC2 Test is unknown; treat KSC2 results cautiously. No claim of full speaker-disjoint multilingual evaluation.
- Decode/resample mono at 16 kHz. Fixed Whisper feature extraction maps up to 30 s to 128 mel bands × 3,000 frames for large-v3-turbo (80 for small); silence padding/truncation is handled by the feature extractor. No learned normalization fitted on test data.
- Targets: Whisper multilingual byte-level BPE token IDs. Decoder prefix is start-of-transcript, language and transcribe task; optional timestamp tokens or no-timestamps marker, text, end-of-text. A mixed example gets one language prompt (first language for ~70%, another present language otherwise); half retain timestamps. Target cap 440 tokens within 448 decoder positions (observed max 231). Shifted decoder inputs are padded with end-of-text; padded label positions and the supplied language/task labels are ignored (-100). Decoder attention is causal; no explicit padding attention mask is passed by the collator. No stop-word removal, stemming, or lemmatization: ASR must preserve spoken words.

Evidence: [first-round pipeline](../ml_pipeline/PIPELINE.md), [Round 2 data and evaluation](../ml_pipeline/round2/PIPELINE.md), [features and targets](../cleartalk_ml/dataset.py), [splits](../cleartalk_ml/splits.py), [recipes](../data/ml/plans/), [later audit](../ml_pipeline/noise_followup_20261110/PIPELINE.md).

## 3. Architecture

```mermaid
flowchart TD
    A["Mono audio, 16 kHz"] --> B["Log-mel spectrogram"]
    B --> C["Frozen Whisper encoder"]
    C --> D["Autoregressive decoder + LoRA"]
    E["Reference transcript"] --> F["BPE target IDs"]
    F --> D
    D --> G["Vocabulary logits / cross-entropy"]
    G --> H["AdamW updates adapter only"]
    D --> I["Decoded text"]
```

Whisper is OpenAI's encoder-decoder Transformer. The encoder uses self-attention to contextualize acoustic frames; the decoder uses causal self-attention over earlier tokens and cross-attention over encoder states. A vocabulary projection produces logits; softmax defines the next-token distribution. Cross-entropy uses the correct next token under teacher forcing. At inference there are no reference labels: tokens are generated autoregressively, using the model's decoder.

The base is [Kazakh Whisper large-v3-turbo](https://huggingface.co/shyngys879/kazakh-whisper-large-v3-turbo), derived from OpenAI Whisper. Round 2 adds low-rank matrix updates (LoRA: W' = W + (alpha/r) BA) to attention and feed-forward projections in the four decoder layers (q/k/v/out, fc1/fc2). Encoder and original weights are frozen. Trainable 2,129,920 of 811,008,000 (~0.26%). A stronger pretrained acoustic encoder is useful for Kazakh and decoder adaptation fits the 6 GB GPU. The frozen encoder does not learn new acoustic representations in this experiment.

### Application inference (different from training)

```mermaid
flowchart TD
    U["Browser upload or recording"] --> A["FastAPI validation + job"]
    A --> B{"Explicit two-voice mode?"}
    B -->|No| C["Silero VAD + ECAPA embeddings and clustering"]
    B -->|Yes| D["SepFormer two source waveforms"]
    C --> E["Language detection and validation-selected ASR"]
    D --> E
    E --> F["Transcript, language, speaker and time"]
    F --> G["Web review, playback and export"]
```

Silero VAD finds speech, ECAPA represents voice characteristics for clustering, not identity. In Auto, Kazakh and Russian route to ClearTalk large and English to generic Whisper turbo; mixed setting uses ClearTalk large. The detector is generic turbo, not the adapted model's unreliable language token. SepFormer estimates two waveforms in the explicit simultaneous-voice mode (max 30 s); ASR runs on each independently and returns attributed playable tracks. If two usable distinct transcriptions cannot be confirmed, the app falls back to original audio transcription, not a false claim of separation. Models run locally; CTranslate2/faster-whisper decodes; PyTorch/SpeechBrain runs separation. See [conversation](../backend/conversation.py), [app](../backend/app.py), [configuration](../backend/config.py), [overlap](../backend/overlap.py).

## 4. Training and experiment selection

| Setting | Round 2 main run |
|---|---|
| Run ID | large-lr1.5e-4 |
| Framework | PyTorch, Transformers, PEFT |
| Optimizer | AdamW |
| Objective | next-token cross-entropy, ignored labels -100 |
| Learning rate | 1.5e-4 selected from 1.5e-4 vs 5e-4, two 80-update pilots |
| Schedule | linear warmup (60 updates by default), cosine decay to 10% of peak |
| LoRA | rank 16, alpha 32, dropout 0.05, decoder only |
| Regularization | weight decay 0.01 and SpecAugment time-mask probability 0.05 (training defaults) |
| Batch | 4 examples × 4 gradient accumulation = effective 16 |
| Length | 1 epoch: 14,400 examples, 900 optimizer updates |
| Precision / hardware | float32, NVIDIA GTX 1660 Ti 6 GB; probe 3.6–4.4 GB |
| Seed | 20261013 |
| Time | ~16 seconds/update; ~4 hours update time for 900 updates, excluding evaluation |
| Selected checkpoint | 600 by full mixed validation WER (app decoding) |

The code has early stopping and periodic monitors. The 80-update pilot WER was 11.8% for 1.5e-4 vs 17.8% for 5e-4 on the fixed greedy validation monitor. Greedy validation WER fell 56.4% → 9.1%; train loss 0.654 → 0.222 and validation loss 0.636 → 0.393 (minimum 0.387 at 600). Validation loss flattening while train loss continues to decrease suggests a growing generalization gap; more epochs are not justified by this evidence. Monitor curves are not the same evaluation as app decoding. Checkpoints 600 and 900 gave 9.8% and 9.9% on the full mixed validation set respectively; select 600, then evaluate frozen Test B. The report generator describes approximately five hours on the GTX 1660 Ti; the update-only estimate excludes validation/export. A run-to-run variability study was not measured.

![Round 2 learning curves](../ml_pipeline/round2/figures/10_learning_curves.png)

Evidence: [training implementation](../cleartalk_ml/train.py), [training launcher](../scripts/run_training.py), [checkpoint selector](../scripts/select_round2.py), [selection record](../data/ml/results/selection-round2.json), [training log](../ml_pipeline/round2/PIPELINE.md).

## 5. Held-out results and error analysis

WER = (substitutions + deletions + insertions) / reference words. CER applies the same edit-distance formula to characters (spaces removed). Both lower is better, and WER may exceed 100% with insertions; 100 − WER is not classification accuracy. Pooled scores sum edits and reference lengths, rather than averaging per-recording rates. Scoring uses JiWER with Unicode NFKC, lowercase, punctuation/symbol removal, internal apostrophes preserved, and Russian yo-to-ye normalization. The normalization preserves number spelling and lexical choices.

| Model (same 170 Test B mixed recordings, 6,286 reference words) | WER |
|---|---:|
| Pretrained generic turbo, one pass | 43.6% |
| Kazakh turbo starting model, one pass | 30.0% |
| ClearTalk small, one pass | 16.4% |
| ClearTalk large step 600, one pass | **9.7%** |
| App mixed setting | **8.3%** |

The equal-input one-pass baseline comparison improves 20.3 percentage points (95% paired bootstrap improvement interval 16.3–24.2). The full app has a different inference pipeline; do not conflate 8.3% with the recognizer-only result. Single-language tests are documented in the README and [details](DETAILS.md); Kazakh KSC2 worsened from 9.8% to 10.3%, while generic turbo is better for English (5.4% vs 6.6%). This is why automatic routing is validation-based.

On 300 mixed **validation** recordings, missing words fell 2,416 → 170, substitutions 859 → 798, insertions 114 → 106. First-to-second utterance baseline WER rises 15.1% → 46.1%; ours 9.6% → 9.4%. This supports the hypothesis that the adapter helps the recognizer continue after a language change. Names, numbers, hesitation sounds and compounds remain problematic.

Example: a controlled Kazakh/Russian demo returned the Kazakh sentence matching the reference after normalization; the Russian transcript misrecognized the word meaning “roast” as a surname. This is a qualitative example, not a new metric. No confusion matrix is required for an open-vocabulary transcript task; edit counts, per-language results and paired examples are more informative.

![Final Test B results](../ml_pipeline/round2/figures/14_final_test_b.png)

### November follow-up: noise and two simultaneous voices

The follow-up evaluated a new ASR adapter (rank 8, LR 6e-5, seed 20261122, 96 updates, 576 examples, 245,760 trainable parameters) and a fitted SepFormer decoder. No ASR candidate passed the clean-safety/noisy-WER promotion rule: incumbent macro noisy validation WER 17.16%; steps 24/48/96 = 17.93%/17.51%/18.30%. The Libri2Mix separator retained its place: pooled validation cpWER 22.47%, adapted 22.62%, WHAM 30.65%. The latest deployed system therefore uses the original Round 2 step-600 weights.

Held-out bilingual separation: 18 independent pairs, two conditions (clean and white noise, 36 rendered mixtures), pooled cpWER 281/952 = 29.52%, mean SI-SDR improvement +12.17 dB. Kazakh/Russian with white noise reaches 89.92% cpWER. cpWER concatenates each speaker stream and minimizes total word edits over speaker permutations; SI-SDRi measures audio separation quality relative to the input mixture, not text correctness. Neither measures real-world identity or consent. The noise controls use 54 sources (18 per language, three conditions); see the report for WER/CER by corpus. Do not combine these scores with Test B.

Evidence: [test script](../cleartalk_ml/final_test_b.py), [Test B recipes](../data/ml/plans/testB-units.csv), [Test B scores](../data/ml/results/test-final-B.json), [normalization and scoring](../cleartalk_ml/text.py), [November aggregate](pitch/current.json), [November report](pitch/ClearTalk-technical-report.pdf), [November scoring](../scripts/pitch_scoring.py).

## 6. Reproducibility and demo

- [README setup](../README.md#quick-start); [full reproduction instructions](DETAILS.md); [November procedures](pitch/REPRODUCE.md). Separate inference, training and November environments use requirements.txt, requirements-train.txt and requirements-pitch.txt. The test environment is requirements-dev.txt.
- Training flow: download authorized corpora/models using scripts/download_multilingual.py; build corpus table with cleartalk_ml.corpora; generate the frozen plans using the documented Round 1 preparation; prepare Test B with cleartalk_ml.round2 only in a fresh experimental workspace; use scripts/run_training.py --base kazakh-turbo and scripts/select_round2.py; inspect training and validation logs. Historical test results are already recorded; do not use them for checkpoint tuning and do not reset a frozen test guard to obfuscate repeated inspection.
- Export chosen LoRA checkpoint merged into the base to CTranslate2; the expected installed directory is models/multilingual/whisper-large-cleartalk-multilingual. Local model profiles store routes and hashes. Model bundles, raw licensed corpus files, credentials and user recordings are not in Git. A fresh clone may run pretrained models, not the reported fine-tuned model, until weights are restored or rebuilt.
- [Live demo guide](DEMO.md). API at http://127.0.0.1:8765/docs (FastAPI OpenAPI): GET /api/health and /api/models; POST /api/jobs (multipart audio or demo, mode, model, language, speakers, two_voices); GET /api/jobs/{job_id} for status/result; GET /api/jobs/{job_id}/download; playback via assigned media URLs. Jobs use local temporary files, session ownership and expiry. Review flags are not calibrated probabilities; users can correct words/timestamps and export text/subtitles.

## 7. Limitations and ethics

Controlled sequential mixtures change speaker with language. Spontaneous mid-sentence code-switching, natural noise and real multilingual overlap need consented independent recordings and speaker-level references. The English fine-tune did not beat baseline on 28 real AMI overlap clips. No production or universal robustness claim. Local processing reduces exposure but users must obtain consent, check transcripts, respect corpus/model licenses, and avoid speaker identity claims. Retain the incumbent when a proposed improvement fails the validation criterion.

## Defense checklist

| Instructor criterion | Evidence |
|---|---|
| Problem, input/output and objective | Section 1 |
| Dataset, splits, cleaning, leakage | Section 2 and pipeline logs |
| Model, features, tokenizer, loss | Section 3, dataset.py and train.py |
| Training, hyperparameters, curves | Section 4, Round 2 figures |
| Baseline, held-out results and errors | Section 5, Test B JSON and November aggregate |
| Working demo | [DEMO.md](DEMO.md) |
| Repository, report, reproducibility | [README](../README.md), [technical report](pitch/ClearTalk-technical-report.pdf), [reproduction](pitch/REPRODUCE.md) |
