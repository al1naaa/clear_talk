# Live demo and troubleshooting

## Before the defense

Use the installed copy with the local fine-tuned weights. A fresh Git clone contains source and reports, not the multi-gigabyte model bundle. Double-click `Start ClearTalk.command` (macOS) or `Start ClearTalk.bat` (Windows), keep the terminal open, and open http://127.0.0.1:8765. Select English in the interface. Confirm the engine is ready using http://127.0.0.1:8765/api/health and ensure ClearTalk large, generic multilingual turbo and the separator are available.

## 90-second demonstration

1. Choose Conversation, Speakers: **2 · at the same time**. Leave language and recognizer at Auto.
2. Load the Kazakh + Russian demo (`samples/two_voices_kk_ru_en/kazakh_and_russian.wav`); play the original and explain this constructed clip has 9.72 s length and 4.8 s overlap.
3. Start transcription while explaining cpWER and SI-SDR. On completion, play Speaker 1 and Speaker 2 separately, and show attributed text and approximate timestamps.
4. Compare the reference in [the demo manifest](../samples/two_voices_kk_ru_en/manifest.json) against the actual output. The known Russian error is a surname substituted for the word meaning roast. Do not claim the exact output before it is returned.
5. If asked for an unseen example, upload a short consented WAV/MP3/M4A: use the simultaneous mode for two overlapping voices up to 30 s, or ordinary Conversation for turn-taking.

A local real-inference smoke test of the installed models on December 6 returned two playable tracks on the prepared example in 37.91 s. The Kazakh output matched the reference after normalization; Russian contained word errors. This is a single observed local run, not a latency benchmark or independent accuracy measurement. Previously measured November bilingual overlap controls are separate: 36 rendered mixtures, pooled 29.52% cpWER and +12.17 dB mean SI-SDR improvement.

## If the demo is slow or unavailable

- Keep the installed app open; run the known demo once before presenting to warm the models. CPU inference time varies. Have a saved screenshot or recording clearly labeled as a previous run, not a live result.
- If the app reports missing files, restore the matching model bundle or rebuild according to [the setup guide](../README.md#quick-start). Do not download gigabytes during the defense.
- If the output falls back to original audio, say so explicitly. Speaker labels are anonymous; language review flags are heuristic, not calibrated confidence.
- For code navigation and measured numbers, use [the technical defense guide](TECHNICAL_GUIDE.md).

The demo audio is assembled from FLEURS training clips under CC BY 4.0. No real user recordings are included. Use audio only with the speakers' consent.
