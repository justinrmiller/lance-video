# Contextual analysis: ideas and proposal

**Status: in progress.** Built: segments cut by meaning with a title and summary
each, a mind map with a summary and themes for each video, shot detection, stored
word timings, the local model client, and scene cards describing what each segment
shows, which search can match and filter on. Not built: people across scenes, and
questions about a video.

A video is cut into parts that are each about one thing, and each can be found by
what was said or what is on screen. That answers "where is the clip about X?"
The mind map answers "what is this about?" and the ordered segments are its
chapters. Neither can answer "which scenes have both of them arguing?" yet.

## The core idea: a hierarchy

| Level | What it is | How to find it | Uses an LLM? |
|---|---|---|---|
| **Shot** | One continuous camera take, or one slide | Picture changes between frames | No |
| **Scene / chapter** | Consecutive shots sharing a place, moment, or topic | Group shots by similarity and dialogue, then let an LLM fix the boundaries | Yes |
| **Video** | The whole thing | Summarize the scene summaries | Yes |

Cheap, exact methods find *where* things change. The LLM only decides *what they
mean*, and refers to shots by number, so it can never invent a timestamp.

Segments are now cut by meaning. The model reads the numbered sentences and shots
and names the ones where a new subject, question or scene begins; length plays no
role. See [pipeline.md](pipeline.md#segmentation).

Results with Qwen 4 on the two talks in the store, checked by reading the
transcript of the first:

| | Length | Parts | Shortest to longest | Time to choose cuts |
|---|---|---|---|---|
| Ray Data | 30 min | 26 | 13 s to 3 min 18 s | 45 s |
| vLLM + LMCache | 35 min | 36 | 9 s to 2 min 22 s | 59 s |

Each announced improvement and nearly every audience question became its own part.
Describing the 52 pictures of the Ray Data talk first took another 100 s and
changed little there (22 parts instead of 26). Films should gain more, since the
setting often marks the scene.

Two other approaches were dropped: scoring pauses and picture changes while aiming
for a length, which ignores meaning, and shifts between sentence embeddings, which
barely beat chance.

## What we could extract

**Per scene**

- Title, summary, and what changes by the end of it
- Setting (place, indoors/outdoors, time of day), mood, type (dialogue, action, montage, credits)
- Who is present, key objects and actions, readable on-screen text
- Notable quotes, each checked against the transcript before it is stored

**Per video**

- Kind of video (film, talk, tutorial, interview), synopsis, themes
- Chapters
- People or characters, with the scenes they appear in
- For films: plot threads and the order of events, including flashbacks

**From other signals, without an LLM**

- Speaker turns (who spoke when), which transcripts lack today
- Pauses and sentence ends from Whisper's word timings, already used for cutting
- Sound events such as music, applause, laughter, and silence
- Pace: shot length, motion, and loudness over time

## What it would make possible

1. **Scene search:** "the tense conversation in the car", ranked by scene
   descriptions as well as frames and dialogue.
2. **Filters:** night-time exteriors, scenes with a given character, slides with code.
3. **Chapters and synopsis** in the Database tab, with a timeline to click through.
4. **Questions about a video**, answered with links to the scenes used as evidence.
5. **Comparison across videos:** recurring themes, or every talk that covers a topic.

## What a quick trial showed

Run on the *How Ray Data Powers Scalable AI Workloads* talk already in the store,
using the local `gemma4:e4b` (8B) model: four segments described from 4 frames
plus transcript, and the full transcript split into chapters.

- **The content was useful.** It read slide titles and figures, and the chapters
  followed the talk's real structure (introduction, offline inference, training
  ingest, Q&A). Descriptions took 4–16 s per segment and chaptering 17 s.
- **The format was not reliable.** Two of four descriptions ran to the output
  limit without producing valid JSON, one of them inventing dozens of fields.
  Chapters overlapped by a segment even though the prompt forbade it.
- **It misread small text:** "RAY SUMMIT" came back as "BAY SUMMIT" in one
  segment, and "ANYSCALE" as "ANSCALE" in another. Frames are stored at 512 px wide.
- **Shot detection must adapt to the video.** ffmpeg's scene score with a typical
  film-style threshold of 0.4 found **no** changes in 10 minutes of either talk.
  Slide changes scored roughly 0.1–0.2.

This was one talk and one small model. **No film has been tested yet**, so film
performance is an open question.

What follows from it: validate every reply and retry on failure, have the model
return only boundaries so scenes can't overlap, and keep larger frames for reading text.

## Model: Qwen 4, run locally

Frames and transcripts never leave the machine. `vlm.LocalVLM` talks to either
runtime, because both serve the same chat endpoint with images and enforced JSON
schemas, which the trial model above did not have.

**llama.cpp starts by itself.** When nothing is running at `--vlm-url`,
`vlm_server.py` starts `llama-server` with the newest Qwen 4 GGUF in the Hugging
Face cache, or the file named by the `LV_VLM_GGUF` environment variable. It never
downloads a model. The server unloads the model after 5 idle minutes, which
frees about 26 GB, reloads it when asked, and stops when `lance-video` exits. A server
you started yourself is used as it is.

To run one yourself:

```bash
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mmproj mmproj-F16.gguf -c 32768 -np 1
```

```bash
mlx_vlm.server --model lmstudio-community/Qwen4-35B-A3B-MLX-4bit
```

mlx-vlm is never started for you. Pass the same name to `--vlm-model`.

On an M4 Pro with 48 GB, llama.cpp loads the model in 16 s, reads about 480 tokens
a second and writes about 42. Every reply matched its schema, with and without
images. Memory is tight: loading the ingest models next to it pushed about 11 GB
to swap, though a 5-minute video still took only 70 s. A smaller quantization would
leave more room.

**Not tried yet:** mlx-vlm, which is only covered by tests against a stand-in server.

## Limits to design around

- **Naming people:** faces are not a reliable source of names. Names should come from dialogue, on-screen text, or a cast list the user supplies.
  Until then, people are "Person A" and so on.
- **Recognized films:** a model may describe a famous film from memory instead of
  from the frames. Every claim should cite its shots, and tests should include
  footage the model cannot know.
- **Transcripts:** `small.en` is English only, and quiet or overlapping film
  dialogue is much harder than a conference talk.
- **Refusals and failures:** mark that scene as unprocessed and carry on.

## How it fits this codebase

- **New tables:** `scenes` (with a text embedding of the summary), and
  `entities`, plus synopsis fields for the video. Each records the model and
  prompt version used, so results can be regenerated selectively.
- **A separate command:** `lance-video analyze`, reading what ingest already
  stored. Analysis is slow, optional, and rerun often while prompts change, so it
  should not force a re-ingest.
- **Resumable:** each scene is saved as it completes, so an interrupted film
  continues where it stopped.

## Suggested order

1. **Shots and semantic segments:** done, except for a timeline in the UI.
2. **Scenes:** done per segment, as scene cards made by `lance-video analyze`.
3. **Whole video:** synopsis, themes and chapters are done; people across scenes are not.
4. **Questions** over the scene layer, with cited clips.

Before step 4, hand-label the scene boundaries of one short film and one talk.
Without that, there is no way to tell whether a prompt or model change helped.

## Decisions needed

- Which film should be the test case? A public-domain one is easiest to share.
- Films first, or talks and films equally?
