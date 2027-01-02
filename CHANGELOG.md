# Changelog

All notable changes to **Relent AI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Changed
- The look "Warm" is softer. A grey wall gets a little warm and does not turn olive, and things that are warm already get more color.
- A look has the same strength in every camera. Where skin or details would suffer, only these parts get less of it, not the whole camera. So one wall has one color in a podcast with several cameras.
- "Words to check" shows far fewer right words. Places, famous names, short names such as NPR and words such as "can't" or "matinée" are known now, and the same word at several places is one question.
- The second speech model hears three places at once. A word that is still unsure is heard once more, with more sound around it.
- In the styles "Signature", "Magazine", "Marker" and "Script" one camera has only white or only dark letters, never both. Words do not stand on a very large title any more, such as the name of a series.
- In "Signature", "Magazine", "Marker" and "Script" the words have one size in the whole video. A long word makes only itself smaller, not the words beside it, and no word is smaller than about 6% of the short side.
- In the same styles phrases end at better places: not after "so much", "two", "a complicated" or "like an".
- In a wide picture the words of these styles may also stand beside a big face. After a camera change they stay at the same height when they can.
- In "Signature" and "Magazine" all words of one camera stand at one place, and dark and white letters do not change there. Before, the words jumped. They leave their place only for a face or a real title.
- In the same styles a small word such as "so", "let" or "even" is never the large one. A phrase without a strong word has one quiet size.
- Phrases end where a person rests: not after "before we", "a lot", "I told my" or "a player whose".
- White letters have a stronger shadow on light pictures, so they can be read on a white shirt or a window.
- "Spotlight" does not mix two sentences any more: "Exactly" comes after "your belief system", not with it. When two very short sentences must share a phrase, a dot stands between them.
- Zooms move like a camera. The picture goes to the face and not only closer, it starts and stops softly, and it still comes a little closer while it stays. In the middle of a shot it goes back slowly and does not jump. The usual sizes are a little stronger.
- When several people sit in one wide picture, automatic zooms and "Camera angles" show the person who speaks, like a second camera, and the wide picture comes back in between. Each zoom block has a choice for who is in it. It works on your computer, with the speaker model that vertical videos use already.
- A zoomed picture is a little sharper, and zooms in vertical videos take about half as long to make.

### Fixed
- A phone that somebody moves is not taken for a new camera any more. So colors do not jump in the middle of a selfie video, and captions, zooms and vertical pictures stay calm there. Real cuts are found also while the phone moves.
- Two parts of a video that are nearly equally light get nearly the same repair. Before, there was a hard border.
- The second speech model is found without the internet when its files are on the computer.
- Words in "Signature", "Magazine", "Marker" and "Script" keep off very large titles with thick letters, for example the name of a series in a white box, and off the bar with the name of a speaker. Around such a title they may be a little smaller, and after it they go back to their height.
- The color repair measures again after its first step, so very yellow, blue or green videos get better. Skin in deep shade does not turn yellow, and two different places do not get matched like two cameras.
- The player shows no picture with a wrong color any more when it jumps to the next piece. In "Your edit" the playhead follows when you move a paused video, so the color goes to the piece that you see.
- The second speech model shows when it is loading. That takes longer than listening to a few words.
- The download of the second speech model shows how far it is, goes on by itself after a break, and says it first when the disk is too full.
- The back of a jacket or a hand does not count as a face any more, so captions do not jump away from it. A pattern on a shirt and a microphone do not count as text.
- A vertical video stands still when the same person only moves. Before, it jumped in dark pictures, and zooms ended there.
- Shirts and hands do not count as titles any more, so zooms are not small because of them.
- A zoom ends when a new picture starts to come in, for example as a growing circle.
- Zooms end at real camera cuts only. Before, a hand or a head that moves in a dark picture counted as a new camera, so zooms stopped there and many places were refused. Slow fades between two cameras count as a cut too.
- Automatic zooms, and "Camera angles", give about as many zooms as you ask for. Long parts without a zoom get one, and another camera distance can start with the cut itself.
- A zoom never pushes a title out of the picture, also a small one such as a name, a place or a subtitle that comes and goes. It goes around another point, or less close.
- Someone far away on a stage gets a zoom too, a bigger one, and comes closer to the middle. A crowd does not.
- Zooms end after a sentence, a comma, before a new part such as "because ...", or at a cut. Before, a short rest in the middle of a sentence was enough. Zooms on a word from the chat follow this too.
- One moment at the end, for example when somebody bows, does not make the whole smooth zoom small any more. With captions, automatic zooms go to places where the words leave room. The captions did not change.
- "Your edit" opens on the first picture of the edit, not on the start of the whole video, which was often black.

### Added
- Color: `/color` in the Edit tab shows your own video in six looks: Clean, Warm, Cinema, Bright, Moody, and Black and white. You choose how strong, warmer or cooler, lighter or darker, on the whole video or on one piece, with Undo.
- Before a look, Relent repairs each camera: too dark or too bright, too yellow, blue or green, grey and flat. What is good already stays as it is. A camera that comes back always gets the same colors, and skin gets a similar color in all cameras.
- Skin stays natural. Relent measures it again after the look, and makes the look softer for a camera where skin or details would suffer. It never makes a person lighter or darker to match somebody else.
- Color in the chat: "make it warmer", "cinema look", "it is too dark", "black and white", "remove the color".
- The player shows the colors in "Your edit" with the same tables as the finished video. Captions are drawn after the color, so they keep their own.
- `scripts/demo_test.py` makes one video with color, captions and zooms together and checks that they do not disturb each other.
- `scripts/app_test.py` uses the app in a real browser on a copy of one of your projects and compares the player with the finished video. `scripts/second_model_test.py` measures the second speech model.
- `scripts/color_test.py` makes test videos in every look from one of your projects, and measures skin and flicker.
- "Words to check" above the transcript: Relent finds words of the edit that do not exist, for example "Morganen", and hears them again in a few seconds of sound. You take the better word with one click. A second speech model (Whisper large-v3-turbo) can be asked too. It is free and runs on your computer.
- Caption style "Marker": written by hand with a thick marker, with a large yellow word and a line under the last one.
- Caption style "Script": round letters that hold each other, like a sign above a shop.
- Caption style "Signature": the word that matters is large and red, in letters with serifs, the words around it are white and stand close to it. At the end of a sentence a line is drawn by hand under the words.
- Caption style "Magazine": a large yellow word with serifs between small capitals, like the title of a magazine.
- Both styles work in the `/caption` window, the preview, the player and the finished video, and in every shape. Words come when they are said. On a white wall or shirt the letters are dark. Colors: red, yellow, green or white, also for "Spotlight".
- Zooms: `/zoom` in the Edit tab opens a window with Automatic, Punch, Smooth, Slow push, Camera angles and Pull back, how strong (soft, normal, strong) and how often (few, normal, many). Relent finds the important words without an AI model: numbers, names and strong words that are said louder than the words around them.
- Every zoom is a block under the timeline. Move it, make it longer or shorter, change its kind and size, or delete it, each with Undo. "Add zoom" puts one at the playhead. A zoom stays with its words when you cut other parts.
- Zooms in the chat: "zoom when he says important", "remove the second zoom", "make all zooms softer", "zoom at 0:12". They come as a suggestion first, like other edits.
- The face stays in the picture in every zoom. A zoom ends when the camera changes. Automatic zooms never go on a picture without a face, such as a sheet or a full logo, or on a title that comes in. Zooms never change captions: every word keeps its place, size and time. When a zoom would push the face under a word, it goes closer around another point, or less.
- The player shows zooms in "Your edit", with the same numbers as the finished video.
- A vertical or square video follows a person who leaves the crop, with one short slide. Before, the face could be cut off. The crop stands still like before when nobody leaves it.
- `scripts/zoom_test.py` makes test videos with zooms from one of your projects, and counts pictures where a face touches the edge.
- Caption style "Spotlight": one or two bold rows, and the word that is said has a color. Yellow is the usual one, green and white are choices in the `/caption` window. It works in the player, the preview and the finished video.
- Correct a word: select a line of the transcript, choose "Correct a word", click the wrong word and write the right one, also everywhere at once. Every caption style, the SRT file, the search and new clips use it. It has its own Undo.
- The pictures for captions and for a vertical video are read faster: several processor cores work together, and one reading of the video is enough. The result is exactly the same.
- "Big and small" is cleaner on difficult videos. Words do not stand on text in the picture (a sheet in the hands, a sign, a logo, a name title). When the camera changes in the middle of a phrase, the words get a new place at that exact picture. Sentences do not break inside a name or before "over the summer". On a white wall the letters are dark and have no shadow. Rows that follow each other start at the same place.
- `scripts/caption_test.py` also counts how often a word stands on text in the picture.
- The player shows the "Big and small" captions live, with the same words, sizes and places as the finished video. For a vertical or square video it also shows the real crop. Relent keeps the plan in `data/captions`, so "Make video" does not look for faces again.
- "Big and small" is easier to read: the big word stays for about 0.6 seconds also when someone talks fast, small words such as "to" do not stand alone, and words are not placed on charts or on the people of a table. On a white slide the letters are dark. In a crowd the words keep their size.
- The message after `/caption` goes away when the edit changes, so its Undo cannot undo something else.
- `/caption` in the Edit tab opens a window with caption styles. You see a style on 5 seconds of your own video first, and use it on the whole edit with one click. Undo takes it back.
- The caption style "Big and small": white words of two sizes, above and below the face. Every word comes when it is said, and the face stays free. It needs no AI model. The old style is now called "Clean" and did not change.
- `scripts/caption_test.py` makes a short test video of the caption styles from one of your projects.
- A clip moves to another place of the video when both second readings agree on it. The clip of the normal search stays as the second version.
- `scripts/add_videos.py` adds every video of a folder, for the training or only for the test.
- `scripts/label_clips.py --test` makes a page where you mark every good start and end of new test videos. The normal page also suggests clips of 1 minute.
- `SECOND_READING=one`: only the best model reads the transcript again.
- The training saves its progress with `--keep`, for example on Google Drive, and goes on after a stop.
- `scripts/versions_test.py` also shows the score with one second reading and the time of each step. `--again` uses saved readings, so a test takes minutes.
- `scripts/add_model.py` takes out an unused block of the model when Ollama cannot load the file.
- When Windows blocks the ports that Python needs (error 10013), Relent takes other ones.
- A clip that you apply and then undo is no longer used as an example for training.
- Every clip says "Sure" or "Please check". The local models read the whole transcript a second time, and a clip is sure when one of them chooses exactly the same start and end. `SECOND_READING=false` turns it off.
- The three versions of a clip can come from different places of the video, and a second reading can find a topic that the search missed.
- Relent remembers which version you picked and which lines you moved, only on your computer. `SAVE_CHOICES=false` turns it off.
- Tools to train your own clip model: `scripts/label_clips.py`, `scripts/make_training.py`, `training/train.py` and `scripts/add_model.py`. See `docs/TRAINING.md`.
- `scripts/versions_test.py` tests the versions and the word "Sure", without labels.
- The text for a model that reads the whole transcript has no example line numbers any more, because a small model copied them.
- A clip shows up to three versions with another start or stop. One click takes another one, without a new question for the AI model.
- "Find with Claude" in the Clip tab: copy the transcript and your request, paste them in a chat with Claude, and paste the answer back. Relent sends nothing by itself.
- `scripts/find_test.py` tests a local model that reads the whole transcript, and `scripts/edge_label.py` makes a page where a person hears clips and judges their start and end.
- A clip starts where its thought starts and stops after its point: a local model reads the lines around the clip and chooses both, and simple rules keep it safe. `EDGE_MODEL` and `EDGE_MODE` choose how.
- A clip about one topic is one piece of the video, and stays close to the length that was asked.
- Before "nothing found", the model reads the closest passages again.
- Claude can also repair a clumsy start or end of a clip.
- `scripts/edges_test.py` tests the start and the stop of clips, without labels.
- A clip moves to the place where the words of the request are said, when the model chose another place. When the words are not clear, the model and the search by meaning must both agree.
- `scripts/topic_test.py` tests if clips are about the request, without labels.
- Clearer rules for the judge: four checks for every cut.
- Long videos: the notes are combined in groups, so they fit in the memory of a small local model.
- A clip keeps the start of a broken sentence and the exception to a claim, and no word of a line that is left out.
- Claude can judge a clip before "Apply", and "Repair all" does every repair in one step.
- A clip leaves out adverts, keeps the answer to a doubted claim, and is one piece of the video when that is almost as good.
- `scripts/score_clip_test.py` scores a blind clip test, for any judge.
- A clear message when YouTube blocks downloads: use the video file instead.
- Vertical and square videos follow the person who speaks (LR-ASD), and shots without a face follow what catches the eye (UNISAL). Both models run on this computer.
- Optional meaning check: a model compares each suggested cut with the original words and offers to keep the missing sentence.
- The meaning check now covers every edit: moved edges, changed choices, cuts by hand and the finished video. Known answers are used again, so only new places need the model. "Make video" shows open warnings first.
- The meaning check asks if the speaker would agree with what a listener now believes, to give fewer false warnings.
- Clips keep whole thoughts: the question, the condition, the name or the "but" next to a passage is added by itself, and the passage says why it is longer.
- "Copy for Claude": copy the words around every cut, ask Claude in a chat, and paste the answer. Relent then shows what is missing, with a button to bring it back. Relent sends nothing by itself.
- `scripts/make_clip_test.py` makes real clips and a blind test of their cuts.
- "Listen to every cut" plays a few seconds around each cut and shows the words that are missing.
- `MEANING_MODE=guided`: the model gets a question about each risky line, such as a lost question, answer, limit or quote.
- `MEANING_SECOND_MODEL`: another model can answer the last question of the meaning check.
- Speakers are found when a video is added, also without a meaning model. `scripts/find_speakers.py` does it for older projects.
- Word checks find "I'm not saying ..." and questions that lost their answer, and give fewer false warnings.
- Local models that think first, such as Granite 4.2, no longer use their whole limit on thoughts.
- Corrections that come minutes later are compared with the sentence they are about.
- Relent finds out which speaker says each line (CAM++, on this computer) and shows it in the transcript.
- Sentences that belong to a cut are shown, with a button to cut them too or to bring the missing part back.
- "Keep only" suggestions show the right time, and "Listen" plays the right part.
- `scripts/make_real_cuts.py` makes fair test cuts from real projects, and a page to label them.
- Word checks also find lost questions, jokes and quotes, and give fewer false warnings.
- "Remove pauses and ums" in the Edit tab. Pauses are found in the sound, without an AI model.
- `scripts/record_chat_edits.py` saves the raw answers of the model for chat edits.
- Standardized open-source packaging with PEP 518/621 `pyproject.toml`.
- CLI script entry points (`relent-ai`, `relent-ai-server`).
- Advanced non-interactive CLI flags (`--source`, `--language`, `--reel`, `--output`, `--json`).
- Pre-commit configuration and developer `Makefile`.
- Multi-OS GitHub Actions CI workflow (Ubuntu, Windows) across Python 3.10-3.13.
- Automated Docker build test and CodeQL security analysis workflows.
- Structured YAML GitHub issue forms and PR templates.
- Comprehensive technical documentation suite (`CLI_REFERENCE.md`, `DEVELOPMENT.md`, `TROUBLESHOOTING.md`).

### Removed
- Removed YouTube Shorts Studio page, API endpoints, Groq integration, and settings; moved YouTube URL validation to `utils/youtube.py` and loopback request checking into `server.py`.
- Removed Hindi, Hinglish, IndicWhisper, Sarvam, and language-selection options; Relent now transcribes English speech only (`language="en"`).

### Changed
- Kept whole thoughts in reels: picked lines now bring unfinished context, joining-word lead-ins, and sentence endings, never cutting a passage in half.
- Fixed clip freezes and audio loudness by cutting intermediate `.mov` clips with uncompressed PCM audio, tiny fades, frame-aligned padding, and a single final `-14 LUFS` AAC encode.
- Joined Parakeet words across short pauses before splitting into sentences, and bumped `CACHE_SUFFIX` to `parakeet-v2-lines2.json`.
- Summarized short transcripts in a single call and enforced a proportional word limit on summaries.
- Replaced the web UI with the light table landing page (`/`) and new editor (`/app`), prerendered via `scripts/prerender.mjs`.
- Refactored ML dependency loading (`torch`, `whisper`, `transformers`) to be lazy for instant startup and offline testing.
- Improved FFmpeg binary resolution with graceful fallback.
- Standardized test suite with fast offline mock fixtures.

---

## [0.1.0] - 2026-08-16

### Added
- **Universal Video Ingestion**: Ingest YouTube URLs or local media files via `yt-dlp` and `pydub`.
- **Speech-to-Text Pipeline**: High-precision transcription with OpenAI Whisper and AI4Bharat IndicWhisper with global timestamp preservation.
- **Hierarchical Map-Reduce Summarizer**: LangChain-powered chunk summarization with dynamic category headers and executive takeaways.
- **Structured Intelligence Extraction**: Automated action items with assignees & deadlines, key decisions, and open questions.
- **Semantic RAG Engine**: Chroma vector store indexing with `all-MiniLM-L6-v2` embeddings for natural language transcript querying.
- **AI Highlight Reel Studio**: Automated prompt-directed segment selection and lossless FFmpeg clipping & concatenation.
- **Multi-Format Export**: One-click intelligence export to PDF, Markdown, and plain text formats.
- **Modern User Interfaces**: Cyberpunk/Glassmorphic React 19 + Vite frontend and standalone Streamlit dashboard.
- **Local Privacy**: 100% on-device AI inference via local Ollama LLMs and local Whisper speech models.
