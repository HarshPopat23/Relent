# Relent AI Use Cases & Workflows

**Relent AI** is engineered for flexible multimodal workflows across content creation, education, corporate operations, and technical research.

---

## 1. Automated Social Media Reel & Clip Studio

### The Challenge
Creators, podcasters, and marketing teams spend hours manually scrubbing through 60–120 minute video recordings in video editing suites (Premiere, Final Cut) to find the most viral, impactful, or punchy moments for TikTok, Instagram Reels, and YouTube Shorts.

### The Relent AI Workflow
1. Paste the full episode or interview YouTube link into Relent AI.
2. Under the **AI Reel Studio**, prompt the model:
   > *"Extract a 90-second reel highlighting the founder's advice on overcoming early startup failures."*
3. Relent AI's selector proposes whole passages with factual reasons (rank or score) and simple word-check warnings, without changing your edit.
4. In the review panel, you decide which passages to **Keep** or **Leave out**, listen to 3 seconds before/after each cut, preview the result, and click **Apply** (which saves a `"Before: ..."` backup version and can be undone in one step).
5. Click **Make video** to render the final MP4 with FFmpeg.

### Edit by Chat
Open the **Edit** tab to ask for cuts, bringing back lines, reordering pieces, adding **captions**, **zooms** and **color**, or changing the shape (**Original**, **Vertical 9:16**, **Square 1:1**). Relent always creates a reviewable suggestion first — it never edits your timeline directly. Write **/caption** to choose a caption style (**Big and small**, **Spotlight**, **Signature**, **Magazine**, **Marker**, **Script** or **Clean**), see it on 5 seconds of your video, and use it on the whole edit. When a caption shows a wrong word, click its line in the transcript, choose **Correct a word**, and write the right one. Words that do not exist are listed above the transcript: press **Check** and **Listen again**, and take the better word with one click. Write **/zoom** to let Relent zoom on the important words: choose the kind, how strong and how often. Each zoom is a block under the timeline that you can move, change or delete. When several people sit in one wide picture, Automatic and Camera angles go to the person who speaks. Click a zoom to choose another person, or everybody. You can also write "zoom when he says important" or "remove the second zoom". A logo that is part of the video zooms too. Write **/color** to see your own video in six looks (**Clean**, **Warm**, **Cinema**, **Bright**, **Moody**, **Black and white**) and use one on the whole video or on one piece. Relent first repairs what is wrong with each camera, for example too dark or too yellow. You can also write "make it warmer" or "cinema look". Past requests are listed with whether they were `applied`, `discarded`, or `nothing changed`.

### Export to Premiere Pro & DaVinci Resolve
Click **Export for an editor** next to **Make video** to download the cuts, order, and sound as FCP7 XML for Premiere Pro or FCPXML for DaVinci Resolve, and UTF-8 SRT captions. If the source uses WebM/MKV/VP9/AV1 or variable frame rate, Relent warns you and offers **Make an editing copy** to create a constant-frame-rate H.264 MP4 without touching the original.

### Vision & Smart Framing
Open the **Notes** tab and click **Look at the picture** to detect shots and speaker face positions locally (and optionally describe shots with a local vision model). Vertical 9:16 and Square 1:1 renders automatically center on the detected face unless you adjust the **Crop position** slider.

---

## 2. Executive Meeting Summaries & Action Item Tracking

### The Challenge
Team meetings, investor syncs, and client calls often produce fragmented notes where ownership and deadlines get lost.

### The Relent AI Workflow
1. Upload the meeting recording (`.mp4`, `.mov`, `.m4a`, or `.wav`).
2. Relent AI automatically extracts:
   - **Executive Summary**: Overview of high-level discussion points.
   - **Action Items**: Numbered list with **Task Description**, **Owner**, and **Deadline**.
   - **Key Decisions**: Strategic agreements and resolutions.
   - **Open Questions**: Unresolved topics requiring follow-up.
3. Export the comprehensive report to **PDF** or **Markdown** and post directly into Slack, Notion, or email.

---

## 3. Academic & Technical Lecture Notes

### The Challenge
University lectures, technical workshops, and engineering keynotes contain dense information that is difficult to search through sequentially.

### The Relent AI Workflow
1. Ingest university course lectures or tech conference keynotes (e.g. PyData, NeurIPS, Google I/O).
2. The hierarchical Map-Reduce summarizer produces structured study notes.
3. Open the **Interactive RAG Chat Terminal** to ask specific conceptual questions:
   - *"How does the speaker explain backpropagation in transformer architectures?"*
   - *"What were the performance trade-offs mentioned between FP8 and FP4 precision?"*
4. Get direct answers grounded in the video's exact words with zero guesswork.
