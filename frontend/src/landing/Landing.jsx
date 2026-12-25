import { useRef } from 'react';
import FilmStage from './FilmStage';

const APP_URL = import.meta.env.VITE_APP_URL || '/app.html';
const REPO_URL = 'https://github.com/HarshPopat23/Relent';

const LINES = [
  ['04:12', 'Good morning everyone, can you hear me at the back?', false],
  ['04:31', 'Today we look at why ice floats on water.', true],
  ['04:38', 'Let me just find my marker.', false],
  ['04:52', 'Water molecules spread out when they freeze.', true],
  ['05:03', 'So the same mass takes more space, and ice is less dense.', true],
  ['05:20', 'Someone close that window, please.', false],
];

const QUESTIONS = [
  ['Does my video leave my computer?', 'Not if you use a local model. Relent runs on your computer, and with Ollama the transcript stays there too. If you choose an online AI service, the transcript text is sent to that service. The video file is not.'],
  ['Which videos work best?', 'Videos where people talk: lectures, interviews, podcasts, talks and meetings. Relent chooses clips from the words, so it cannot judge silent footage.'],
  ['Which languages does it support?', 'English speech only, for now.'],
  ['Which files can I use?', 'MP4, MOV, M4V, MKV, AVI and WebM video, and MP3, WAV, M4A, AAC and FLAC audio. You can also paste a YouTube link to a video you own or may edit.'],
  ['Can it add captions or make vertical video?', 'Not yet. Relent finds the right sentences and joins them into one MP4 in the original shape.'],
  ['What does it cost?', 'Relent is free and open source. You need a computer that can run a local model, or your own key for an online AI service.'],
];

export default function Landing() {
  const story = useRef(null);
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="bar">
        <a className="wordmark" href="/">Relent</a>
        <nav aria-label="Main">
          <a href="#how">How it works</a>
          <a href="#questions">Questions</a>
          <a href={REPO_URL}>GitHub</a>
        </nav>
        <a className="button small" href={APP_URL}>Open Relent</a>
      </header>
      <main id="main">
        <section className="story" ref={story}>
          <FilmStage story={story} />
          <div className="beat first">
            <h1>Say what to keep. Get the clip.</h1>
            <p>Relent is an AI video clipper for long talks, lectures and interviews. It runs on your own computer.</p>
            <div className="actions">
              <a className="button" href={APP_URL}>Cut a video</a>
              <a className="textlink" href="#how">See how it works</a>
            </div>
          </div>
          <div className="beat" id="how">
            <h2>It reads every sentence</h2>
            <p>Add a video. Relent writes down what is said and when, so it can search an hour of talking in one pass.</p>
          </div>
          <div className="beat">
            <h2>You ask, it marks the lines</h2>
            <p>Type a topic and a length, such as “one minute on why ice floats”. Relent marks the sentences that fit.</p>
          </div>
          <div className="beat">
            <h2>The marked lines become one clip</h2>
            <p>The chosen parts are cut from your original file and joined in order. Download the MP4 and post it.</p>
          </div>
        </section>
        <section className="sheet-section" aria-labelledby="sheet-title">
          <div className="sheet-copy">
            <h2 id="sheet-title">See exactly what was kept</h2>
            <p>Every clip comes with its script, word for word from the recording. Nothing is rewritten and no voice is generated.</p>
          </div>
          <ol className="sheet" aria-label="Example transcript with the kept lines marked">
            {LINES.map(([time, text, kept]) => (
              <li key={time} className={kept ? 'kept' : undefined}>
                <time>{time}</time>
                <span>{text}</span>
                {kept && <b>Keep</b>}
              </li>
            ))}
          </ol>
        </section>
        <section className="also" aria-labelledby="also-title">
          <h2 id="also-title">More than the clip</h2>
          <dl>
            <div><dt>Ask the video</dt><dd>Ask a question and get an answer taken from the transcript.</dd></div>
            <div><dt>Notes, ready to share</dt><dd>A summary, action items, decisions and open questions as PDF, Markdown or text.</dd></div>
            <div><dt>Search the words</dt><dd>Find any phrase in the full transcript without scrubbing the video.</dd></div>
          </dl>
        </section>
        <section className="faq" id="questions" aria-labelledby="faq-title">
          <h2 id="faq-title">Questions</h2>
          <div>
            {QUESTIONS.map(([question, answer]) => (
              <details key={question}>
                <summary>{question}</summary>
                <p>{answer}</p>
              </details>
            ))}
          </div>
        </section>
        <section className="last">
          <h2>Start with a video you already have</h2>
          <a className="button" href={APP_URL}>Cut a video</a>
        </section>
      </main>
      <footer>
        <span>Relent is free and open source.</span>
        <a href={REPO_URL}>Source code</a>
      </footer>
    </>
  );
}
