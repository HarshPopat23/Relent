"""A page where a person hears clips and says whether they start and end well.

python scripts/edge_label.py OUTPUT_FOLDER PLAN.json

PLAN.json: [{"id": "E01", "project": "PROJECT_ID", "request": "the gym story, 30 seconds",
"first": 64, "last": 76}, ...]. first and last are transcript lines, counted from 1. The page does
not say who chose the lines. Writes the sound of every clip and label.html. No AI model is used.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.projects import Store
from utils.ffmpeg import MediaError, run_ffmpeg

AROUND = 2
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Does the clip start and end well?</title>
<meta name="viewport" content="width=device-width">
<style>
body{font:18px/1.55 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1d2529;background:#fff}
.out{color:#6b767c;font-style:italic}.clip{border-left:4px solid #1d2529;padding-left:.8rem;margin:.6rem 0}
button{font:inherit;padding:.6rem 1rem;margin:.3rem .3rem 0 0;border:1px solid #77858c;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#1d2529;color:#fff}textarea{width:100%;font:inherit;margin-top:.8rem}audio{width:100%}
fieldset{border:0;padding:0;margin:1rem 0 0}legend{font-weight:600}
</style>
<h1>Does the clip start and end well?</h1>
<p>Press play and listen to the whole clip first. Then answer the three questions.</p>
<p id="where"></p><h2 id="wish"></h2><audio id="sound" controls></audio><p id="silent"></p>
<div id="lines"></div>
<fieldset data-q="topic"><legend>Is the clip about the request?</legend><button data-a="yes">Yes</button><button data-a="no">No</button></fieldset>
<fieldset data-q="start"><legend>Is the start good? You can follow it, and it does not begin in another topic.</legend><button data-a="yes">Yes</button><button data-a="no">No</button></fieldset>
<fieldset data-q="end"><legend>Is the end good? The point was said, and it does not stop too early or too late.</legend><button data-a="yes">Yes</button><button data-a="no">No</button></fieldset>
<textarea id="note" rows="2" placeholder="Why? (you can leave this empty)"></textarea>
<p><button id="back">Back</button><button id="next">Next</button><button id="save">Save the file</button></p>
<p id="left"></p>
<script>
const cases=__CASES__,answers={},notes={};let at=0;const $=id=>document.getElementById(id);
const questions=[...document.querySelectorAll('fieldset')];
const full=c=>Object.keys(answers[c.id]||{}).length===questions.length;
function count(){$('left').textContent=`${cases.filter(c=>!full(c)).length} clips without all answers`}
function mark(){const mine=answers[cases[at].id]||{};
questions.forEach(q=>q.querySelectorAll('button').forEach(b=>b.classList.toggle('on',mine[q.dataset.q]===b.dataset.a)));count()}
function show(){const c=cases[at];$('where').textContent=`${at+1} of ${cases.length}`;$('wish').textContent=c.request;
$('sound').hidden=!c.sound;if(c.sound)$('sound').src=c.sound;else $('sound').removeAttribute('src');
$('silent').textContent=c.sound?'':'There is no sound for this one. Read the text.';
const row=(text,name)=>{const p=document.createElement('p');p.className=name;p.textContent=text;return p};
const clip=document.createElement('div');clip.className='clip';clip.append(...c.lines.map(t=>row(t,'')));
$('lines').replaceChildren(...c.before.map(t=>row('Not in the clip: '+t,'out')),clip,...c.after.map(t=>row('Not in the clip: '+t,'out')));
$('note').value=notes[c.id]||'';mark()}
questions.forEach(q=>q.querySelectorAll('button').forEach(b=>b.onclick=()=>{const id=cases[at].id;
answers[id]={...answers[id],[q.dataset.q]:b.dataset.a};mark()}));
$('note').oninput=e=>{notes[cases[at].id]=e.target.value};
const go=n=>{at=Math.min(cases.length-1,Math.max(0,at+n));show();scrollTo(0,0)};
$('back').onclick=()=>go(-1);$('next').onclick=()=>go(1);
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({answers,notes},null,1)],{type:'application/json'}));a.download='labels_edges.json';a.click()};
show();
</script></html>"""


def case(lines: list[dict], wish: dict, sound: str) -> dict:
    first, last = wish["first"] - 1, wish["last"]
    text = [line["text"].strip() for line in lines]
    return {
        "id": wish["id"],
        "request": wish["request"],
        "sound": sound,
        "before": text[max(0, first - AROUND) : first],
        "lines": text[first:last],
        "after": text[last : last + AROUND],
    }


def page(cases: list[dict]) -> str:
    return PAGE.replace("__CASES__", json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c"))


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder, plan = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    folder.mkdir(parents=True, exist_ok=True)
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    cases = []
    for wish in plan:
        project = store.project(wish["project"])
        if not project:
            raise SystemExit(f"There is no project {wish['project']}")
        lines, source = project["result"]["segments"], project.get("video_path")
        begin, end = lines[wish["first"] - 1]["start"], lines[wish["last"] - 1]["end"]
        sound = f"{wish['id']}.mp3"
        try:
            if not source or not Path(source).is_file():
                raise MediaError("the video file is gone")
            cut = ["-ss", f"{begin:.3f}", "-i", source, "-t", f"{end - begin:.3f}", "-vn"]
            run_ffmpeg([*cut, "-ac", "1", "-b:a", "96k", str(folder / sound)], "No sound.")
        except MediaError as exc:
            print(f"{wish['id']}: only the text, {exc}")
            sound = ""
        cases.append(case(lines, wish, sound))
        print(f"{wish['id']} | {wish['request']} | {end - begin:.0f} s")
    (folder / "label.html").write_text(page(cases), encoding="utf-8")
    print(f"{len(cases)} clips in {folder / 'label.html'}")


if __name__ == "__main__":
    main()
