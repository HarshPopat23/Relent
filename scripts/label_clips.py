"""A page where you write down good clips, so that a local model can learn from them.

python scripts/label_clips.py OUTPUT_FOLDER [PROJECT_ID ...]
python scripts/label_clips.py OUTPUT_FOLDER --test

Without a project id it takes every project that is not a test video. The local model suggests
requests and a first guess, one video after another. You correct the first and the last line.
Writes label_clips.html. The page saves labels_train.json for scripts/make_training.py.

--test takes only the videos that scripts/add_videos.py added for the test. You mark every line where
a good clip can start or end, and the page shows no guess, because that would help the model.
It saves tests.json for scripts/topic_test.py and scripts/versions_test.py.

A second run keeps the suggestions of the first one. Ollama must run.
"""

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

# Before the other imports, because they read the models from it.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from make_training import DATABASE, is_test_video, saved_test_videos, test_texts

from core.edges import EDGE_MODEL, RULES_TEXT
from core.finder import ROOM, tokens
from core.llm import LLM_API_KEY, LLM_BASE_URL, LLMError, Service, chat
from core.projects import Store

# {length of a clip: (one idea for so many seconds of the video, at least, at most)}
IDEAS = {30: (90, 3, 8), 60: (180, 2, 4)}
AROUND = 25
# Things that almost no video talks about. The right answer is no clip.
ABSENT = (
    ("how to cook pasta", "pasta cook"),
    ("the price of bitcoin", "bitcoin crypto"),
    ("how to repair a bicycle", "bicycle bike"),
    ("planting tomatoes", "tomato tomatoes garden"),
    ("training a puppy", "puppy dog"),
    ("the best beaches in Spain", "beach beaches spain"),
    ("learning to play the guitar", "guitar"),
)
PROMPT = f"""You get a part of the transcript of a video, with numbered lines. Think of COUNT different short clips of about SECONDS seconds that people would like to share. Take them from different places.

For every clip write "request": what a user would type to get it, in 3 to 9 words and without its length. Use other words than the speaker in about half of them. Then give the number of its first and last line.

{RULES_TEXT}

Respond with ONLY a JSON object of this exact shape, nothing else:
{{"clips": [{{"request": "why he left his job", "first": FIRST, "last": LAST}}]}}

Lines:
"""
SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "maxItems": max(most for _, _, most in IDEAS.values()),
            "items": {
                "type": "object",
                "properties": {
                    "request": {"type": "string"},
                    "first": {"type": "integer"},
                    "last": {"type": "integer"},
                },
                "required": ["request", "first", "last"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}


def rows(lines: list[dict], low: int, high: int) -> str:
    return "\n".join(
        f"[{n + 1}] ({lines[n]['start']:.0f} s) {lines[n]['text'].strip()}"
        for n in range(low, high)
    )


def parts(lines: list[dict], room: int = ROOM - 1500) -> list[tuple[int, int]]:
    """The video in pieces that a local model can read."""
    found, low, used = [], 0, tokens(PROMPT)
    begin = used
    for n in range(len(lines)):
        size = tokens(rows(lines, n, n + 1))
        if used + size > room and n > low:
            found.append((low, n))
            low, used = n, begin
        used += size
    return [*found, (low, len(lines))] if lines else []


def suggest(lines: list[dict], low: int, high: int, model: str, seconds: int = 30) -> list[dict]:
    every, least, most = IDEAS[seconds]
    length = lines[high - 1]["end"] - lines[low]["start"]
    count = min(most, max(least, round(length / every)))
    service = Service(LLM_BASE_URL, LLM_API_KEY, model) if model else None
    raw = chat(
        "",
        PROMPT.replace("COUNT", str(count)).replace("SECONDS", str(seconds))
        + rows(lines, low, high),
        temperature=0.4,
        json_schema=SCHEMA,
        local_limit=700,
        service=service,
    )
    try:
        clips = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])["clips"]
    except (ValueError, KeyError, TypeError):
        return []
    found = []
    for clip in clips:
        first, last, request = clip.get("first"), clip.get("last"), clip.get("request")
        if type(first) is not int or type(last) is not int or not isinstance(request, str):
            continue
        if low < first <= last <= high and request.strip():
            wish = {"request": request.strip(), "first": first, "last": last}
            found.append({**wish, "seconds": seconds})
    return found


def case(number: str, project: dict, clip: dict) -> dict:
    lines = project["result"]["segments"]
    low = max(0, clip["first"] - 1 - AROUND)
    high = min(len(lines), clip["last"] + AROUND)
    return {
        "id": number,
        "project": project["id"],
        "video": project["name"],
        "request": clip["request"],
        "first": clip["first"],
        "last": clip["last"],
        # Ideas of an older version have no length.
        **({"seconds": clip["seconds"]} if clip.get("seconds") else {}),
        "lines": [
            [
                n + 1,
                round(lines[n]["start"], 1),
                round(lines[n]["end"], 1),
                lines[n]["text"].strip(),
            ]
            for n in range(low, high)
        ],
    }


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Good clips for training</title>
<meta name="viewport" content="width=device-width">
<style>
body{font:17px/1.5 system-ui,sans-serif;max-width:50rem;margin:0 auto;padding:1rem 1rem 7rem;color:#1d2529;background:#fff}
input,select,button{font:inherit;padding:.5rem .7rem;border:1px solid #77858c;border-radius:6px;background:#fff}
input{width:100%;box-sizing:border-box}button{cursor:pointer}button.main{background:#1d2529;color:#fff}
.line{display:flex;gap:.7rem;width:100%;text-align:left;border:0;border-left:5px solid transparent;border-radius:0;padding:.25rem .6rem;color:#59656b}
.line.in{border-color:#1d2529;color:#1d2529;background:#eef2f3}.line:focus-visible{outline:3px solid #3b6cff}
.line b{flex:none;width:3.2rem;font-weight:400}#bar{position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:1px solid #77858c;padding:.7rem 1rem;display:flex;gap:.5rem;flex-wrap:wrap;justify-content:center}
label{font-weight:600}#length.bad{color:#b3261e;font-weight:600}
</style>
<h1>Good clips for training</h1>
<p>Correct the request if nobody would type it. Then click the <b>first</b> line of the clip and after that the <b>last</b> line. The first guess is from a small model and is often wrong. Skip a clip when there is no good one.</p>
<p id="where"></p><h2 id="video"></h2>
<label for="request">What the user asks for</label><input id="request" maxlength="200">
<p><label for="seconds">Length</label> <select id="seconds"><option value="30">30 seconds</option><option value="60">1 minute</option></select> <span id="length" role="status"></span></p>
<div id="lines"></div>
<div id="bar"><button id="back">Back</button><button id="skip">Skip</button><button id="good" class="main">Good, next</button><button id="save">Save the file</button><span id="count"></span></div>
<script>
const cases=__CASES__,KEY='relent-label-'+__NAME__;const $=id=>document.getElementById(id);
let done={},at=0,first=0,last=0,half=false;
try{done=JSON.parse(localStorage.getItem(KEY))||{}}catch{done={}}
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(done))}catch{/* The file can still be saved. */}};
const line=n=>cases[at].lines.find(l=>l[0]===n);
function mark(){document.querySelectorAll('.line').forEach(b=>{const n=+b.dataset.n;b.classList.toggle('in',n>=first&&n<=last)});
const s=line(last)[2]-line(first)[1],want=+$('seconds').value,ok=s>=want/2&&s<=want*1.25;
$('length').textContent=half?'Now click the last line.':`This clip has ${Math.round(s)} seconds.`+(ok?'':` That is too ${s<want/2?'short':'long'} for this length.`);
$('length').className=ok||half?'':'bad';$('good').disabled=half||!ok||!$('request').value.trim();
$('count').textContent=`${Object.values(done).filter(d=>d!=='skip').length} good, ${cases.length-Object.keys(done).length} left`}
function show(){const c=cases[at],d=done[c.id];const v=d&&d!=='skip'?d:c;first=v.first;last=v.last;half=false;
$('where').textContent=`${at+1} of ${cases.length}`+(d==='skip'?', skipped':d?', done':'');$('video').textContent=c.video;$('request').value=v.request;
$('seconds').value=v.seconds||(line(last)[2]-line(first)[1]>37?60:30);
$('lines').replaceChildren(...c.lines.map(([n,a,,t])=>{const b=document.createElement('button');b.className='line';b.dataset.n=n;
const time=document.createElement('b');time.textContent=`${Math.floor(a/60)}:${String(Math.floor(a%60)).padStart(2,'0')}`;const text=document.createElement('span');text.textContent=t;b.append(time,text);
b.onclick=()=>{if(half&&n>=first){last=n;half=false}else{first=last=n;half=true}mark()};return b}));
mark();document.querySelector('.line.in').scrollIntoView({block:'center'})}
const go=n=>{at=Math.min(cases.length-1,Math.max(0,at+n));show()};
$('request').oninput=mark;$('seconds').onchange=mark;$('back').onclick=()=>go(-1);
$('skip').onclick=()=>{done[cases[at].id]='skip';keep();go(1)};
$('good').onclick=()=>{done[cases[at].id]={request:$('request').value.trim(),seconds:+$('seconds').value,first,last};keep();go(1)};
$('save').onclick=()=>{const out=cases.filter(c=>done[c.id]&&done[c.id]!=='skip').map(c=>{const d=done[c.id];
return{project:c.project,request:`${d.request}, ${d.seconds===60?'1 minute':'30 seconds'}`,first:d.first,last:d.last}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));a.download='labels_train.json';a.click()};
at=Math.max(0,cases.findIndex(c=>!done[c.id]));if(cases.length)show();
</script></html>"""


GUESS = ("first", "last")
TEST_SCRIPT = """
const cases=__CASES__,absent=__ABSENT__,KEY='relent-test-'+__NAME__;const $=id=>document.getElementById(id);
let done={},at=0,starts=new Set(),ends=new Set();
try{done=JSON.parse(localStorage.getItem(KEY))||{}}catch{done={}}
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(done))}catch{/* The file can still be saved. */}};
const line=n=>cases[at].lines.find(l=>l[0]===n),sorted=s=>[...s].sort((a,b)=>a-b);
const fits=()=>{const w=+$('seconds').value;return [...starts].some(a=>[...ends].some(b=>{const s=b<a?0:line(b)[2]-line(a)[1];return s>=w/2&&s<=w*1.25}))};
function mark(){document.querySelectorAll('.row').forEach(r=>{const n=+r.dataset.n;const[s,e]=r.querySelectorAll('button');
s.setAttribute('aria-pressed',starts.has(n));e.setAttribute('aria-pressed',ends.has(n))});
const ok=fits();$('length').textContent=!starts.size||!ends.size?'Mark at least one start and one end.':ok?`${starts.size} starts, ${ends.size} ends.`:'No start and end fit this length.';
$('length').className=ok||!starts.size||!ends.size?'':'bad';$('good').disabled=!ok||!$('request').value.trim();
$('count').textContent=`${Object.values(done).filter(d=>d!=='skip').length} good, ${cases.length-Object.keys(done).length} left`}
function show(){const c=cases[at],d=done[c.id];const v=d&&d!=='skip'?d:c;starts=new Set(v.starts||[]);ends=new Set(v.ends||[]);
$('where').textContent=`${at+1} of ${cases.length}`+(d==='skip'?', skipped':d?', done':'');$('video').textContent=c.video;$('request').value=v.request;$('seconds').value=v.seconds||30;
$('lines').replaceChildren(...c.lines.map(([n,a,,t])=>{const r=document.createElement('div');r.className='row';r.dataset.n=n;
for(const[name,set]of[['Start',starts],['End',ends]]){const b=document.createElement('button');b.textContent=name;b.setAttribute('aria-label',`${name} at line ${n}`);
b.onclick=()=>{set.has(n)?set.delete(n):set.add(n);mark()};r.append(b)}
const time=document.createElement('b');time.textContent=`${Math.floor(a/60)}:${String(Math.floor(a%60)).padStart(2,'0')}`;const text=document.createElement('span');text.textContent=t;r.append(time,text);return r}));
mark();const all=document.querySelectorAll('.row');all[Math.floor(all.length/2)].scrollIntoView({block:'center'})}
const go=n=>{at=Math.min(cases.length-1,Math.max(0,at+n));show()};
$('request').oninput=mark;$('seconds').onchange=mark;$('back').onclick=()=>go(-1);
$('skip').onclick=()=>{done[cases[at].id]='skip';keep();go(1)};
$('good').onclick=()=>{done[cases[at].id]={request:$('request').value.trim(),seconds:+$('seconds').value,starts:sorted(starts),ends:sorted(ends)};keep();go(1)};
$('save').onclick=()=>{const out=cases.filter(c=>done[c.id]&&done[c.id]!=='skip').map(c=>{const d=done[c.id];
return{group:d.seconds===60?'1 minute':'30 seconds',project:c.project,request:`${d.request}, ${d.seconds===60?'1 minute':'30 seconds'}`,first:d.starts[0],last:Math.max(d.starts[0],...d.ends),learned:false,starts:d.starts,ends:d.ends}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify([...out,...absent],null,1)],{type:'application/json'}));a.download='tests.json';a.click()};
at=Math.max(0,cases.findIndex(c=>!done[c.id]));if(cases.length)show();
"""
TEST_WORDS = """<h1>Good clips for the test</h1>
<p>Correct the request if nobody would type it. Then click <b>Start</b> at <b>every</b> line where a good clip can begin, and <b>End</b> at <b>every</b> line where it can stop. Often there are two or three of each. Skip a request when the video has no good clip for it.</p>"""
TEST_STYLE = """.row{display:flex;gap:.5rem;align-items:start;padding:.2rem 0}.row b{flex:none;width:3rem;font-weight:400;color:#59656b}
.row button{flex:none;padding:.1rem .5rem;font-size:.85rem}.row button[aria-pressed=true]{background:#1d2529;color:#fff}
</style>"""


def _for_test(html: str) -> str:
    html = re.sub(r"<h1>.*?</p>", lambda _: TEST_WORDS, html, count=1, flags=re.DOTALL)
    html = re.sub(
        r"<script>.*</script>", lambda _: f"<script>{TEST_SCRIPT}</script>", html, flags=re.DOTALL
    )
    return html.replace("</style>", TEST_STYLE, 1)


TEST_PAGE = _for_test(PAGE)


def absent(name: str, lines: list[dict], count: int = 2) -> list[dict]:
    """Requests about something that this video does not talk about."""
    said = {word.strip(".,!?\"'").lower() for line in lines for word in line["text"].split()}
    order = random.Random(name).sample(ABSENT, len(ABSENT))
    free = [request for request, words in order if not said.intersection(words.split())]
    return [
        {"group": "not there", "project": name, "request": f"{request}, 30 seconds"}
        | {"learned": False}
        for request in free[:count]
    ]


def test_page(cases: list[dict], nothing: list[dict], name: str) -> str:
    """The same page, where the user marks every good start and end."""
    # The guess must not help or mislead the user.
    hidden = [{key: value for key, value in case.items() if key not in GUESS} for case in cases]
    return _filled(TEST_PAGE, __NAME__=name, __CASES__=hidden, __ABSENT__=nothing)


def page(cases: list[dict], name: str) -> str:
    return _filled(PAGE, __NAME__=name, __CASES__=cases)


def _filled(text: str, **values) -> str:
    # In one step, so that a transcript with "__NAME__" in it changes nothing.
    safe = {
        key: json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")
        for key, value in values.items()
    }
    return re.sub("|".join(safe), lambda found: safe[found[0]], text)


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = Path(sys.argv[1])
    testing = "--test" in sys.argv
    wanted = [name for name in sys.argv[2:] if name != "--test"]
    if testing and not wanted:
        wanted = saved_test_videos()
        if not wanted:
            raise SystemExit(
                "There are no videos for the test. Run scripts/add_videos.py test first."
            )
    folder.mkdir(parents=True, exist_ok=True)
    store, texts = Store(DATABASE), test_texts()
    saved = folder / "suggestions.json"
    ideas = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    cases, nothing = [], []
    for name in wanted or [project["id"] for project in store.projects()]:
        project = store.project(name)
        lines = ((project or {}).get("result") or {}).get("segments") or []
        if not lines:
            print(f"{name}: no transcript")
            continue
        if testing:
            nothing += absent(name, lines)
        elif is_test_video(name, lines, texts):
            print(f"{project['name']}: left out, it is a test video")
            continue
        for low, high in parts(lines):
            for seconds in IDEAS:
                key = f"{name}|{low}|{high}" + ("" if seconds == 30 else f"|{seconds}")
                if key not in ideas:
                    try:
                        ideas[key] = suggest(lines, low, high, EDGE_MODEL, seconds)
                    except LLMError as exc:
                        print(f"{project['name']}: {exc}")
                        continue
                    text = json.dumps(ideas, ensure_ascii=False, indent=1)
                    saved.write_text(text, encoding="utf-8")
                for clip in ideas[key]:
                    cases.append(case(f"{key}|{clip['first']}|{clip['request']}", project, clip))
                print(
                    f"{project['name']}: {len(ideas[key])} ideas of {seconds} seconds"
                    f" in lines {low + 1} to {high}",
                    flush=True,
                )
    html = test_page(cases, nothing, folder.name) if testing else page(cases, folder.name)
    (folder / "label_clips.html").write_text(html, encoding="utf-8")
    print(f"{len(cases)} clips to correct in {folder / 'label_clips.html'}")


if __name__ == "__main__":
    main()
