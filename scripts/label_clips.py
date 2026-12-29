"""A page where you write down good clips, so that a local model can learn from them.

python scripts/label_clips.py OUTPUT_FOLDER [PROJECT_ID ...]

Without a project id it takes every project that is not a test video. The local model suggests
requests and a first guess, one video after another. You correct the first and the last line.
Writes label_clips.html. The page saves labels_train.json for scripts/make_training.py.
A second run keeps the suggestions of the first one. Ollama must run.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

# Before the other imports, because they read the models from it.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from make_training import DATABASE, is_test_video, test_texts

from core.edges import EDGE_MODEL, RULES_TEXT
from core.finder import ROOM, tokens
from core.llm import LLM_API_KEY, LLM_BASE_URL, LLMError, Service, chat
from core.projects import Store

PER_PART = 6
AROUND = 25
SECONDS = 30
PROMPT = f"""You get a part of the transcript of a video, with numbered lines. Think of {PER_PART} different short clips of about {SECONDS} seconds that people would like to share. Take them from different places.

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
            "maxItems": PER_PART,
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


def suggest(lines: list[dict], low: int, high: int, model: str) -> list[dict]:
    service = Service(LLM_BASE_URL, LLM_API_KEY, model) if model else None
    raw = chat(
        "",
        PROMPT + rows(lines, low, high),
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
            found.append({"request": request.strip(), "first": first, "last": last})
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


def page(cases: list[dict], name: str) -> str:
    def safe(value) -> str:
        return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")

    return PAGE.replace("__NAME__", safe(name)).replace("__CASES__", safe(cases))


def main() -> None:
    # A Windows console cannot print every title.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder, wanted = Path(sys.argv[1]), sys.argv[2:]
    folder.mkdir(parents=True, exist_ok=True)
    store, texts = Store(DATABASE), test_texts()
    saved = folder / "suggestions.json"
    ideas = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    cases = []
    for name in wanted or [project["id"] for project in store.projects()]:
        project = store.project(name)
        lines = ((project or {}).get("result") or {}).get("segments") or []
        if not lines:
            print(f"{name}: no transcript")
            continue
        if is_test_video(name, lines, texts):
            print(f"{project['name']}: left out, it is a test video")
            continue
        for low, high in parts(lines):
            key = f"{name}|{low}|{high}"
            if key not in ideas:
                try:
                    ideas[key] = suggest(lines, low, high, EDGE_MODEL)
                except LLMError as exc:
                    print(f"{project['name']}: {exc}")
                    continue
                saved.write_text(json.dumps(ideas, ensure_ascii=False, indent=1), encoding="utf-8")
            for clip in ideas[key]:
                cases.append(case(f"{key}|{clip['first']}|{clip['request']}", project, clip))
            print(f"{project['name']}: {len(ideas[key])} ideas in lines {low + 1} to {high}")
    (folder / "label_clips.html").write_text(page(cases, folder.name), encoding="utf-8")
    print(f"{len(cases)} clips to correct in {folder / 'label_clips.html'}")


if __name__ == "__main__":
    main()
