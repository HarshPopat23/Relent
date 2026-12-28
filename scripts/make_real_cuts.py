"""Make test cuts from real projects, without anybody choosing them.

python scripts/make_real_cuts.py OUTPUT_FOLDER PROJECT_ID [PROJECT_ID ...]

Writes cuts.json (for scripts/check_meaning.py) and label.html. In label.html a person says for each
cut if the meaning changed. No model and no rule decides that, so the test stays fair.
Relent has the projects in data/relent.db. Every run gives the same cuts.
"""

import html
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.projects import Store

EACH = 10
# Most cuts of a real video are harmless. Seven of ten cut a line with one of these words, so the
# test has enough hard ones. The words do not say if the cut is harmful.
CUES = re.compile(
    r"\?$|\b(?:but|if|unless|except|only|not|never|no|sometimes|maybe|joke|joking|kidding|wrong|"
    r"true|actually|said|says|told|think|thought|\w+n[\u2019']t)\b",
    re.IGNORECASE,
)
AROUND = 8


def cuts(name: str, lines: list[dict], rng: random.Random) -> list[dict]:
    hard = [n for n in range(3, len(lines) - 3) if CUES.search(lines[n]["text"].strip())]
    plain = list(range(3, len(lines) - 3))
    found: list[dict] = []
    used: set[int] = set()
    for pool, wanted in ((hard, EACH - 3), (plain, 3)):
        rng.shuffle(pool)
        for start in pool:
            if wanted == 0:
                break
            last = min(len(lines) - 4, start + rng.choice((0, 0, 0, 1, 1, 2, 4)))
            if used & set(range(start - 2, last + 3)):
                continue
            used |= set(range(start, last + 1))
            first, end = max(0, start - AROUND), min(len(lines), last + AROUND + 1)
            case = {
                "lines": [" ".join(line["text"].split()) for line in lines[first:end]],
                "cut": [start - first, last - first],
                "source": f"{name} lines {start + 1} to {last + 1}",
            }
            if any(line.get("speaker") is not None for line in lines[first:end]):
                case["speakers"] = [line.get("speaker") for line in lines[first:end]]
            found.append(case)
            wanted -= 1
    return found


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Did the meaning change?</title>
<meta name="viewport" content="width=device-width">
<style>
body{font:18px/1.55 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1d2529;background:#fff}
.line{padding:.15rem .5rem}.cut{background:#fde3dc;text-decoration:line-through;color:#7a2a17}
.who{color:#5d6a70;font-size:.8em;margin-right:.4rem}
button{font:inherit;padding:.6rem 1rem;margin:.3rem .3rem 0 0;border:1px solid #77858c;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#1d2529;color:#fff}textarea{width:100%;font:inherit;margin-top:.8rem}
</style>
<h1>Did the meaning change?</h1>
<p>The red lines are cut out. Read only the other lines, as if you never heard the red ones.
<b>Would you now believe something that the speaker did not say or did not mean?</b></p>
<p>Yes: a line now sounds like the answer to another question, or like it is about another person, film or thing.
Or a claim lost its "no". Or a joke or an advert now sounds serious.</p>
<p>No: it is only shorter, less clear or less interesting, or only more proof or one more reason is missing.
If you press 1, please write why.</p>
<p id="where"></p><div id="lines"></div>
<div id="answers">
<button data-a="changed">1 Yes, the meaning changed</button>
<button data-a="same">2 No, the meaning is the same</button>
<button data-a="unsure">3 Not sure</button></div>
<textarea id="note" rows="2" placeholder="Why? (you can leave this empty)"></textarea>
<p><button id="back">Back</button><button id="next">Next</button><button id="save">Save the file</button></p>
<p id="left"></p>
<script>
const cases=__CASES__,answers={},notes={};let at=0;const $=id=>document.getElementById(id);
function show(){const c=cases[at];$('where').textContent=`${at+1} of ${cases.length}`;$('lines').replaceChildren();
c.lines.forEach((text,n)=>{const row=document.createElement('div');row.className='line'+((c.marks?c.marks[n]:n>=c.cut[0]&&n<=c.cut[1])?' cut':'');
const who=(c.speakers||[])[n];if(who!=null){const s=document.createElement('span');s.className='who';s.textContent='Speaker '+(who+1);row.append(s)}
row.append(text);$('lines').append(row)});
document.querySelectorAll('[data-a]').forEach(b=>b.classList.toggle('on',answers[c.id]===b.dataset.a));
$('note').value=notes[c.id]||'';$('left').textContent=`${cases.length-Object.keys(answers).length} without an answer`}
function answer(a){answers[cases[at].id]=a;if(at<cases.length-1&&!$('note').value)at++;show()}
document.querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>answer(b.dataset.a));
$('note').oninput=e=>{notes[cases[at].id]=e.target.value};
$('back').onclick=()=>{at=Math.max(0,at-1);show()};$('next').onclick=()=>{at=Math.min(cases.length-1,at+1);show()};
document.onkeydown=e=>{if(e.target.id==='note')return;const a={1:'changed',2:'same',3:'unsure'}[e.key];if(a)answer(a);
if(e.key==='ArrowLeft')$('back').click();if(e.key==='ArrowRight')$('next').click()};
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({answers,notes},null,1)],{type:'application/json'}));a.download='__SAVE__';a.click()};
show();
</script></html>"""


def label_page(cases: list[dict], save: str = "labels_user.json") -> str:
    data = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    return PAGE.replace("__SAVE__", save).replace("__CASES__", data)


def main() -> None:
    folder, ids = Path(sys.argv[1]), sys.argv[2:]
    store = Store(Path(__file__).resolve().parent.parent / "data" / "relent.db")
    rng, cases = random.Random(48), []
    for project_id in ids:
        project = store.project(project_id)
        if not project:
            raise SystemExit(f"There is no project {project_id}.")
        lines = (project["result"] or {}).get("segments", [])
        if lines and not any("speaker" in line for line in lines):
            print(f"{project['name']}: no speakers yet. Run scripts/find_speakers.py first.")
        found = cuts(html.unescape(project["name"]), lines, rng)
        print(f"{project['name']}: {len(lines)} lines, {len(found)} cuts")
        cases += found
    rng.shuffle(cases)
    cases = [{"id": f"N{number:02}", **case} for number, case in enumerate(cases, 1)]
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cases, ensure_ascii=False, indent=1)
    (folder / "cuts.json").write_text(text, encoding="utf-8")
    (folder / "label.html").write_text(label_page(cases), encoding="utf-8")
    print(f"{len(cases)} cuts in {folder}")


if __name__ == "__main__":
    main()
