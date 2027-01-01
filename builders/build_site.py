#!/usr/bin/env python3
"""Writes index.html (the GitHub Pages site) and VOICES.md from the app's own voice lists.

  python builders/build_site.py [espeak-ng checkout]      (default ../espeak-ng)

Run it after the app's lists change. A voice gets a Play button when samples-v1 has its sample
(work/samples-v1, the local copy, is what is looked at).
"""
import html
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
APP = Path(sys.argv[1] if len(sys.argv) > 1 else BASE.parent / "espeak-ng") / "android/assets/piper"
RELEASES = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin/releases/"
REPO = "https://github.com/animeshahilya/sherpa-onnx-respin-syspin"
TITLE = "eSpeak NG Advanced voices"
# phrase in the source or model path -> family; the first match counts
FAMILIES = [("syspin", "SYSPIN"), ("paradee", "Paradee"), ("tiny-voca", "tiny-voca"), ("tiny-urdu", "tiny-voca"),
            ("tiny-vanya", "tiny-voca"), ("clarvia", "tiny-voca"), ("kokoro-turbo", "Kokoro"), ("kitten", "Kitten"), ("pocket", "Pocket"), ("vekol", "Vekol"),
            ("rasa", "Rasa")]


def family(v):
    text = (v.get("source", "") + " " + " ".join(v["files"])).lower().replace("_", "-")
    return next((name for word, name in FAMILIES if word in text), "Piper")


def title(v):
    name = v["name"].replace("_", " ")
    for word in ("tiny voca", "kitten", "kokoro", "pocket", "paradee"):  # the family is said beside the name
        name = name.removeprefix(word + " ")
    m = re.fullmatch(r"(?:(.*) )?([fm])(\d*)", name)  # "story f" -> "Story, woman"
    if m:
        name = ", ".join(x for x in (m[1], ("woman" if m[2] == "f" else "man") + (" " + str(int(m[3])) if m[3] else "")) if x)
    return name[:1].upper() + name[1:]


def main():
    voices = {}
    for name in ("extra_voices.json", "pocket_voices.json"):
        voices.update(json.loads((APP / name).read_text(encoding="utf-8")))
    kept = json.loads((APP / "kept_voices.json").read_text(encoding="utf-8"))
    order = {k: i for keys in kept.values() for i, k in enumerate(keys)}
    samples = {p.stem for p in (BASE / "work/samples-v1").glob("*.mp3")}
    langs = {}
    for key, v in voices.items():
        langs.setdefault(v["language"]["name_english"], []).append((order.get(key, 999), key, v))
    esc = html.escape
    page, md = [], []
    for lang in sorted(langs):
        rows = sorted(langs[lang], key=lambda r: r[:2])
        native = rows[0][2]["language"]["name_native"]
        head = lang if native == lang else f"{lang} ({native})"
        page.append(f'<section><h2>{esc(head)}</h2>\n<ul>')
        md.append(f"\n## {head}\n\n| Voice | Family | Made by | Licence |\n|---|---|---|---|")
        for _, key, v in rows:
            name, fam, where = title(v), family(v), v["language"].get("country_english", "")
            size = sum(f["size_bytes"] for f in {**v["files"], **v.get("extra_files", {})}.values()) / 1e6
            source, licence = v.get("source", ""), v.get("license", "")
            play = f'<button type="button" data-s="{esc(key)}">Play {esc(name)}, {esc(fam)}</button>' if key in samples else ""
            links = ", ".join(f'<a href="{esc(v["base_url"] + p)}">{esc(p.split("/")[-1])}</a>' for p in v["files"])
            page.append(f'<li><h3>{esc(name)}</h3> {play}<p>{esc(fam)}, {esc(where)}, {size:.0f} MB. {esc(source)}. '
                        f'Licence: {esc(licence)}.</p><details><summary>Files of {esc(name)}, {esc(fam)}</summary><p>{links}</p></details></li>')
            md.append(f"| {name}{', ' + where if where else ''} | {fam} | {source} | {licence} |".replace("\n", " "))
        page.append("</ul></section>")
    intro = f"{len(voices)} offline voices in {len(langs)} languages, for the eSpeak NG Advanced Android app and NVDA add-on."
    (BASE / "VOICES.md").write_text(f"# All voices\n\n{intro} Made by `builders/build_site.py`; do not edit.\n" + "\n".join(md) + "\n",
                                    encoding="utf-8", newline="\n")
    (BASE / "index.html").write_text(PAGE.replace("@TITLE@", TITLE).replace("@INTRO@", intro).replace("@REPO@", REPO)
                                     .replace("@RELEASES@", RELEASES).replace("@VOICES@", "\n".join(page)), encoding="utf-8", newline="\n")
    print(intro, len(samples & set(voices)), "with a sample")


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<meta name="description" content="@INTRO@">
<style>
:root { color-scheme: light dark; }
body { font: 1rem/1.5 system-ui, sans-serif; max-width: 50rem; margin: 0 auto; padding: 1rem; }
ul { list-style: none; padding: 0; }
li { border-top: 1px solid GrayText; padding: .75rem 0; overflow-wrap: anywhere; }
h3 { display: inline; margin-right: .75rem; }
p { margin: .25rem 0; }
button, input { font: inherit; padding: .5rem .75rem; min-height: 2.75rem; }
input { width: 100%; box-sizing: border-box; }
summary { padding: .5rem 0; }
</style>
</head>
<body>
<header>
<h1>@TITLE@</h1>
<p>@INTRO@ They speak on the device, without the internet.</p>
<p><a href="https://github.com/animeshahilya/espeak-ng/releases/latest">Get the app and the NVDA add-on</a>, which download these voices for you.
<a href="@REPO@">How the voices are made</a>.</p>
<p><a href="@RELEASES@tag/v1.0.0">The original full-size SYSPIN voices for sherpa-onnx</a>.</p>
</header>
<main>
<p><label for="q">Search by language or voice</label><input id="q" type="search" autocomplete="off"></p>
<p id="count" role="status"></p>
@VOICES@
</main>
<audio id="player"></audio>
<script>
const player = document.getElementById("player"), status = document.getElementById("count");
let current = null;
const label = (b, on) => { b.textContent = b.textContent.replace(/^(Play|Stop)/, on ? "Stop" : "Play"); };
const stop = () => { if (current) label(current, false); current = null; player.pause(); };
player.addEventListener("ended", stop);
document.querySelector("main").addEventListener("click", e => {
  const b = e.target.closest("button[data-s]");
  if (!b) return;
  const same = b === current;
  stop();
  if (same) return;
  current = b;
  label(b, true);
  player.src = "@RELEASES@download/samples-v1/" + b.dataset.s + ".mp3";
  player.play().catch(() => { if (current === b) { stop(); status.textContent = "The sample could not be played."; } });
});
document.getElementById("q").addEventListener("input", e => {
  const q = e.target.value.trim().toLowerCase();
  let n = 0;
  for (const s of document.querySelectorAll("section")) {
    const all = s.querySelector("h2").textContent.toLowerCase().includes(q);
    let any = false;
    for (const li of s.querySelectorAll("li")) {
      li.hidden = !(all || li.querySelector("h3").textContent.toLowerCase().includes(q) || li.querySelector("p").textContent.toLowerCase().includes(q));
      if (!li.hidden) { any = true; n++; }
    }
    s.hidden = !any;
  }
  status.textContent = q ? n + (n === 1 ? " voice" : " voices") : "";
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
