#!/usr/bin/env python3
"""Fetch the third-party corpus scripts SOURCES.json lists into tools/corpus/fetched/.

Each entry names a public Postman collection (repository, path, pinned commit, licence) and the
sha256 of one script in it. The script text is not kept in this repository: this downloads the
collection at that commit and writes the script whose hash matches. Run it with `python3 -I`.

    python3 -I tools/corpus/fetch.py [OUTDIR]
"""
import hashlib, json, os, sys, urllib.parse, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "fetched")
os.makedirs(out, exist_ok=True)


def clean(text):
    # The hashed form: surrounding space trimmed, every line ending a "\n".
    return text.strip().replace("\r\n", "\n").replace("\r", "\n").strip()


def script_texts(node, found):
    for ev in node.get("event") or []:
        script = ev.get("script") if isinstance(ev, dict) else None
        ex = script.get("exec") if isinstance(script, dict) else None
        text = "\n".join(x for x in ex if isinstance(x, str)) if isinstance(ex, list) else ex
        if isinstance(text, str):
            found.append(clean(text))
    for item in node.get("item") or []:
        if isinstance(item, dict):
            script_texts(item, found)
    for req in node.get("requests") or []:  # collection format v1
        if isinstance(req, dict):
            for key in ("preRequestScript", "tests"):
                if isinstance(req.get(key), str):
                    found.append(clean(req[key]))


sources = json.load(open(os.path.join(here, "SOURCES.json"), encoding="utf-8"))
cache, written, missing = {}, 0, 0
for e in sources:
    key = (e["repo"], e["commit"], e["path"])
    if key not in cache:
        url = "https://raw.githubusercontent.com/%s/%s/%s" % (e["repo"], e["commit"], urllib.parse.quote(e["path"]))
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                found = []
                script_texts(json.loads(r.read().decode("utf-8")), found)
                cache[key] = {hashlib.sha256(t.encode()).hexdigest(): t for t in found}
        except Exception as err:  # a repository can vanish; the rest still fetch
            print("cannot fetch %s: %s" % (url, err), file=sys.stderr)
            cache[key] = {}
    text = cache[key].get(e["sha256"])
    if text is None:
        missing += 1
        continue
    with open(os.path.join(out, e["file"]), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    written += 1
print("%d scripts written to %s, %d not found" % (written, out, missing))
sys.exit(0 if missing == 0 else 1)
