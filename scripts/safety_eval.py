"""Score the PPE safety check against the hand count of every worker in 4 test panoramas.

usage (from backend/):  python scripts/safety_eval.py [--pipeline detector|vlm] [--judge MODEL] [--out DIR]
                                                     [--only 20241014/room02] [--master [--spot-check 1.0]]

--master runs the cloud second opinion (services/safety_master.py, model SAFETY_MASTER_MODEL) through the
gateway; it needs PORTKEY_API_KEY and sends person crops out of the network. --spot-check is the share of
compliant people it checks anyway (default SAFETY_MASTER_SPOT_CHECK; 1.0 = everyone, to measure the master).

Needs the panoramas in frontend-next/public/Images/panoramas, Ollama, and (detector pipeline) the
vision worker. Ground truth: tests/data/safety_handcount.json (41 workers, 3 PPE violations).

Per worker it reports whether a finding matched them, whether that finding covers the whole body
(not just legs), and what the check concluded; per finding with no worker it reports a false person.
Writes a contact sheet of every person finding to --out so the result can be checked by eye.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app.services import safety_check as sc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PANOS = os.path.join(ROOT, "frontend-next", "public", "Images", "panoramas")
GT = os.path.join(ROOT, "backend", "tests", "data", "safety_handcount.json")


def _lat_span(outline):
    lats = [p[1] for p in outline]
    return max(lats), min(lats)


def match(findings, workers):
    """Greedy one-to-one match of person findings to workers, closest first."""
    pairs = []
    for i, f in enumerate(findings):
        for j, w in enumerate(workers):
            h = w["top_lat"] - w["bottom_lat"]
            d = sc.angdist((f.lon, f.lat), (w["lon"], w["lat"]))
            if d < max(3.0, 0.6 * h):
                pairs.append((d, i, j))
    used_f, used_w, m = set(), set(), {}
    for d, i, j in sorted(pairs):
        if i in used_f or j in used_w:
            continue
        used_f.add(i)
        used_w.add(j)
        m[j] = i
    return m


def truth_status(w):
    if "no" in (w["hard_hat"], w["vest"]):
        return "violation"
    if "?" in (w["hard_hat"], w["vest"]):
        return "unclear"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="detector")
    ap.add_argument("--judge", default="")
    ap.add_argument("--out", default="safety_eval_out")
    ap.add_argument("--only", default="")
    ap.add_argument("--master", action="store_true", help="cloud second opinion on (sends crops to the gateway)")
    ap.add_argument("--spot-check", type=float, default=None, help="share of compliant people the master checks")
    a = ap.parse_args()
    if a.judge:
        os.environ["SAFETY_JUDGE_MODEL"] = a.judge
        os.environ["SAFETY_CHECK_MODEL"] = a.judge
    from app.config import get_settings
    if a.master:
        os.environ["SAFETY_MASTER_ENABLED"] = "true"
        if a.spot_check is not None:
            os.environ["SAFETY_MASTER_SPOT_CHECK"] = str(a.spot_check)
        if not os.environ.get("PORTKEY_API_KEY") and sys.platform == "win32":
            try:  # set as a user variable after this terminal was opened
                import winreg
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                    os.environ["PORTKEY_API_KEY"] = winreg.QueryValueEx(k, "PORTKEY_API_KEY")[0]
            except OSError:
                pass
    get_settings.cache_clear()
    master = None
    if a.master:
        from app.services import safety_master
        master = safety_master.from_settings()
        if master is None:
            sys.exit("--master: PORTKEY_API_KEY is not set")
    verdicts: dict[str, int] = {}
    os.makedirs(a.out, exist_ok=True)
    gt = json.load(open(GT, encoding="utf-8"))["panoramas"]
    rules = sc.Rules()
    tot = {k: 0 for k in ("workers", "found", "partial", "false", "dup", "viol", "caught", "viol_unc", "viol_missed",
                          "ok", "ok_flagged", "ok_unc", "ok_nj", "seconds", "findings")}
    lines = []
    for name, entry in gt.items():
        if a.only and name != a.only:
            continue
        pano = sc.load_panorama(open(os.path.join(PANOS, name + ".jpg"), "rb").read())
        dbg: list = []
        t = time.time()
        if a.pipeline == "detector":
            from app.services import safety_detect as sd
            res = sd.run_check(pano, rules, debug=dbg, master=master)
        else:
            res = sc.run_check(pano, rules)
        secs = time.time() - t
        people = [f for f in res.findings if f.kind == "person" and f.status != "dismissed_by_ai"]
        workers = entry["workers"]
        m = match(people, workers)
        rev = {i: j for j, i in m.items()}
        lines.append(f"\n== {name} ({entry['title']}): {len(workers)} workers, {len(people)} person findings, "
                     f"{secs:.0f} s, views not checked {len(res.views_unchecked)}")
        for j, w in enumerate(workers):
            ts = truth_status(w)
            tot["workers"] += 1
            tot["viol" if ts == "violation" else "ok" if ts == "ok" else "workers"] += 1 if ts != "unclear" else 0
            if j not in m:
                lines.append(f"  MISSED  worker {j + 1:2d} ({w['note'] or '-'}) hat {w['hard_hat']} vest {w['vest']}")
                if ts == "violation":
                    tot["viol_missed"] += 1
                continue
            f = people[m[j]]
            tot["found"] += 1
            top, bottom = _lat_span(f.outline)
            gh = w["top_lat"] - w["bottom_lat"]
            partial = (top - bottom) < 0.6 * gh or top < w["top_lat"] - 0.3 * gh
            tot["partial"] += partial
            if ts == "violation":
                if f.status == "suspected":
                    tot["caught"] += 1
                elif f.status in ("uncertain", "not_judgeable"):
                    tot["viol_unc"] += 1
                else:
                    tot["viol_missed"] += 1
            elif ts == "ok":
                if f.status == "suspected":
                    tot["ok_flagged"] += 1
                elif f.status == "uncertain":
                    tot["ok_unc"] += 1
                elif f.status == "not_judgeable":
                    tot["ok_nj"] += 1
            flag = "PARTIAL " if partial else ""
            so = f.second_opinion
            if so:
                verdicts[so["verdict"]] = verdicts.get(so["verdict"], 0) + 1
            master_note = (f" [master: {so['verdict']}, local said {so['local']['status']}]" if so else "")
            lines.append(f"  {flag}{'found':7s} worker {j + 1:2d} ({w['note'] or '-'}) truth hat {w['hard_hat']} vest "
                         f"{w['vest']} -> {f.status} (hat {f.hard_hat}, vest {f.vest}){master_note} {f.reason or ''}")
        for i, f in enumerate(people):
            if i in rev:
                continue
            near = min(workers, key=lambda w: sc.angdist((f.lon, f.lat), (w["lon"], w["lat"])))
            dist = sc.angdist((f.lon, f.lat), (near["lon"], near["lat"]))
            kind = "dup" if dist < 1.2 * (near["top_lat"] - near["bottom_lat"]) else "false"
            tot[kind] += 1
            lines.append(f"  EXTRA ({kind}) at ({f.lon:.1f}, {f.lat:.1f}) {f.size_deg:.1f}° -> {f.status} {f.reason or ''}")
        for dd in dbg:
            if "dropped" in dd:
                near = min(workers, key=lambda w: sc.angdist((dd["lon"], dd["lat"]), (w["lon"], w["lat"])))
                lines.append(f"  dropped ({dd['dropped']}) at ({dd['lon']:.1f}, {dd['lat']:.1f}) {dd['height']:.1f}°"
                             f" nearest worker {workers.index(near) + 1}"
                             + (f", same as finding at {dd['of']}" if "of" in dd else ""))
        tot["seconds"] += secs
        tot["findings"] += len(people)
        sheet(name, dbg, people, workers, m, a.out)
    lines.append(
        f"\nTOTAL: workers {tot['workers']}, found {tot['found']} (partial body {tot['partial']}), "
        f"extra: duplicates {tot['dup']}, not a worker {tot['false']}\n"
        f"  violations {tot['viol']}: flagged suspected {tot['caught']}, uncertain/not judgeable {tot['viol_unc']}, "
        f"missed or called compliant {tot['viol_missed']}\n"
        f"  compliant workers {tot['ok']}: wrongly suspected {tot['ok_flagged']}, sent to a person as uncertain "
        f"{tot['ok_unc']}, not judgeable {tot['ok_nj']}\n"
        f"  time {tot['seconds']:.0f} s total, {tot['seconds'] / max(1, len(gt) if not a.only else 1):.0f} s per panorama"
        + (f"\n  second opinion ({master.label}): {master.calls} calls; verdicts on matched workers "
           + ", ".join(f"{k} {v}" for k, v in sorted(verdicts.items())) if master else ""))
    print("\n".join(lines))
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    json.dump(tot, open(os.path.join(a.out, "totals.json"), "w"), indent=1)


def sheet(name, dbg, people, workers, m, out):
    """Contact sheet: every person finding with its status, for checking by eye."""
    rows = [d for d in dbg if "_person" in d]
    if not rows:
        return
    tile, per = 240, 8
    font = ImageFont.truetype("arial.ttf", 14) if os.name == "nt" else ImageFont.load_default()
    rev = {i: j for j, i in m.items()}
    n = len(rows)
    H = ((n + per - 1) // per) * (tile + 60) + 10
    img = Image.new("RGB", (per * (tile + 10) + 10, H), "white")
    d = ImageDraw.Draw(img)
    for k, r in enumerate(rows):
        p = r["_person"]
        if p.head_jpeg:
            with open(os.path.join(out, f"{name.replace('/', '_')}_head_{k + 1}.jpg"), "wb") as fh:
                fh.write(p.head_jpeg)
        c = p.focus.copy()
        ImageDraw.Draw(c).rectangle(p.box, outline=(255, 0, 0), width=3)
        for x, y, s in p.keypoints[:7]:
            if s >= 0.4:
                ImageDraw.Draw(c).ellipse([x - 4, y - 4, x + 4, y + 4], fill=(0, 255, 255))
        c.thumbnail((tile, tile))
        col, row = k % per, k // per
        x, y = 10 + col * (tile + 10), 10 + row * (tile + 60)
        img.paste(c, (x, y))
        fi = next((i for i, f in enumerate(people) if abs(f.lon - r["lon"]) < 1e-6 and abs(f.lat - r["lat"]) < 1e-6), None)
        who = f"w{rev[fi] + 1}" if fi in rev else "EXTRA"
        color = {"suspected": "red", "uncertain": "darkorange", "not_judgeable": "gray"}.get(r["status"], "green")
        d.text((x, y + tile + 2), f"{who} {r['status']} {r['height']:.0f}°", fill=color, font=font)
        d.text((x, y + tile + 20), f"hat {r['hard_hat']} vest {r['vest']}", fill=color, font=font)
        d.text((x, y + tile + 38), f"head {'Y' if r['head'] else 'n'} torso {'Y' if r['torso'] else 'n'}", fill="black", font=font)
    img.save(os.path.join(out, name.replace("/", "_") + "_sheet.jpg"), quality=85)


if __name__ == "__main__":
    main()
