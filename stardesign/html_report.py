"""Human-readable HTML report, styled with the shared html-kit (light/dark, self-contained).

Written for a bench scientist, not for the code: it leads with what to build and test first,
turns finding codes into plain sentences, and puts the machinery in a glossary and a
collapsed details section. Everything is computed from the report dict; no new numbers.
"""
from __future__ import annotations

import html
import re
import time
from pathlib import Path

from .avidity import optimal_linker_nt
from dataclasses import replace

from .config import Physics
from .evidence import evidence_lines

KIT_DIRS = [Path.home() / ".claude" / "assets" / "html-kit", Path(__file__).parent / "html_kit"]

# finding code -> plain sentence (what to watch out for)
PLAIN = {
    "SPAN_SHORT": "the linker may be too short to reach both binding sites",
    "SPAN_LONG": "the linker is longer than needed, which wastes some of the binding advantage",
    "CROSS_PAIRING": "the two aptamers may stick to each other and fold the wrong way",
    "MODULE_DISRUPTED_FIRST": "the rest of the construct may disturb the fold of the 5' aptamer",
    "MODULE_DISRUPTED_SECOND": "the rest of the construct may disturb the fold of the 3' aptamer",
    "LINKER_STRUCTURED": "the linker may fold back on itself instead of staying flexible",
    "G4_REGISTER_RISK": "G-runs next to the junction could form the wrong G-quadruplex",
    "SELF_COMPLEMENTARY": "the sequence can pair with copies of itself, which hurts synthesis and may form dimers",
    "EXOSITE_UNCERTAIN": "the binding site of one aptamer is not known",
    "EXOSITE_MISMATCH": "both aptamers appear to target the same site",
    "WEAK_MODULE": "one aptamer has a weak reported Kd and the pool has stronger options for that site",
    "NO_PRIOR": "one aptamer has no measured Kd on record",
}
SITE = {"I": "site I, fibrinogen", "II": "site II, heparin", "unknown": "site unknown"}

GLOSSARY = [
    ("Exosite I and II", "The two docking patches on opposite sides of thrombin. Exosite I binds fibrinogen; exosite II binds heparin. "
                         "A bivalent aptamer puts one aptamer on each patch."),
    ("Aptamer part (module)", "One aptamer used as a building block. TBA15 is the classic exosite-I aptamer and TBA29 the classic exosite-II aptamer."),
    ("Linker", "A short stretch of single-stranded DNA joining the two aptamers, e.g. T×17 means 17 thymines."),
    ("Kd", "How tightly an aptamer holds thrombin. Smaller is tighter; 1 nM is ten times tighter than 10 nM."),
    ("Score", "A ranking number, higher is better. It is a prediction index built from the aptamers' reported Kd values, how well "
              "the linker length suits the gap between the sites, and whether the aptamers keep their fold. It is not a Kd."),
    ("Score range", "How far the score could move given that the reported Kd values come from different labs and assays. "
                    "Designs whose ranges overlap cannot be told apart by this analysis."),
    ("G-quadruplex", "The folded shape thrombin aptamers rely on: a stack of G-rich loops held by guanine tetrads. "
                     "The folding software cannot predict it directly, so fold problems are inferred indirectly."),
    ("Epitope inferred", "Which site an aptamer targets was assigned by sequence similarity to TBA15 or TBA29, not by experiment."),
]


def esc(x) -> str:
    return html.escape(str(x))


def plain_text(text: str) -> str:
    """Replace any finding codes left in free text with their plain-language meaning."""
    for code, sentence in sorted(PLAIN.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(code, sentence)
    text = re.sub(r"\b[A-Z]{3,}(?:_[A-Z0-9]+)+\b", "a flagged issue", text)
    return re.sub(r"([\w.#:~-]+)\|([\w.#:~-]+)\|([ACGT]*)", lambda m: _key_text(m.group(0)), text)  # design keys -> words


def _kit() -> tuple[str, str, str]:
    """(css, head_script, toggle_button) from the first html-kit directory that exists."""
    for d in KIT_DIRS:
        if (d / "style.css").exists() and (d / "theme.html").exists():
            css = (d / "style.css").read_text()
            theme = (d / "theme.html").read_text()
            script = re.search(r"<script>.*?</script>", theme, re.S).group(0)
            button = re.search(r"<button.*?</button>", theme, re.S).group(0)
            return css, script, button
    raise FileNotFoundError("html-kit not found in " + ", ".join(map(str, KIT_DIRS)))


def _key_text(key: str) -> str:
    """'TBA29|T.7_40|TTTTT' -> 'TBA29 → T×5 → T.7_40'."""
    first, second, linker = key.split("|")
    return f"{_label(first)} → {_linker(linker)} → {_label(second)}"


def start_here(rows: list[dict], n: int = 3) -> list[dict]:
    """Highest-ranked designs with no warnings and no unmeasured (invented or Kd-less) aptamer."""
    return [r for r in rows if not r["limiting_factors"] and not r.get("cautions")][:n]


def _linker(seq: str) -> str:
    if not seq:
        return "no linker"
    if len(set(seq)) == 1:
        return f"{seq[0]}×{len(seq)}"
    return seq


def _label(mid: str) -> str:
    """Agent-trimmed modules are stored as <parent>~<5'nt>-<3'nt>; show them as a person would say it."""
    m = re.fullmatch(r"(.+)~(\d+)-(\d+)", mid)
    if not m:
        return mid
    parent, k5, k3 = m.group(1), int(m.group(2)), int(m.group(3))
    cut = " and ".join(x for x in (f"{k5} nt off the 5' end" if k5 else "", f"{k3} nt off the 3' end" if k3 else "") if x)
    return f"{parent} trimmed ({cut})"


def _name(row: dict, which: str) -> str:
    site = SITE.get(row.get(f"{which}_exosite", "unknown"), "")
    label = esc(_label(row[which]))
    return f"<code>{label}</code> <small>({esc(site)})</small>" if row.get(f"{which}_exosite") else f"<code>{label}</code>"


def _design(row: dict) -> str:
    return f"{_name(row, 'first')} → <code>{esc(_linker(row['linker']))}</code> → {_name(row, 'second')}"


def _kd(v) -> str:
    return "no Kd on record" if v is None else f"{v:.3g} nM"


def _watch(row: dict) -> str:
    items = [PLAIN[c] for c in row["limiting_factors"] if c in PLAIN]
    for c in row.get("cautions", []):
        if "agent-proposed" in c:
            items.append("one aptamer is a trimmed or invented variant that has never been measured")
        elif "epitope unknown" in c and "bivalency is doubtful" in c:
            items.append("one aptamer looks more like its partner's site than the opposite site, so two-site binding is doubtful")
    items = list(dict.fromkeys(items))
    return (lambda t: t[0].upper() + t[1:] + ".")("; ".join(items)) if items else "Nothing flagged."


def _why(row: dict) -> str:
    parts = []
    if "first_kd_nM" in row:  # reports written before this field existed simply omit it
        parts.append(f"{row['first']} {_kd(row['first_kd_nM'])}, {row['second']} {_kd(row['second_kd_nM'])}.")
    parts.append(f"Linker of {row['linker_len']} nt suits the modelled gap." if row["linker_len"] else "No linker.")
    return " ".join(parts)


def _table(rows: list[dict], show_why: bool = True) -> str:
    head = "<tr><th>#</th><th>Design (5' → 3')</th><th class=num>Length</th><th class=num>Score (range)</th>" \
           + ("<th>What it is based on</th>" if show_why else "") + "<th>Watch out for</th></tr>"
    body = []
    for r in rows:
        lo, hi = r["score_range"]
        body.append(
            f"<tr><td class=num>{r['rank']}</td><td>{_design(r)}</td><td class=num>{r['length']} nt</td>"
            f"<td class=num>{r['score']:.1f} ({lo:.1f} to {hi:.1f})</td>"
            + (f"<td>{esc(_why(r))}</td>" if show_why else "") + f"<td>{esc(_watch(r))}</td></tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


def _sequence_list(rows: list[dict]) -> str:
    return "<dl class=gloss>" + "".join(
        f"<dt>#{r['rank']} {esc(r['first'])} → {esc(_linker(r['linker']))} → {esc(r['second'])}</dt>"
        f"<dd><code style='word-break:break-all'>{esc(r['sequence'])}</code> ({r['length']} nt, written 5' to 3')</dd>" for r in rows) + "</dl>"


def render_html(report: dict, physics: Physics | None = None, benchmark: dict | None = None,
                title: str = "Two-aptamer thrombin designs: what to build and test first") -> str:
    physics = physics or Physics()
    css, script, button = _kit()
    s, rows = report["summary"], report["shortlist"]
    explore = report.get("exploratory_shortlist", [])
    opt = optimal_linker_nt(physics)
    de = report.get("distance_estimate") or {}
    cal = de.get("calibration")
    opt_cal = optimal_linker_nt(replace(physics, exosite_distance_nm=cal["effective_gap_nm"], exosite_distance_max_nm=cal["effective_gap_nm"])) if cal and cal.get("best_length_match") else None
    ladder = sorted({n for n in (opt_cal, 10, opt, min(physics.max_linker_nt, opt + 8)) if n is not None})
    top = start_here(rows)
    models = sorted({m for ms in (s.get('llm_models') or {}).values() for m in ms})

    out = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>{script}"
           f"<title>{esc(title)}</title><style>{css}</style></head><body>{button}",
           f"<h1>{esc(title)}</h1>",
           f"<p class=subtitle>{s['n_scored']} candidate designs scored over {s['rounds_run']} rounds · "
           f"{('language model' + ('s ' if len(models) > 1 else ' ') + ', '.join(models) + ' used for extra proposals and explanations').replace('  ', ' ') if s['llm_used'] else 'no language model used'} · "
           f"{time.strftime('%Y-%m-%d')}</p>",
           "<div class='callout aim'><p><b>What this is.</b> Thrombin has two docking patches on opposite sides, exosite I (fibrinogen) and "
           "exosite II (heparin). An aptamer on each patch, joined by a short DNA linker, should hold thrombin more tightly than either "
           "alone. The agents proposed and ranked such pairs from the aptamers in the data pool. "
           "<b>The shortlist scores are computer predictions.</b></p></div>"]

    # ---- start here
    if top:
        items = "".join(f"<li>{_design(r)}, {r['length']} nt. <small>{esc(_why(r))} {esc(_watch(r)) if _watch(r) != 'Nothing flagged.' else ''}</small></li>" for r in top)
        out.append(f"<h2>Start here</h2><div class='callout key'><p><b>Build and test these first.</b></p><ol>{items}</ol>"
                   "<p>These are the highest-ranked designs that raise no warnings and use only aptamers with a reported Kd, so a failure here would be informative. "
                   "Full sequences are listed under the shortlist.</p></div>")
        out.append("<div class='callout note'><p><b>Test a range of linker lengths, not one.</b> "
                   f"For the top pair, order the same two aptamers with linkers of <b>{', '.join(str(n) for n in ladder)} nt</b>. "
                   f"The model prefers about {opt} nt, but that rests on an assumed {physics.exosite_distance_nm:g} to {physics.exosite_distance_max_nm:g} nm gap between the two sites"
                   + (f"; the shortest length ({opt_cal} nt) is what the distance fitted to the published linker series would give. " if opt_cal and opt_cal != opt else ". "))
        if benchmark:
            a = benchmark["search"]
            out.append(f"On the one published linker series we kept hidden as a check (Hasegawa 2008), the same model preferred {a['agent_best_dT']} nt "
                       f"where the measured best was {a['paper_best_dT']} nt, so one predicted length should not be trusted. ")
        out.append("A short ladder tells you the real optimum.</p></div>")

    # ---- shortlist
    out.append("<h2>Ranked shortlist</h2><p>Both aptamers in each design are matched to different sites by sequence similarity. "
               "Higher score is better; the range in brackets shows how uncertain the score is.</p>")
    out.append(_table(rows))
    if rows:
        out.append("<details><summary>Full sequences (5' to 3')</summary>" + _sequence_list(rows) + "</details>")

    if explore:
        out.append("<h2>Exploratory designs</h2><div class='callout note'><p><b>Use with care.</b> These include an aptamer whose binding site is "
                   "unknown. They rank well because that aptamer has a strong reported Kd, but we do not know that it binds the site opposite its partner. "
                   "Run a competition test against TBA15 and TBA29 before building them.</p></div>")
        out.append(_table(explore, show_why=False))

    # ---- how far apart are the sites
    if de:
        gap_used = de["used_gap_nm"]
        used = f"{gap_used[0]:g} to {gap_used[1]:g} nm" if gap_used[1] > gap_used[0] else f"{gap_used[0]:g} nm"
        out.append("<h2>How far apart are the two sites?</h2>")
        if cal:
            out.append(f"<p>This run used a gap of <b>{used}</b>. "
                       + ("That is the project-supplied exosite-to-exosite distance. " if de["mode"] == "prior" else "That is the distance fitted to the one published linker series, so these designs agree with that paper by construction. ")
                       + f"Tuning the model to the four constructs of Hasegawa 2008 gives an <b>effective bridging distance of about "
                       f"{cal['estimate_range_nm'][0]:g} to {cal['estimate_range_nm'][1]:g} nm</b> (at {cal['at_rise_nm_per_nt']:g} nm per nucleotide of linker): "
                       f"{cal['curve_fit']['gap_nm']:g} nm matches all four measured affinities best, and {cal['best_length_match']['gap_nm']:g} nm is the distance at which "
                       f"the model's preferred linker length equals the paper's best ({cal['best_length_match']['target_dT']} T). "
                       "That is the distance a linker needs to span between the two aptamers' ends, and it is well under the site-to-site distance, "
                       "so the aptamers' ends probably sit closer together than the sites do.</p>")
            rows_ = "".join(f"<tr><td class=num>{esc(r)}</td><td class=num>{v['best_gap_nm']:g} nm</td><td class=num>{v['band_nm'][0]:g} to {v['band_nm'][1]:g} nm</td></tr>" for r, v in cal["by_rise"].items())
            out.append("<table><thead><tr><th class=num>Linker rise (nm per nucleotide)</th><th class=num>Least-squares distance</th><th class=num>About as good a fit</th></tr></thead>"
                       f"<tbody>{rows_}</tbody></table>")
            out.append("<div class='callout note'><p><b>How much to trust this.</b> It rests on four measurements, and the simple chain model cannot reproduce their "
                       "up-and-down trend with linker length. Treat it as an estimate to check, not a measurement. A 3D model of the bound complex would give the real "
                       + ("distance. " if de["mode"] == "calibrated" else "distance, and a run with <code>--calibrated</code> designs with this estimate instead of the 5 to 7 nm prior. "))
            out.append("</p></div>")
        else:
            out.append(f"<p>This run used a gap of <b>{used}</b>. No fit to the published linker series has been made yet "
                       "(<code>uv run python -m stardesign.calibration</code>).</p>")

    # ---- what the agents found
    te = report.get("trim_evidence", {})
    out.append("<h2>What the agents found</h2><ul>")
    if te.get("n_pairs"):
        out.append(f"<li><b>Shortening an aptamer usually costs affinity.</b> Across {te['n_pairs']} measured truncations in the pool, each nucleotide removed "
                   f"raised Kd by about {10 ** te['median_cost_log10_per_nt']:.1f}× (up to {10 ** te['high']:.1f}×). Trimmed variants are therefore treated with caution.</li>")
    top_note = next((r for r in report["rules"] if r.startswith("Prior noise")), None)
    if top_note:
        out.append("<li><b>The top designs cannot be separated by this analysis.</b> Several designs score within the uncertainty of the best one, "
                   "because the reported Kd values come from different labs and assays. Choose among them on the watch-outs and on ease of synthesis.</li>")
    best = rows[0] if rows else None
    site1 = next((best[w] for w in ("first", "second") if best and best.get(f"{w}_exosite") == "I"), None)
    kd1 = next((best[f"{w}_kd_nM"] for w in ("first", "second") if best and best.get(f"{w}_exosite") == "I"), None)
    if site1 and site1 != "TBA15":
        out.append(f"<li><b>The best design does not use the classic TBA15 aptamer.</b> It uses {esc(_label(site1))} for site I"
                   + (f" (reported Kd {kd1:.3g} nM)" if kd1 else "") + ". That advantage comes from a Kd measured in another study, "
                   "so test the single aptamers side by side before trusting it.</li>")
    out.append("</ul>")
    out.append("<details><summary>All rules the agents derived, with numbers</summary><ul>" + "".join(f"<li>{esc(plain_text(r))}</li>" for r in report["rules"]) + "</ul></details>")

    # ---- search trace
    out.append("<h2>How the search went</h2><p>Each round the agents scored new designs, diagnosed the best one, and revised. "
               "They stopped when the best score stopped improving.</p>")
    trs = "".join(
        f"<tr><td class=num>{t['round'] + 1}</td><td class=num>{t['n_scored']}</td><td>{esc(_key_text(t['best_key']))}</td>"
        f"<td>{esc(PLAIN.get(t['limiting_factor'], 'nothing flagged').capitalize())}</td></tr>" for t in report["trace"])
    out.append(f"<table><thead><tr><th class=num>Round</th><th class=num>New designs</th><th>Best so far</th><th>Main thing flagged</th></tr></thead><tbody>{trs}</tbody></table>")
    expl = "".join(f"<li>Round {t['round'] + 1}{(' (written by ' + (t.get('explanation_model') or 'the language model') + '; unverified)') if t.get('explanation_source') == 'llm' else ''}: {esc(plain_text(t['explanation']))}</li>" for t in report["trace"])
    out.append(f"<details><summary>The diagnostic agent's explanation each round</summary><ul>{expl}</ul></details>")

    # ---- 3D
    if report.get("exports", True):
        out.append("<h2>If you model these in 3D</h2><p>Each run folder holds <code>candidates.csv</code> and <code>candidates.fasta</code> (the shortlisted "
                   "designs, ids S01&hellip; and E01&hellip;) and <code>modules.fasta</code> (the single aptamers). Positions are 1-based and written 5' to 3'. "
                   "The csv lists each design's three parts, the G-tract positions (the quadruplex-forming stretches that a 3D tool should be told to keep) and the "
                   "2D structure from the folding software, which cannot contain a quadruplex.</p>"
                   "<div class='callout note'><p><b>The most useful number to send back</b> is the distance between the 3' end of the 5' aptamer and the 5' end of the "
                   "3' aptamer when each is bound to its own exosite on thrombin. That is what the linker has to span. Compare it with the fitted bridging distance "
                   "above and the assumed site-to-site distance; if it is near 2 to 3 nm, short linkers are right, and if it is 5 nm or more, the longer ladder lengths are.</p></div>")

    # ---- controls, references
    if "table_evidence" in report:
        lines = evidence_lines(report["table_evidence"])
        out.append("<h2>Supplementary table evidence</h2><ul>" + "".join(f"<li>{esc(line)}</li>" for line in lines) + "</ul>")
    out.append("<h2>Controls to include</h2><ul>" + "".join(f"<li>{esc(c)}</li>" for c in report["controls"]) + "</ul>")
    refs = [m for m in report.get("literature_multivalent_references", []) if m.get("construct_kd_nM") is not None]
    if refs:
        out.append("<h2>Published multi-aptamer constructs already in the pool</h2><p>For comparison only. Each Kd belongs to the whole construct, "
                   "and the sequence recorded in the pool may be partial.</p><table><thead><tr><th>Name</th><th class=num>Construct Kd</th><th>Source (DOI)</th></tr></thead><tbody>"
                   + "".join(f"<tr><td>{esc(m['name'])}</td><td class=num>{m['construct_kd_nM']:.3g} nM</td><td>{esc(m['source_doi'])}</td></tr>" for m in refs) + "</tbody></table>")

    # ---- limits
    out.append("<h2>What these results can and cannot tell you</h2><div class='callout key'><ul>"
               "<li>The score ranks designs; it does not predict a Kd.</li>"
               "<li>Folding is predicted in 2D only. The software cannot see G-quadruplexes, so a fold warning is an indirect hint, not a proof.</li>"
               "<li>Which site each aptamer binds is inferred from sequence similarity, not measured.</li>"
               f"<li>The linker geometry assumes a {physics.exosite_distance_nm:g}"
               + (f" to {physics.exosite_distance_max_nm:g}" if physics.exosite_distance_max_nm > physics.exosite_distance_nm else "")
               + " nm gap. A linker really spans the distance between the two aptamers' ends, which may be shorter.</li>"
               "<li>Kd values in the pool come from different labs, buffers and assay formats.</li></ul></div>")

    out.append("<h2>Glossary</h2><dl class=gloss>" + "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in GLOSSARY) + "</dl>")
    out.append("<p class=small>Generated by stardesign from the thrombin aptamer pool (data/*.parquet) merged with the AptaGraph cache when present. "
               "Raw numbers: report.json. Styled with the shared html-kit.</p></body></html>")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Re-render report.html from a saved run:  python -m stardesign.html_report runs/<dir>"""
    import argparse
    import json

    from .config import RUNS_DIR

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("run_dir", type=Path)
    a = ap.parse_args(argv)
    bench = sorted(RUNS_DIR.glob("benchmark-*/benchmark.json"))
    page = render_html(json.loads((a.run_dir / "report.json").read_text()),
                       benchmark=json.loads(bench[-1].read_text()) if bench else None)
    (a.run_dir / "report.html").write_text(page)
    print(f"wrote {a.run_dir / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
