# -*- coding: utf-8 -*-
"""
Build the submission LaTeX files for the Review-2 round of

    "The core of goal-based rankings in football championships"
    Ausloos, Cerqueti, Ficcadenti, Mattera

WHY THIS SCRIPT EXISTS
----------------------
The journal's submission system accepts a single PDF. We need that PDF to
contain both the marked-up manuscript (so the editor can see what changed
since Review 1) and the clean manuscript with all changes accepted.

Rather than keeping two manuscripts in step by hand, we keep exactly one
source file -- revised_clean_18082026.tex, the marked-up manuscript -- and
generate everything else from it. Run this script after any edit to that
file and the clean version, and the combined submission document, follow
automatically.

WHAT IT READS
-------------
    Submission Review2/Overleaf_Upload/revised_clean_18082026.tex

WHAT IT WRITES (same folder)
----------------------------
    body_tracked_18082026.tex    manuscript body, markup left in place
    body_accepted_18082026.tex   manuscript body, markup accepted
    revised_accepted_18082026.tex   standalone clean manuscript
    main_combined_18082026.tex      the file to compile for submission

The source file is never modified.

HOW "ACCEPTING" WORKS
---------------------
The manuscript marks revisions with two macros defined in its preamble:

    \\revadd{X}   text added in this round   (typeset in red)
    \\revdel{X}   text deleted in this round (typeset struck out, in blue)

Accepting the changes therefore means: keep the contents of every \\revadd,
and drop every \\revdel together with its contents. The script does this
with brace-balanced matching rather than a naive regular expression, so
that nested braces inside an argument -- \\cite{...}, \\ref{...}, inline
maths -- are handled correctly.

Markup that sits on a commented-out line is left exactly as it is. Those
lines are earlier drafting that the authors chose to keep in the source;
they produce no output either way, and rewriting them would only make the
file diff noisier.

USAGE
-----
    python Code/build_submission_versions_030926.py

Add --check to verify that the generated files are up to date without
writing anything (exit status 1 if they are stale).
"""

import argparse
import os
import re
import sys

BS = chr(92)  # a single backslash, spelled out to keep the regexes readable

# Resolve paths relative to this file, so the script runs from anywhere.
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
TEX_DIR = os.path.join(PROJECT_ROOT, "Submission Review2", "Overleaf_Upload")

SOURCE = "revised_clean_18082026.tex"
BODY_TRACKED = "body_tracked_18082026.tex"
BODY_ACCEPTED = "body_accepted_18082026.tex"
STANDALONE_ACCEPTED = "revised_accepted_18082026.tex"
COMBINED = "main_combined_18082026.tex"

GENERATED_BANNER = (
    "%% ---------------------------------------------------------------\n"
    "%% GENERATED FILE -- do not edit by hand.\n"
    "%% Produced by Code/build_submission_versions_030926.py from\n"
    "%% {source}.  Edit that file instead, then re-run the script.\n"
    "%% ---------------------------------------------------------------\n"
)


# ---------------------------------------------------------------------------
# Locating the revision markup
# ---------------------------------------------------------------------------

def find_markup_sites(text):
    """Return every \\revadd/\\revdel occurrence, with its argument.

    Each site is a dict with the macro name, the span it occupies in the
    source, its argument, and whether it sits on a commented-out line. The
    closing brace is found by counting brace depth, so an argument that
    itself contains braces is matched correctly.
    """
    sites = []
    for match in re.finditer(r"\\rev(add|del)\{", text):
        open_brace = match.end() - 1
        depth = 0
        pos = open_brace
        while pos < len(text):
            char = text[pos]
            if char == BS:            # an escaped character: skip both of them
                pos += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            pos += 1
        else:
            raise ValueError(
                f"Unbalanced braces after {BS}rev{match.group(1)} at offset {match.start()}"
            )

        line_start = text.rfind("\n", 0, match.start()) + 1
        before = text[line_start:match.start()].replace(BS + "%", "")

        sites.append({
            "kind": match.group(1),
            "start": match.start(),
            "end": pos,                      # index of the closing brace
            "arg": text[open_brace + 1:pos],
            "line": text.count("\n", 0, match.start()) + 1,
            "commented": "%" in before,
        })
    return sites


def accept_changes(text):
    """Return the text with all revision markup accepted.

    \\revadd{X} collapses to X; \\revdel{X} disappears entirely. Surrounding
    whitespace is left untouched -- LaTeX collapses runs of spaces and blank
    lines anyway, and leaving it alone keeps the diff against the source
    honest.
    """
    sites = [s for s in find_markup_sites(text) if not s["commented"]]

    # Rewrite from the end backwards so that earlier offsets stay valid.
    out = text
    for site in reversed(sites):
        replacement = site["arg"] if site["kind"] == "add" else ""
        out = out[:site["start"]] + replacement + out[site["end"] + 1:]
    return out, sites


# ---------------------------------------------------------------------------
# Splitting the manuscript into preamble and body
# ---------------------------------------------------------------------------

def split_document(text):
    """Split a standalone .tex into (preamble, body).

    The preamble stops *before* \\begin{document}; the body is everything
    between \\begin{document} and \\end{document}. The two wrapper documents
    below emit \\begin{document} themselves, which lets the combined file
    slot its own setup code in between.
    """
    marker = BS + "begin{document}"
    begin = text.index(marker)
    end = text.rindex(BS + "end{document}")
    return text[:begin], text[begin + len(marker):end]


def guard_bibliography(body):
    """Wrap the \\bibliography call so it can be suppressed on a second pass.

    BibTeX refuses to process two \\bibliography commands in one document
    ("Illegal, another \\bibdata command"). The combined file includes a
    manuscript body twice, so the second inclusion defines \\SkipBibliography
    and the reference list is typeset only once, in Part 1. Citations in
    Part 2 resolve against that same list.
    """
    pattern = re.compile(
        r"(\\bibliographystyle\{[^}]*\}\s*\n\s*\\bibliography\{[^}]*\})"
    )
    if not pattern.search(body):
        raise ValueError("Could not find the \\bibliographystyle/\\bibliography pair")

    def wrap(m):
        return (
            "% Suppressed on the second inclusion in the combined submission\n"
            "% file, so that BibTeX sees only one \\bibliography command.\n"
            + BS + "ifdefined" + BS + "SkipBibliography" + BS + "else\n"
            + m.group(1) + "\n"
            + BS + "fi"
        )

    return pattern.sub(wrap, body, count=1)


# ---------------------------------------------------------------------------
# The generated wrapper documents
# ---------------------------------------------------------------------------

def make_standalone_accepted(preamble):
    """The clean manuscript: same preamble, markup macros made invisible."""
    # Neutralise the two markup macros rather than deleting their definitions,
    # so that any \revadd left in an included table file still compiles.
    neutralised = preamble.replace(
        BS + "newcommand{" + BS + "revadd}[1]{{" + BS + "color{red}#1}}",
        BS + "newcommand{" + BS + "revadd}[1]{#1}      % changes accepted\n"
        + BS + "newcommand{" + BS + "revdel}[1]{}          % changes accepted",
    )
    # Drop the struck-out definition of \revdel; the line above replaces it.
    neutralised = re.sub(
        r"\\DeclareRobustCommand\{\\revdel\}\[1\]\{%.*?\n\}\n",
        "",
        neutralised,
        flags=re.DOTALL,
    )

    return (
        GENERATED_BANNER.format(source=SOURCE)
        + "%%\n"
        + "%% Standalone clean manuscript: every Review-2 change accepted.\n"
        + "%% Compile this on its own for a clean PDF; compile\n"
        + "%% " + COMBINED + " for the single submission PDF.\n"
        + "%%\n"
        + neutralised
        + "\n" + BS + "begin{document}\n"
        + "\n" + BS + "input{" + BODY_ACCEPTED.replace(".tex", "") + "}\n"
        + "\n" + BS + "end{document}\n"
    )


def make_combined(preamble):
    """The single submission document: marked-up part, then clean part."""
    body_tracked = BODY_TRACKED.replace(".tex", "")
    body_accepted = BODY_ACCEPTED.replace(".tex", "")

    return f"""{GENERATED_BANNER.format(source=SOURCE)}%%
%% COMPILE THIS FILE for the journal's submission system, which accepts a
%% single PDF. It produces one document in two parts:
%%
%%   Part 1  the revised manuscript with all changes marked
%%   Part 2  the revised manuscript with all changes accepted
%%
%% Build with:  pdflatex -> bibtex -> pdflatex -> pdflatex
%%
{preamble}
% ---------------------------------------------------------------------------
% Machinery for including the manuscript twice in one document.
% ---------------------------------------------------------------------------
%
% Part 1 ends with the appendix, which switches \\thesection to letters,
% renumbers figures and tables, and makes the table counter reset at every
% section. All of that is global and would otherwise still be in force when
% Part 2 begins. We snapshot the numbering macros here, while they still hold
% their article-class defaults, and restore them between the two parts.
\\makeatletter
\\let\\SavedTheSection\\thesection
\\let\\SavedTheFigure\\thefigure
\\let\\SavedTheTable\\thetable
\\let\\SavedTheEquation\\theequation
\\let\\SavedTheTheorem\\thetheorem
\\newcommand{{\\RestoreNumbering}}{{%
  \\global\\let\\thesection\\SavedTheSection
  \\global\\let\\thefigure\\SavedTheFigure
  \\global\\let\\thetable\\SavedTheTable
  \\global\\let\\theequation\\SavedTheEquation
  \\global\\let\\thetheorem\\SavedTheTheorem
  % Undo the \\numberwithin{{table}}{{section}} applied by Part 1's appendix.
  \\@ifundefined{{@removefromreset}}{{}}{{\\@removefromreset{{table}}{{section}}}}%
}}
\\makeatother

% \\maketitle deliberately disables itself after its first use, and clears
% \\title, \\author and friends while doing so. We therefore save the relevant
% internals before Part 1 and put them back before Part 2, so that the second
% part carries a proper title block too.
\\makeatletter
\\let\\SavedMaketitle\\maketitle
\\let\\SavedAtMaketitle\\@maketitle
\\let\\SavedTitle\\title
\\let\\SavedAuthor\\author
\\let\\SavedDate\\date
\\let\\SavedAnd\\and
\\let\\SavedThanks\\thanks
\\let\\SavedAtTitle\\@title
\\let\\SavedAtAuthor\\@author
\\let\\SavedAtDate\\@date
\\let\\SavedAtThanks\\@thanks
\\newcommand{{\\RestoreTitleBlock}}{{%
  \\global\\let\\maketitle\\SavedMaketitle
  \\global\\let\\@maketitle\\SavedAtMaketitle
  \\global\\let\\title\\SavedTitle
  \\global\\let\\author\\SavedAuthor
  \\global\\let\\date\\SavedDate
  \\global\\let\\and\\SavedAnd
  \\global\\let\\thanks\\SavedThanks
  \\global\\let\\@title\\SavedAtTitle
  \\global\\let\\@author\\SavedAtAuthor
  \\global\\let\\@date\\SavedAtDate
  \\global\\let\\@thanks\\SavedAtThanks
}}
\\makeatother

% A plain divider page introducing each part.
\\newcommand{{\\PartDivider}}[2]{{%
  \\thispagestyle{{empty}}%
  \\null\\vfill
  \\begin{{center}}
    {{\\Large\\bfseries #1}}\\\\[1.2em]
    {{\\large #2}}
  \\end{{center}}
  \\vfill\\null
  \\clearpage
}}

\\begin{{document}}

% Both parts contain the same \\label names. Left alone, the second definition
% of each would win, and Part 1's cross-references would silently point at
% Part 2's figure and table numbers. We therefore give each part its own
% namespace by prefixing every label and every reference to one.
%
% These \\let commands have to run here rather than in the preamble: hyperref
% installs its own \\label at \\begin{{document}}, so capturing it any earlier
% would grab the wrong version and the prefix would be dropped.
%
% \\ltx@label is amsmath's private copy of \\label, and it is what the equation
% environments actually call. Without wrapping it too, every \\label inside a
% displayed equation would slip past unprefixed.
%
% \\eqref is deliberately NOT wrapped: it expands to \\ref internally, so it
% picks up the prefix from the wrapper below. Wrapping it as well would apply
% the prefix twice and produce references like `clean:clean:EL'.
\\makeatletter
\\let\\OriginalLabel\\label
\\let\\OriginalRef\\ref
\\@ifundefined{{ltx@label}}{{}}{{\\global\\let\\OriginalLtxLabel\\ltx@label}}
\\makeatother

% ===========================================================================
% PART 1 -- revised manuscript, changes marked
% ===========================================================================
\\PartDivider{{Part 1 of 2}}{{Revised manuscript with all changes marked.\\\\
Additions are shown in red; deletions are struck through in blue.}}

\\makeatletter
\\renewcommand{{\\label}}[1]{{\\OriginalLabel{{marked:#1}}}}
\\renewcommand{{\\ref}}[1]{{\\OriginalRef{{marked:#1}}}}
\\@ifundefined{{OriginalLtxLabel}}{{}}%
  {{\\renewcommand{{\\ltx@label}}[1]{{\\OriginalLtxLabel{{marked:#1}}}}}}
\\makeatother
\\input{{{body_tracked}}}

\\clearpage

% ===========================================================================
% PART 2 -- revised manuscript, changes accepted
% ===========================================================================
%
% Restore the title block and the article-class numbering, reset the counters
% so that Part 2 reads as a self-contained manuscript, switch to the clean
% namespace, and suppress the second reference list (see guard_bibliography
% in the build script).
\\RestoreTitleBlock
\\RestoreNumbering
\\setcounter{{section}}{{0}}
\\setcounter{{figure}}{{0}}
\\setcounter{{table}}{{0}}
\\setcounter{{equation}}{{0}}
\\setcounter{{theorem}}{{0}}
\\setcounter{{footnote}}{{0}}
\\makeatletter
\\renewcommand{{\\label}}[1]{{\\OriginalLabel{{clean:#1}}}}
\\renewcommand{{\\ref}}[1]{{\\OriginalRef{{clean:#1}}}}
\\@ifundefined{{OriginalLtxLabel}}{{}}%
  {{\\renewcommand{{\\ltx@label}}[1]{{\\OriginalLtxLabel{{clean:#1}}}}}}
\\makeatother
\\def\\SkipBibliography{{}}

\\PartDivider{{Part 2 of 2}}{{Revised manuscript with all changes accepted.\\\\
This is the clean version of the text shown in Part 1.}}

\\input{{{body_accepted}}}

\\end{{document}}
"""


# ---------------------------------------------------------------------------

def build():
    source_path = os.path.join(TEX_DIR, SOURCE)
    if not os.path.exists(source_path):
        sys.exit(f"Source manuscript not found: {source_path}")

    with open(source_path, encoding="utf-8") as fh:
        text = fh.read()

    preamble, body = split_document(text)
    accepted_body, sites = accept_changes(body)

    outputs = {
        BODY_TRACKED: GENERATED_BANNER.format(source=SOURCE) + guard_bibliography(body),
        BODY_ACCEPTED: GENERATED_BANNER.format(source=SOURCE) + guard_bibliography(accepted_body),
        STANDALONE_ACCEPTED: make_standalone_accepted(preamble),
        COMBINED: make_combined(preamble),
    }

    n_add = sum(1 for s in sites if s["kind"] == "add")
    n_del = sum(1 for s in sites if s["kind"] == "del")
    n_skipped = sum(1 for s in find_markup_sites(body) if s["commented"])

    return outputs, n_add, n_del, n_skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="report whether the generated files are stale; write nothing")
    args = parser.parse_args()

    outputs, n_add, n_del, n_skipped = build()

    print(f"Source: {os.path.join(TEX_DIR, SOURCE)}")
    print(f"Accepted {n_add} \\revadd and removed {n_del} \\revdel occurrences.")
    if n_skipped:
        print(f"Left {n_skipped} occurrence(s) untouched on commented-out lines.")
    print()

    stale = False
    for name, content in outputs.items():
        path = os.path.join(TEX_DIR, name)
        existing = None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                existing = fh.read()
        if existing == content:
            print(f"  up to date   {name}")
            continue
        stale = True
        if args.check:
            print(f"  STALE        {name}")
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            print(f"  written      {name}")

    if args.check and stale:
        sys.exit(1)

    if not args.check:
        print()
        print(f"Compile {COMBINED} for the single submission PDF")
        print("(pdflatex -> bibtex -> pdflatex -> pdflatex).")


if __name__ == "__main__":
    main()
