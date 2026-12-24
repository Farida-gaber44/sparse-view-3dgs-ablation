# Paper

**Title:** An Ablation Study of 3D Point Initialization, Camera Poses, and Pose Refinement in Sparse-View Gaussian Splatting

`main.tex` uses the plain IEEE journal class (`IEEEtran.cls`, two columns, no journal name or logo). Style rules from the
IEEE Access author template (April 2024) are applied: abstract 150-250 words without abbreviations, keywords in
alphabetical order, abbreviations defined at first use in the text, "Fig." and Roman-numbered tables, italic *et al.*

**Build:** Overleaf (pdfLaTeX + BibTeX), or locally `tectonic -X compile main.tex` (local preview uses a substitute font).
To submit to IEEE Access later, only the title block changes (their class: ieeeaccess.ieee.org).

| Path | Contents |
|---|---|
| `main.tex` | The paper. Red `[...]` text = placeholders still to fill (authors, affiliation, funding, AI-use disclosure, data link). Biographies are added only if the journal asks after acceptance |
| `references.bib` | 29 references, all cited; arXiv entries checked against their arXiv pages (rechecked 22 Dec 2026) |
| `generated/` | Tables and figure PDFs written by `scripts/paper_stats.py`. Do not edit by hand: rerun the script |
| `figures/` | Render comparisons (garden, bonsai; 3 views) |

Every number in the tables comes from `results/all_runs.csv` through `paper_stats.py`. Numbers typed in the text must match them.
