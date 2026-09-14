# Source and novelty check, 7 September 2026

## What the available primary sources establish

| Source | Relevance to this project | Consequence for our claims |
|---|---|---|
| [Chu et al., public 2021 preprint](https://arxiv.org/abs/2110.10435v1) | Sparse initialization followed by ML and dictionary updating | Dictionary updating is not our contribution. Our threshold analysis applies to the stated full-vector interpretation of this version. |
| [Chu et al., earlier 2021 preprint](https://arxiv.org/html/2105.15097v1) | Sparse-recovery/Fenton-Wilkinson localization predecessor | The literature already combines these major building blocks. |
| [You et al., PSBDL preprint](https://arxiv.org/html/1911.08021v2) | Joint sparse dictionary learning, propagation uncertainty, nonuniform noise and multiple snapshots | Adding uncertain propagation parameters or dictionary learning alone would not establish novelty. Its observation model and assumptions require careful alignment before numerical comparison. |
| [COCO experimental procedure](https://numbbo.github.io/coco-doc/experimental-setup/) | Explicit evaluation counts, experimental instances and restart accounting | Use hard evaluation allocations and transparent accounting; do not claim equal total work when only one objective's calls are capped. |

The later journal title/DOI is corroborated by an
[author's ORCID record](https://orcid.org/0000-0003-0314-2533):
*RSS-Based Multiple Co-Channel Sources Localization With Unknown Shadow Fading
and Transmitted Power*, DOI 10.1109/TVT.2022.3201447.

## What remains unresolved

The accessible arXiv record lists v1 only. The final journal text and authors'
end-to-end implementation were not obtained in this search. Queries used the
exact title, DOI, author names, GitHub/code and threshold terms. A code-finder
listing offering a request button is not a retrieved implementation. Search
absence does not establish that code or a prior threshold analysis does not exist.
No author was contacted or external message sent.

We cannot currently state that the final journal algorithm has a defect or that
our counterexample is novel. It is an elementary, useful support-retention result
under a specified interpretation. Retaining an accepted incumbent is likewise
standard optimization practice, not a new convergence theorem.

## Appropriate claim for the current phase

An independently testable empirical question is whether dictionary updates help
more than independent sparse-pool restarts under identical ML evaluation caps,
with the extra sparse-stage cost and all failure categories disclosed.
Positive, negative and inconclusive outcomes should all be reported. Results on
this finite benchmark family cannot certify global optimality, field validity,
or superiority to PSBDL or other unimplemented literature methods.

Measured-data validation and final-journal equation comparison are pending.
Neither has been replaced by a synthetic-data claim.

## Two additional sources supplied by the user

See [the detailed reading notes](ADDITIONAL_PAPERS_REVIEW.md). The attached PDF
is Elngar et al.'s 2026 UAV paper, not the final Chu journal article. It cites
Chu as reference 19, but does not supply that article's equations. The final-version
check therefore remains open. Neither additional method was implemented or
compared numerically in this budgeted study.
