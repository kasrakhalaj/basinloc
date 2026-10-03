# Recoverable historical research material

The working tree no longer repeats six complete source snapshots and thousands of
historical records. These archives preserve the exact bytes and original paths;
they are not rewritten results. Each adjacent manifest gives the archive SHA256
and every member's SHA256. Both archives were extracted and every restored member
verified on 3 October 2026 before their loose originals were retired.

| Archive | Contents | Files |
|---|---|---:|
| `corrections-2026-09-07.zip` | Entire historical corrections tree: executed source snapshots, raw scenes, summaries, verification and historical manuscripts | 1,457 |
| `legacy-paper1.zip` | Retired `Paper1/`, its original ZIP, and an obsolete LaTeX log | 117 |

The small correction overview and verification script remain under
`audits/2026-09-07/corrections/`. Their original input paths are restored by:

```powershell
python experiments/research_archive.py verify archives/corrections-2026-09-07.zip
python experiments/research_archive.py restore archives/corrections-2026-09-07.zip --destination .
```

Prefer restoring into a separate directory when browsing history:

```powershell
python experiments/research_archive.py restore archives/legacy-paper1.zip --destination tmp/legacy_review
```

Restoration checks all paths and refuses to overwrite different existing bytes.
Do not edit historical snapshots, or substitute a base commit for an executed dirty
snapshot. Hashes alone are not a replacement for the archived source files.

These compact archives remain in the repository for portable recovery. They are
ready to move to a release asset or preservation service later, but have not been
uploaded. Do not remove them until a durable download URL, checksum and tested
restore path replace them here. This cleanup does not rewrite Git history.

Before cleanup, a separate complete workspace checkpoint (including ignored
results) and Git bundle were also verified at
`E:/basinloc-archives/checkpoint-2026-10-02/`. That local safety copy is not required
to restore either portable archive above. Retired loose originals are recoverable
under `E:/basinloc-archives/retired-2026-10-03/`.
