# Private review upload guidelines

1. Read README, SOURCE_RECOVERY and verification/GAPS.md. Use a private repository
   for the professor's first review. Publication and licensing are separate decisions.
2. Extract the verified ZIP into a new folder; do not initialize Git in original runs.
3. Inspect `verification/GITHUB_SIZE_REPORT.json`. GitHub blocks normal Git files
   larger than 100 MiB. Do not blindly commit the large ZIP or checkpoint files.
   Use Git LFS or an access-controlled data artifact as appropriate; verify that
   the professor can retrieve the actual scene bytes, not just LFS pointer text.
4. The `.gitattributes` file disables newline conversion so recorded source-data
   hashes survive Git checkout. The manifest should be verified after retrieval.
5. Once you choose a private repository, initialize locally and stage the intended
   folder, review `git diff --cached --stat`, then commit and push to that selected
   repository. These are user-run publication steps, not run by the packager:

```bash
git init
git branch -M main
git add README.md GITHUB_UPLOAD.md MANIFEST.csv .gitattributes .gitignore data generator lanefilm configs tools verification
git diff --cached --stat
git commit -m "Add LaneDiff-Synth and recovered LaneFiLM first review release"
# Set the actual private repository URL you have chosen before pushing.
```

If the size report requires LFS/artifact storage, configure it before `git add`
and adapt the handoff accordingly. Do not make private paths public by accident;
original records intentionally retain provenance paths for the private review.
No open-source license is assigned by this tool. Preserve and review original
license notices and authorship before any public release.

Official references checked 24 November 2026:
https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage
