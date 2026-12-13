# AI use log

Record of AI assistance for the academic AI-use disclosure. One entry per step or change.
Tool: Claude (Anthropic), model Claude Opus 5.5, via Claude Code.

| Date | Step | What the AI generated or changed | Reviewed by student |
|---|---|---|---|
| 2026-12-13 | Planning | Read the project brief and proposal; asked hardware questions; recommended training on the RTX 2060 PC under WSL2 with Colab as backup; proposed repo layout and stack (changes: pydantic, JSONL log, faiss-cpu, Jinja2 frontend); proposed a four-way split (train/val/calib/test) and noted that k-means anchors do not apply to anchor-free YOLO. | |
| 2026-12-13 | Step 1 | Generated the repository skeleton: `pyproject.toml` (core deps + optional extras), `.gitignore`, `configs/base.yaml`, `src/plastisight/{config,seeds,device,runlog}.py`, stage package placeholders, `scripts/check_env.py`, unit tests (config, seeds, device, run log, repo hygiene), `README.md`, `docs/setup.md`, `docs/decisions.md` (D001-D010) and this log. | |
| 2026-12-13 | Step 1 follow-up | Switched the PC plan from WSL2 to native Windows 10 at the student's request: rewrote the Windows section of `docs/setup.md` (PowerShell steps), updated README quick start, added `num_workers: 2` to `configs/base.yaml`, added `.gitattributes`, added decision D011, and added tests for Windows safety (script main guards, Windows-style path overrides). | |
