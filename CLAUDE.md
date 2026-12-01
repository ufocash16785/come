# CoME (chain of micro expert)

Read `notes/handover.md` before doing anything: start with §13 (how the work
is split between this machine, the user and the 4090 agent, and what is
pending right now), then §0 (one-minute summary) and §9 (what to run next and
how to read the results).

Working rules for this repo:

- This machine only runs unit tests and `--dry-run` (CPU, tiny random model).
  Real runs happen on the 4090 machine; you only see the reports the user
  pastes. Say plainly when something was verified by dry-run only.
- After a code change: `.venv\Scripts\python -m pytest -q tests`, a dry-run of
  the script you touched, commit, `git pull --rebase`, push to
  `ufocash16785/come`, then update `notes/handover.md` (including the test count).
- When the user says "貼進輸入框": paste the message for the 4090 agent into the
  Telegram web input box in the browser and do NOT send it. The user sends it.
- Reply to the user in Traditional Chinese. Code, comments and commit
  messages are in English.
- The data protocol is frozen (`data/manifest.json`). Do not change it
  without asking the user and bumping the spec version.
- Write the decision table for an experiment before it runs, and judge the
  results against that table.
