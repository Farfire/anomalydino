# Teammate onboarding rules

**Goal:** a new agent on another person's computer must follow this repo's rules without Fabian's private global rules.

**Test:** a fresh Claude Sonnet session, project settings only, was opened on a clean clone and asked in read-only mode how it would add an experiment as Timothée.

| Point | Before | After |
|---|---|---|
| `HISTORY.md` | required by the rules but missing | present |
| Git identity | unsure, the rules only described Fabian's | own name, email and account |
| GPU compute | sent to Fabian's DGX account | own access, for example Google Colab |
| Dataset | missing, no instructions for a teammate | official download, then the integrity check |
| Branch | asked whether pushing to `main` was allowed | `main`, pull with rebase first, never force-push |
| Next experiment ID | EXP-020 | EXP-020, checked again after pulling |

**Limits:** the test ran on Fabian's Mac with their global rules blocked in the second run, not on Timothée's computer. It checked the agent's stated plan, not a real push.

**Still needed:** Timothée must be added as a GitHub collaborator before they can push.

## Follow-up, same day

- **One log:** `EXPERIMENTS.md` was renamed to `HISTORY.md`, and the short `HISTORY.md` created earlier was merged into it.
- **Pull requests:** `main` is protected on GitHub. Teammates push branches and open pull requests; Fabian must approve before a merge. Repository admins (only Fabian) can still push directly. This replaces the "`main`, pull with rebase first" row above for teammates.
