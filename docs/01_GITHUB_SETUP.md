# 01 · GitHub setup: the shared repository for Fer & Aaradhya

**Goal:** one **private** GitHub repository with a protected `main` branch and two working
branches, `a3-fer` and `a2-aaradhya`. Each of you works on your own branch and merges into
`main` through a **pull request (PR)** that the other person reviews.

```
main  ──●───────────────●─────────────●──────▶   always works; only reviewed code
         \             /             /
a3-fer    ●──●──●──●──●  (A3 smoke)  /           Fer
           \                        /
a2-aaradhya ●──●──●──●──●──●──●────●             Aaradhya
```

Time needed: about 30 min for Fer (steps 1–7) and 15 min for Aaradhya (steps 8–10).

---

## Part 1: Fer (creates the repository)

### Step 1 · Install Git
* **Windows:** download from <https://git-scm.com/download/win> and install with the default options.
  Use "Git Bash" or PowerShell afterwards.
* **macOS:** open Terminal and run `xcode-select --install` (or `brew install git`).
* **Linux:** `sudo apt install git`.

Check it: `git --version` → for example `git version 2.47.x`.

### Step 2 · Tell Git who you are (once per computer)
```bash
git config --global user.name  "Fer <Surname>"
git config --global user.email "the-email-of-your-github-account@example.com"
git config --global init.defaultBranch main
git config --global pull.rebase false        # "git pull" merges, which is simpler for beginners
```

### Step 3 · Log in to GitHub from your computer
The easiest way is the **GitHub CLI**:
* Windows: `winget install --id GitHub.cli` · macOS: `brew install gh` · Linux: <https://cli.github.com>
* Then run `gh auth login` and choose **GitHub.com → HTTPS → Yes (authenticate Git) → Login with a web browser**.
  Copy the code it shows, confirm it in the browser, done.

*(Prefer clicking to typing? Install **GitHub Desktop** (<https://desktop.github.com>). It
covers everything in this guide. Still use the terminal for the Python commands.)*

### Step 4 · Create the empty repository on github.com
1. On <https://github.com>, click **+** (top right) → **New repository**.
2. **Repository name:** `sos-ws26-ex1`
3. **Visibility:** **Private**. Your group's solution must not be public.
4. Do **not** tick "Add a README", ".gitignore" or "license". The skeleton already has them.
5. Click **Create repository**. Keep the page open: it shows the URL
   `https://github.com/<your-username>/sos-ws26-ex1.git`.

### Step 5 · Put the skeleton into the repository
1. Unzip `sos-ws26-ex1.zip` (from Claude) into a folder where you keep course work, e.g.
   `Documents/TU/SOS/sos-ws26-ex1`.
2. Open a terminal **inside that folder** and run:
```bash
git init -b main
git add .
git commit -m "Phase 1+2: project skeleton, report v0.1, shared framework, A3+A2 code"
git remote add origin https://github.com/<your-username>/sos-ws26-ex1.git
git push -u origin main
```
3. Reload the GitHub page. You should see the folders `sos/`, `configs/`, `docs/`, `report/` …
   and the README displayed below them.

> Check before committing: `git status` must **not** list `.venv/` or `__pycache__/`.
> `.gitignore` excludes them. If you created a virtual environment somewhere else, that's fine too.

### Step 6 · Invite Aaradhya
**Settings** (tab of the repository) → **Collaborators** → **Add people** → type her GitHub
username → **Add**. She gets an e-mail invitation and has to accept it (step 8).

### Step 7 · Protect `main` (recommended)
**Settings → Branches → Add branch ruleset** (or "Add rule"), target branch `main`:
* ✅ **Require a pull request before merging** (required approvals: 1)
* ✅ **Block force pushes**

> If GitHub says this needs a paid plan for private repositories, you can either get
> GitHub Pro free through the **GitHub Student Developer Pack** (<https://education.github.com/pack>),
> or simply **agree** on the rule: *nobody pushes directly to `main`*.

Then create your own working branch:
```bash
git switch -c a3-fer
git push -u origin a3-fer
```

---

## Part 2: Aaradhya (joins the repository)

### Step 8 · Accept the invitation
Open the e-mail from GitHub (or <https://github.com/notifications>) → **Accept invitation**.
Do steps 1–3 above on your computer (install Git, configure your name/e-mail, `gh auth login`).

### Step 9 · Clone the repository
```bash
cd <folder where you keep course work>
git clone https://github.com/<fer-username>/sos-ws26-ex1.git
cd sos-ws26-ex1
```

### Step 10 · Create your working branch
```bash
git switch -c a2-aaradhya
git push -u origin a2-aaradhya
```
Continue with `docs/02_PHASE2_MANUAL.md`, Part A (tool setup).

---

## Part 3: Daily workflow (both)

```bash
git switch a2-aaradhya            # or a3-fer: always work on YOUR branch
git pull                          # get your own latest work (e.g. from your other computer)
git merge origin/main             # get what the other person already merged into main
# ... work, run experiments ...
git status                        # what changed?
git add <files>                   # or: git add .   (check git status first!)
git commit -m "A2: smoke checkpoint passed on real data"
git push
```

**Commit often, in small steps**, with messages that say *what* and *why*:
`"A2: tuning grid for ACO rho x beta"` rather than `"update"`.

### Bringing your work into `main`: the pull request
1. Push your branch (`git push`).
2. On GitHub, a yellow bar appears: **Compare & pull request** → base `main` ← compare `a2-aaradhya`.
3. Title, e.g. *"Phase 2 checkpoint A2"*. In the description, paste the content of
   `results/a2_smoke/CHECKPOINT_a2.md` and list anything you changed in shared files.
4. The **other person reviews**: open **Files changed**, read, comment if something is unclear,
   then **Approve** and **Merge pull request**.
5. Afterwards, both of you run `git switch <your-branch> && git pull && git merge origin/main`.

### Who owns which files (avoids merge conflicts)
| Area | Owner | Rule |
|---|---|---|
| `sos/problems/continuous.py`, `sos/algorithms/{pso,ga_real,acor}.py`, `configs/a3_*`, `results/a3_*`, `report/sections/06_results_a3.tex` | Fer | edit freely on `a3-fer` |
| `sos/problems/mkp.py`, `sos/algorithms/{ga_binary,bpso,aco_mkp}.py`, `configs/a2_*`, `data/mkp/`, `results/a2_*`, `report/sections/07_results_a2.tex` | Aaradhya | edit freely on `a2-aaradhya` |
| `sos/core/*`, `sos/analysis/*`, `scripts/*`, `tests/*`, `sos/algorithms/baselines.py`, `report/main.tex` and sections 01–05, 08–09 | **shared** | announce it to the other person first; keep the change small; separate PR |

### If something goes wrong
| Situation | What to do |
|---|---|
| `git push` is rejected ("fetch first") | `git pull`, then `git push` again |
| Merge conflict | Open the file, look for `<<<<<<<` / `=======` / `>>>>>>>`, keep the right lines, delete the markers, then `git add <file>` and `git commit` |
| Committed something by mistake (not pushed yet) | `git reset --soft HEAD~1` (undoes the commit, keeps the changes) |
| Accidentally worked on `main` | `git switch -c my-fix` (takes your changes along), then push and open a PR |
| Totally lost | Don't force-push. Copy your changed files somewhere safe and ask. |

**Never:** `git push --force` on `main`; commit `.venv/`, passwords or API keys; rewrite
results CSVs by hand.
