# Submission Checklist — Post-Backprop Challenge

Deadline: **2026-07-05 18:30 UTC**. Account: **alexyy**. Cash is contingent and
effectively unwinnable (see NOTES.md); this is a **kudos / top-valid-attempt** entry.
You must **click Submit**, not just save — unsubmitted Writeups are auto-disqualified.

---

## 0. Prerequisite — accept the rules (one-time)
1. Open https://www.kaggle.com/competitions/the-post-backprop-challenge-zero-gradient-learning-for-efficiency/rules
2. Click **"I Understand and Accept"** (this flips `userHasEntered` to true; until then
   you cannot create a Writeup or submit).

## 1. Push the public GitHub repo
Stage the files OUTSIDE the kaggle monorepo (avoids a nested git repo):
```bash
DEST=~/post-backprop-zero-gradient
mkdir -p "$DEST"
cd /Users/yliu9097/2026/project/kaggle/post-backprop
cp -R src README.md LICENSE requirements.txt writeup notebook assets "$DEST"/
cd "$DEST"
rm -rf src/__pycache__
printf '__pycache__/\n*.pyc\n.ipynb_checkpoints/\n' > .gitignore
git init -b main
git add .
git commit -m "Zero-gradient Forward-Forward 4.5B LM — post-backprop challenge"
gh repo create post-backprop-zero-gradient --public --source=. --push
# copy the resulting URL -> used in the Writeup "Public Project Link"
```

## 2. Publish the Notebook on Kaggle (PUBLIC)
1. Kaggle → **Create → Notebook → File → Upload** → `notebook/post_backprop.ipynb`.
2. Settings: **Accelerator = GPU T4 x1**, **Internet = ON** (needed for RedPajama + HF
   eval sets). Persistence not required.
3. **Run All.** It defaults to `PBP_SCALE=4b`. Confirm: Cell 3 prints
   `Scale = PASS (>= 4,000,000,000)`, Cell 4 prints `LOCALITY AUDIT PASS`, Cell 5 prints
   the wall-clock < 180 min and the VRAM reduction, Cell 6 prints the four benchmark
   scores. (If it OOMs, the dry-run will have already fixed config — re-pull the notebook.)
4. **Save Version → Save & Run All (Commit)**, then set the notebook to **Public**.
5. Copy the notebook URL.

## 3. Create the Writeup
1. Competition page → **Writeups → New Writeup**.
2. **Track:** select **"Zero-Gradient Main Track"** (required to be eligible).
3. Title: `Locally-Trained Language Models Without Backpropagation`
   Subtitle: `Closed-form local weight updates; 88.6% VRAM reduction profiled at 4B on a T4`
4. Body: paste the full contents of `writeup/writeup.md` (it's Kaggle-markdown ready;
   LaTeX underscores already escaped). After the real T4 run, update the **Results**
   table (Section 8) with the actual WikiText/HellaSwag/PIQA/MT-Bench numbers.

## 4. Media Gallery (cover image required)
Attach from `assets/`:
- **Cover image:** `architecture.png`
- `memory_vs_size.png`  (the 88.6% VRAM-reduction chart — our headline)
- `loss_curve.png`      (regenerated from the real run if available)

## 5. Attach links in the Writeup
- **Project Files / Notebook:** the public Kaggle notebook URL from Step 2.
- **Public Project Link:** the GitHub URL from Step 1.
- **Video (optional, lean=skip):** the rubric scores 0 points for the video — it is only
  a tie-breaker. Skip unless you want one; a 3-min screen-share of Cell 4 (the optimizer
  + locality audit) would suffice.

## 6. SUBMIT
Click **Submit** (top-right of the Writeup). Verify it shows as **Submitted**, not Draft.

## 7. After submitting
- `git commit` the final state in the kaggle monorepo (`git add post-backprop` only).
- Note the submission in NOTES.md.
