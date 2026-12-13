# Publishing this repo

## 1. Repo name & visibility

**Name:** `perennial` (the repository is `TanayMjoshi/perennial`; its first
name, `Bulletproof-training-on-ephemeral-GPUs`, redirects to it).

**Visibility: Public.** The whole point is discoverability — recruiters check
GitHub, and Pages only serves the interactive page from a public repo (free
tier). Make it private only if you want to polish before anyone sees it.

## 2. Create the repo and push

```bash
cd "path/to/this/folder"

git init
git add .
git commit -m "Resumable, idempotent training on ephemeral GPUs"
git branch -M main

# create an empty repo named perennial on github.com first, then:
git remote add origin https://github.com/<your-username>/perennial.git
git push -u origin main
```

## 3. Turn on GitHub Pages (for the interactive walkthrough)

1. Repo → **Settings** → **Pages**
2. **Source:** Deploy from a branch
3. **Branch:** `main`, **Folder:** `/docs`
4. Save. In ~1 minute your page is live at:
   `https://<your-username>.github.io/perennial/`
5. Put that URL in the README (replace the placeholder) and in your article CTAs.

## 4. Make it work for you

- **Pin the repo** on your GitHub profile (Profile → Customize your pins).
- Add a one-line **repo description** + the Pages URL in the repo's "About".
- Add **topics**: `machine-learning`, `pytorch`, `mlops`, `checkpointing`,
  `reproducibility`, `colab`.
- Link the Pages URL from your LinkedIn **Featured** section and the article.

## 5. A note on the `content/` folder

`content/` holds the article and its versions for each platform. The posting
plans and the recruiter playbook are private: they are listed in `.gitignore`
and are not part of the public repository.

## Heads-up on the original draft

`bulletproof-training-on-ephemeral-gpus.md` in the repo root is your original
draft. The polished version lives in `content/article-canonical.md`. Delete the
root draft (or move it into `content/`) before committing if you don't want both.
