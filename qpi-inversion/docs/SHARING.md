# Sharing the dashboard online (Streamlit Community Cloud)

The online copy reads a small snapshot in `share/` (committed), because `runs/` and `data/`
are large and git-ignored. Locally the dashboard still uses the full `runs/` and `data/`.

## Update the snapshot (every time you want the professor to see new results)
```bash
python -m dashboard.export_share          # rebuilds share/ (~75 MB, 20 samples per split, no DEMO runs)
QPI_SHARE=1 streamlit run dashboard/app.py   # optional: preview exactly what the web copy shows
git add share && git commit -m "qpi-inversion: update dashboard snapshot" && git push
```
The web app redeploys by itself after the push.

## First-time deploy (once, in the browser)
1. Go to https://share.streamlit.io and sign in with GitHub.
2. *Create app* → *Deploy a public app from GitHub* (it stays private, see step 4):
   repository `yash-s-chavan/Lab`, branch `main`,
   main file path `qpi-inversion/dashboard/app.py`.
3. *Advanced settings* → Python 3.11 → *Deploy*. Dependencies come from
   `dashboard/requirements.txt` (no torch needed).
4. The GitHub repo is private, so the app is private. Open the app → *Share* →
   invite your professor's email. They open the link and sign in with that email
   (Google or GitHub). To make it open to anyone with the link, toggle it public in
   the same dialog.
