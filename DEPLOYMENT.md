# Deploy the Streamlit demo

This repository contains a Streamlit app, not a static website. GitHub Pages cannot run
`app.py`; use [Streamlit Community Cloud](https://share.streamlit.io/) to deploy it directly
from GitHub and get a public URL.

## Deploy from GitHub

1. Make sure the latest code is pushed to the repository's `main` branch.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize access to this repository.
3. Select **Create app**, then choose:
   - Repository: `Rachi-collab/Graph-guided-reinforcement-learning-for-medical-image-segmentation`
   - Branch: `main`
   - Main file path: `app.py`
4. Select **Deploy**. Streamlit installs the packages from `requirements.txt` and starts the app.
5. When the app is running, copy its `*.streamlit.app` URL into the README's Live Demo section.

The app's default checkpoint, `runs/smoke/best.pt`, is committed to this repository. No
secrets or environment variables are required for the default demo. The app can run inference
on CPU; a GPU is not required.

## Troubleshooting

- **Checkpoint not found:** Confirm `runs/smoke/best.pt` exists in the deployed `main` branch.
- **Dependency installation fails:** Review the app's build logs in Streamlit Community Cloud.
- **App does not start:** Confirm the selected branch is `main` and the main file is `app.py`.

## Data privacy

This is a research prototype, not a medical device. Do not upload identifiable patient images
to a public deployment. Use only de-identified images that you are authorized to share.
