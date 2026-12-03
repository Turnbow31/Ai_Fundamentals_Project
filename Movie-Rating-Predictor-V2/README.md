# Movie Rating Predictor V2

## Run the live demo
From this folder, create a virtual environment (`python -m venv .venv`). Activate with `source .venv/bin/activate.fish` on fish, `source .venv/bin/activate` on bash, or `.venv\Scripts\Activate.ps1` on Windows PowerShell. Run `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`. Open the local URL printed in the terminal. Start before presenting: the model trains once per Streamlit process and is cached, not retrained on every prediction. No online API is required after installation.

Choose an independent example in Individual prediction, click Predict rating, then use Batch CSV with the independent sample selected. Evaluation shows the actual held-out results. To regenerate CSV evidence, run `python movie_predictor_v2.py`. V1 is retained unchanged; V2 imports its model factory. Use V2 for the final evaluation.

## Testing
Success criterion: absolute error at most 1 rating point. Fixed 80/20 split (seed 310), 6,100 training and 1,525 test movies. The 40 additional movies excluded from the V1 dataset are also tested; they may have been used in earlier project milestones, so are not claimed to be entirely new to the team. No test records are used to fit V2. Mean-rating baseline uses training mean only. Results are historical IMDb scores, not current live ratings. Challenge categories overlap. CSV inputs require year,runtime,genre,director,star,writer,rating,country; name and score optional. Blank inputs are imputed; invalid numeric values rejected. Training title/year matching is a warning, not a comprehensive leakage detector.

See results/evaluation_summary.csv and results/challenge_summary.csv for actual metrics. Dataset: https://www.kaggle.com/datasets/danielgrijalvas/movies

The evaluation backend was run in the build environment; Streamlit was unavailable there, so browser behavior must be verified locally before presenting. No presentation materials included.
