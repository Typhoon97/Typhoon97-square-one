Task 1 - Chess Elo Prediction

This project predicts white_elo and black_elo from chess game data using TfidfVectorizer (1-4 n-grams) on moves_uci along with game metadata and a Ridge(alpha=3.0) regression model.

Files
solution.ipynb - data cleaning, feature engineering, training, and submission code
submission.csv - final predictions for Kaggle
requirements.txt - libraries needed to run the notebook
README.md - basic overview

What the code does
Loads train2.csv and separates white_elo and black_elo as targets
Maps result (1-0 -> 1, 1/2-1/2 -> 0.5, 0-1 -> 0)
One-hot encodes time_control and drops game_id
Converts moves_uci into TF-IDF n-grams (ngram_range=(1, 4), max_features=30000)
Passes the rest of the columns through ColumnTransformer
Fits Ridge(alpha=3.0) and saves the model

Apramey Gupta
260103013
