import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib
import os  # Added for folder creation

print("Data processing start ho raha hai, kripya wait karein...")

# 1. Load Data
matches = pd.read_csv('data/matches.csv')
deliveries = pd.read_csv('data/deliveries.csv')

# 2. Filter match data (Completed matches only)
matches = matches[matches['match_result'] == 'completed']

# 3. Deliveries data processing
deliveries.rename(columns={'match_no': 'match_id'}, inplace=True)
second_innings = deliveries[deliveries['innings'] == 2].copy()

# Total runs per ball
second_innings['runs_of_bat'] = second_innings['runs_of_bat'].fillna(0)
second_innings['extras'] = second_innings['extras'].fillna(0)
second_innings['total_runs_this_ball'] = second_innings['runs_of_bat'] + second_innings['extras']

# Cumulative score & Wickets
second_innings['current_score'] = second_innings.groupby('match_id')['total_runs_this_ball'].cumsum()
second_innings['player_dismissed'] = second_innings['player_dismissed'].apply(lambda x: 0 if pd.isna(x) else 1)
second_innings['wickets_fallen'] = second_innings.groupby('match_id')['player_dismissed'].cumsum()

# 4. Merge Data (FIX: Removed 'venue' from matches to avoid KeyError, since it's already in deliveries)
match_info = matches[['match_id', 'first_ings_score', 'match_winner']]
df = second_innings.merge(match_info, on='match_id')

# 5. Features Banana
df['target'] = df['first_ings_score'] + 1
df['runs_left'] = df['target'] - df['current_score']

# Overs ko properly balls me convert karna
df['overs_completed'] = df['over'].apply(lambda x: int(x) + (x - int(x))*10/6 ) 
df['balls_left'] = 120 - (df['overs_completed'] * 6).astype(int)
df['balls_left'] = df['balls_left'].apply(lambda x: x if x > 0 else 1) 
df['wickets_left'] = 10 - df['wickets_fallen']

# Run Rates
df['crr'] = (df['current_score'] * 6) / (120 - df['balls_left'])
df['rrr'] = (df['runs_left'] * 6) / df['balls_left']

# Target Variable: 1 if batting team won, 0 if lost
df['result'] = df.apply(lambda row: 1 if row['batting_team'] == row['match_winner'] else 0, axis=1)

# FIX: Added .copy() to solve SettingWithCopyWarning
final_df = df[['batting_team', 'bowling_team', 'venue', 'runs_left', 'balls_left', 'wickets_left', 'target', 'crr', 'rrr', 'result']].copy()
final_df.dropna(inplace=True)

# 6. Train Test Split
X = final_df.drop('result', axis=1)
y = final_df['result']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. ML Pipeline
trf = ColumnTransformer([
    ('trf', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'), 
     ['batting_team', 'bowling_team', 'venue'])
], remainder='passthrough')

pipe = Pipeline(steps=[
    ('step1', trf),
    ('step2', LogisticRegression(solver='liblinear'))
])

# 8. Train and Save Model
pipe.fit(X_train, y_train)

# FIX: Check if folder exists, if not, create it
os.makedirs('models', exist_ok=True) 

joblib.dump(pipe, 'models/ipl_model.pkl')
print("✅ Model training complete! 'models/ipl_model.pkl' successfully generated.")