import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("YF Recommendation System")
st.write("IMDB MOVIES")

df = pd.read_csv("Top_10000_Movies.csv", engine='python', on_bad_lines='skip')

# 1. Clean the genre column to ensure it handles missing values safely
df['genre'] = df['genre'].fillna('').astype(str)
type_movie = st.selectbox("Select type of movie",
                          ['Science Fiction', 'Horror', 'Comedy', 'Action', 'Romance', 'Adventure'])

# 2. Use .str.contains() instead of == to find the genre anywhere in the text
if type_movie:
    result = df.loc[df['genre'].str.contains(type_movie, case=False, na=False)]
    display_cols = ['original_title', 'popularity', 'vote_average', 'genre']
    st.table(result[display_cols].head(10)) # Added .head(10) to keep the table clean

st.title("Popular movies")

# Create the binary target variable
# Create the binary target variable
df['classb'] = ((df['popularity'].fillna(0) > 7) & (df['vote_count'].fillna(0) > 7)).astype(int)

# FIX: Fill missing NaN values with 0 so the model can train without crashing
x = df[['popularity', 'vote_average', 'vote_count']].fillna(0)
y = df['classb']


# Train the model
model = LogisticRegression()
model.fit(x, y)

# FIX 3: Store predictions back into the dataframe
df['prediction'] = model.predict(x)

# Filter the dataframe to only show movies where the model predicted 1 (Popular)
popular_predictions = df.loc[df['prediction'] == 1]

# Display the results or show an error
if not popular_predictions.empty:
    # FIX 2: Changed 'name' to 'original_title' to match your dataset schema
    st.table(popular_predictions[['original_title', 'popularity', 'vote_count']].head(10))
else:
    st.error("No result :(")
