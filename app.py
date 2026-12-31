import streamlit as st 
import pandas as pd 
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier 
# Page title 
st.title("Countries Interactive Dashboard") 
# 1. Load your second dataset directly
df = pd.read_csv('enriched_countries.csv')

df = df.dropna(subset=['continent'])  # the model cannot learn from a blank continent

#Sidebar filters
st.sidebar.header("Filter Data")

continents = st.sidebar.multiselect(
    "Select Continent(s):",
    options=df['continent'].unique(),
    default=df['continent'].unique()
)
filtered_df = df[df['continent'].isin(continents)]

#Filter countries
st.subheader("Filtered Countries Data")
st.dataframe(filtered_df)

#Interactive Plotly Charts
st.subheader("Interactive Charts")

fig1 = px.scatter(filtered_df, x='population', y='densityPopulation',log_x=True, log_y=True,  color='continent', title="Scatter Plot")
st.plotly_chart(fig1)

fig2 = px.bar(filtered_df, x='continent', y='population', title="Bar Chart by Continent")
st.plotly_chart(fig2)

fig3 = px.box(filtered_df, x='continent', y='densityPopulation',log_y=True, title="Distribution Box Plot")
st.plotly_chart(fig3)

#Feature Importance Chart
st.subheader("Baseline ML Model: Feature Importance")

features = ['densityPopulation', 'populationShare', 'borderNum', 'languageNum', 'populationVsAvg', 'area.kilometers']

#no blanks and no Antarctica
model_df = df[features + ['continent']].dropna()
model_df = model_df[model_df['continent'] != 'Antarctica']

X = model_df[features]
y = model_df['continent']

parts = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = parts[0]   # clues to learn from
X_test = parts[1]    # clues for the test
y_train = parts[2]   # answers to learn from
y_test = parts[3]    # answers for the test

# create the model
model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

# test it on the hidden countries
accuracy = model.score(X_test, y_test)
st.write("Model accuracy:", round(accuracy, 2))

# score if we always guess the most common continent
simple_guess = y.value_counts(normalize=True).max()
st.write("Simple guess accuracy:", round(simple_guess, 2))

importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
})

fig_ml = px.bar(importance_df, x='Feature', y='Importance', title="Feature Importance")
st.plotly_chart(fig_ml)

st.subheader("Main Findings")

st.write("1. The model is a little better than simple guessing (see the two accuracy numbers).")

corr = df["borderNum"].corr(df["languageNum"])
st.write("2. Correlation between number of neighbours and number of languages:", round(corr, 2))

mean_density = df["densityPopulation"].mean()
median_density = df["densityPopulation"].median()
st.write("3. Mean people per km²:", round(mean_density, 1))
st.write("Median people per km²:", round(median_density, 1))