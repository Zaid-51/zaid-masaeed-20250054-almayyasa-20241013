import pandas as pd
import numpy as np
import plotly.express as px

cleandf = pd.read_csv("countries_clean2.csv")     #r"C:\Users\acer\Downloads\countries_clean2.csv"
print(type(cleandf))

print(cleandf.columns)


# people per square km 
cleandf["densityPopulation"] = cleandf["population"] / cleandf["area.kilometers"].replace(0, np.nan) # 0 becomes nan to not devide by 0

cleandf["populationShare"] = cleandf["population"] / cleandf["population"].sum() * 100 # population share in percent

cleandf["borderNum"] = cleandf["borders"].str.count(",") + 1 #number of bordering countries
cleandf.loc[cleandf["borders"] == "[]", "borderNum"] = 0

cleandf["languageNum"] = cleandf["languages"].str.count(",") + 1 # number of languages
cleandf.loc[cleandf["languages"] == "[]", "languageNum"] = 0

# 5. population compared with the average (2 = twice the average, 0.5 = half)
cleandf["populationVsAvg"] = cleandf["population"] / cleandf["population"].mean()

new_cols = ["densityPopulation", "populationShare", "borderNum",
            "languageNum", "populationVsAvg"]
cleandf = cleandf.round(5)
print(cleandf[["names.common"] + new_cols].head(10))
print(cleandf[new_cols].isnull().sum())
print(cleandf.columns)

cleandf.to_csv("enriched.csv",index = False)
check= pd.read_csv("enriched.csv")
print(check.head())
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

new_cols = ["densityPopulation", "populationShare", "borderNum","languageNum", "populationVsAvg"]
features = new_cols + ["area.kilometers"]

# "['Asia']" becomes "asia"
cleandf["continent"] = cleandf["continents"].str.split("'").str[1]
modeldf = cleandf[features + ["continent"]].dropna()
modeldf = modeldf[modeldf["continent"] != "Antarctica"]
print(modeldf["continent"].value_counts())

X = modeldf[features]      # the clues
y = modeldf["continent"]   # the answers
parts = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = parts[0]
X_test = parts[1]
y_train = parts[2]
y_test = parts[3]
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# test it on the hidden countries
accuracy = model.score(X_test, y_test)
print("Model accuracy:", round(accuracy, 2))

# score if we always guess the most common continent
simple_guess = y.value_counts(normalize=True).max()
print("Simple guess accuracy:", round(simple_guess, 2))
cleandf.to_csv("enriched_countries.csv", index=False)
print("correlation:", cleandf["borderNum"].corr(cleandf["languageNum"]))
print(cleandf[cleandf["borderNum"] == 0]["languageNum"].describe())
print(cleandf[cleandf["borderNum"] >= 4]["languageNum"].describe())
print(cleandf[["populationVsAvg", "populationShare", "densityPopulation"]].describe())
print("Finished with no errors")
