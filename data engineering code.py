import pandas as pd
import requests
import sqlite3
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


all_countries = []
api_key = ""    #enter your api key here
headers = {"Authorization": "Bearer " + api_key} #how to get the info used ai for some
URL = "https://api.restcountries.com/countries/v5"
for i in range(3):
    offset = i * 100  # 0, then 100, then 200
    response = requests.get(URL, headers=headers, params={"limit": 100, "offset": offset})
    result = response.json()
    all_countries.extend(result["data"]["objects"])
print("Number of countries extracted:", len(all_countries))

#with open("countries_raw.json", "w") as f:
#    json.dump(all_countries, f)



multiple_languages = []
for country in all_countries:
    if country.get('languages'):  # added this so it doesnt crash at none
        for languagedict in country['languages']:
            for languagekey in languagedict:
                if languagekey == 'name':
                    multiple_languages.append(languagedict[languagekey])
        if len(multiple_languages) >= 3:
            multiple_languages = [multiple_languages[0], multiple_languages[1], multiple_languages[2]]
    country['languages'] = multiple_languages
    multiple_languages = []


print("---------------------------------------------")
df=pd.json_normalize(all_countries)
print(df.shape)
print(df.head())
print(df.info())
print(df.describe())
print("---------------------------------------------")



for country in all_countries:
    languages_list = country.get("languages") or []
    languages = ", ".join(
        lang.get("english_name") or lang.get("name", "")
        for lang in languages_list
        if isinstance(lang, dict)
    )

    currencies_list = country.get("currencies") or []
    currencies = ", ".join(
        currency.get("name", "")
        for currency in currencies_list
        if isinstance(currency, dict) and currency.get("name")
    )



print("---------------------------------------------")
#print(df["languages"].iloc[0])
print(df[["names.common", "languages"]].head())
 
df["names.common"] = df["names.common"].fillna("unkown")
missingP = (df.isnull().sum()/len(df))*100
print("missing percentage is ",missingP)
print("Negative population rows:", len(df[df['population'] < 0]))
print("Negative area rows:", len(df[df['area.kilometers'] < 0]))
df.loc[df["population"]<0,"population"] =np.nan
df.loc[df["area.kilometers"]<0,"area.kilometers"] =np.nan
print("---------------------------------------------")

df = df.drop(108)#dropping isreal
col= ["names.common","languages","currencies","continents","population","borders","area.kilometers",'codes.alpha_3']#"names.common","languages","currencies","continents","population","borders","area.kilometers"
column_names = list(df.columns)
#print(column_names)
df = df.drop_duplicates(subset=['codes.alpha_3']) 
df = df.drop_duplicates(subset=['names.common'])
#df.drop_duplicates()
CountriesDf = df[col]
#print(CountriesDf)#.to_string()
#print(type(CountriesDf)) 
print(df.isnull().sum())
df=df.dropna(thresh = 3)#thresh = 3 if it has atleast 3 non null values it is kept
#df = df.drop_duplicates(subset=["cca3"])
for col in df.columns:
    if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
        df[col] = df[col].astype(str)

print("---------------------------------------------")
print("Number of duplicated rows:") #columns
print(df.duplicated().sum())
df = df.drop_duplicates()
# we used to remove unneccesary or incomplete data that will affect the accuracy of our analasys
q1=df["population"].quantile(0.25)
q3=df["population"].quantile(0.75)
IQR=q3-q1
lower = q1-(1.5*IQR)
upper=q3+(1.5*IQR)
outliers= df[(df["population"]<lower)|( df["population"]>upper)]
print(outliers[["names.common","population"]])
print(df["languages"].keys())
print("---------------------------------------------")
print("---------------------------------------------")
print("Number of duplicated rows:")
print(df.duplicated().sum())
print(df.isnull().sum())
df["names.common"] = df["names.common"].fillna("unkown")
missingP = (df.isnull().sum()/len(df))*100
print(missingP)
print("Negative population rows:", len(df[df['population'] < 0]))
print("Negative area rows:", len(df[df['area.kilometers'] < 0]))
df.loc[df["population"]<0,"population"] =np.nan
df.loc[df["area.kilometers"]<0,"area.kilometers"] =np.nan
print("---------------------------------------------")

#print(df.shape)
#print(df.head())
#print(df.info())
#print(df.describe())

print("q1 do countries with a bigger land are tend to have larger populations or is it a stereotype")
plt.scatter(df["area.kilometers"],df["population"])
plt.title("relationship between area and population")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Area million km^2")
plt.ylabel("Population in millions")
plt.show()
print("this chart shows how populations vary between countries and whether most countries small or large populations")


# q2
print("how is population distributed across countries")
population_data = df["population"].dropna()
population_data = population_data[population_data > 0]

bins = np.logspace(np.log10(population_data.min()), np.log10(population_data.max()), 20)

population_data.plot(kind="hist", bins=bins, figsize=(10, 5), edgecolor="black", grid=True)
plt.xscale("log")
plt.title("Population Distribution Across Countries")
plt.xlabel("Population (Log Scale)")
plt.ylabel("Number of Countries")
plt.show()


#q3 countries per continent
print("how many countries per continent")
df["continents"].value_counts().plot(kind = "bar")
plt.title("number of countries per continent")
plt.xlabel("continent")
plt.ylabel("number of countries")
plt.show()

print("this chart shows the differance in the amount of countries per continent")

#q4
print("Which 10 countries have the largest land areas?")

top10 = df.nlargest(10, "area.kilometers")

top10.plot(kind="bar",x="names.common", y="area.kilometers")

plt.title("Top 10 Countries by Land Area")
plt.xlabel("Country")
plt.ylabel("Area in Square Kilometers")
plt.xticks(rotation=45)
plt.show()

print("This chart identifies the 10 countries with the largest land areas.")

#we searched and by the use of Ai we ended up finding another website which is world bank open data 
print("extractind another data set")
url = "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.CD"

params = {"format": "json","date": "2015:2025","per_page": 20000}

response = requests.get(url, params=params)

print(response.status_code)
data = response.json()
wb = pd.json_normalize(data[1])
print("original data")
print(wb.head())
print(wb.shape)
print(wb.info())
wb = wb[["countryiso3code", "country.value", "date", "value"]].copy()
wb.columns = ["cca3", "country", "year", "gdp_per_capita"]
wb["year"] = wb["year"].astype(int)
wb = wb.drop_duplicates(subset=["cca3", "gdp_per_capita"])
print(wb.head())
wb = wb.dropna(subset=["gdp_per_capita"])
wb = wb.sort_values("year").drop_duplicates(subset="cca3", keep="last")
originaldf = df.copy()
df = df.rename(columns={"codes.cca3": "cca3"})
df = df.merge(wb, left_on="codes.alpha_3", right_on="cca3", how="left")

print(df.head())
print(df.shape)
#q5
Q1 = df["gdp_per_capita"].quantile(0.25)
Q3 = df["gdp_per_capita"].quantile(0.75)
IQR = Q3 - Q1

df_clean = df[
    (df["gdp_per_capita"] >= Q1 - 1.5 * IQR) &
    (df["gdp_per_capita"] <= Q3 + 1.5 * IQR)
]

df_clean.boxplot(column="gdp_per_capita", by="continents", figsize=(10, 6))
plt.title("GDP per Capita Distribution by Continent (outliers removed)")
plt.suptitle("")
plt.xlabel("Continent")
plt.ylabel("GDP per Capita $")
plt.show()

print(" ")
print(" ")
print(" ")
print("merged data")
print(" ")
print(" ")
print(df)
print(" ")
print(" ")
print(" ")
print("world bank data")
print(" ")
print(" ")
print(wb)
print(" ")
#pd.set_option('display.max_columns', None)
#pd.set_option('display.max_rows', None)
print("cleaned rest countries data ")
print(" ")
print(CountriesDf)

#CountriesDf.to_csv("countries_clean2.csv", index=False)
