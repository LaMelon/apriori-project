import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules

#load data
df = pd.read_csv("bread_basket.csv")
df['date_time'] = pd.to_datetime(df['date_time'], format='%d-%m-%Y %H:%M')

df["month"] = df["date_time"].dt.month
df["day"] = df["date_time"].dt.weekday

df["month"].replace([i for i in range(1,13)],
                    ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],inplace=True)
df["day"].replace([i for i in range(7)],
                    ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],inplace=True)

st.title("Market Basket Analysis with Apriori Algorithm")

def get_data(period_day='', weekday_weekend='', month='',day=''):
    data = df.copy()
    filtered = data.loc[
        (data['period_day'].str.contains(period_day)) &
        (data['weekday_weekend'].str.contains(weekday_weekend)) &
        (data['month'].str.contains(month.title())) &
        (data['day'].str.contains(day.title()))
    ]
    return filtered if filtered.shape[0] > 0 else "no result!"

def user_input_features():
    item = st.selectbox("item",["Alfajores", "Art Tray", "Baguette", "Bakewell", "Bare Popcorn", "Basket", 
                "Bread", "Brioche and salami", "Brownie", "Cake", "Caramel bites", "Chicken sand",
                "Chicken Stew", "Chimichurri Oil", "Chocolates", "Christmas common", "Coke", 
                "Coffee", "Coffee granules", "Cookies", "Crisps", "Duck egg", "Dulce de Leche",
                "Drinking chocolate spoons", "Eggs", "Ella's Kitchen Pouches", "Empanadas",
                "Extra Salami or Feta", "Fairy Doors", "Farm House", "Focaccia", "Frittata",
                "Fudge", "Gift voucher", "Gingerbread syrup", "Granola", "Half slice Monster",
                "Hearty & Seasonal", "Honey", "Hot chocolate", "Jam", "Jammie Dodgers",
                "Juice", "Keeping It Local", "Kids biscuit", "Lemon and coconut", "Medialuna",
                "Mighty Protein", "Mineral water", "Muffin", "Muesli", "My-5 Fruit Shoot",
                "Nomad bag", "Olum & polenta", "Panatone", "Pastry", "Pick and Mix Bowls",
                "Pintxos", "Polenta", "Postcard", "Raspberry shortbread sandwich", "Raw bars",
                "Salad", "Sandwich", "Scandinavian", "Scone", "Smoothies", "Soup", "Spread",
                "Tacos/Fajita", "Tartine", "Tea", "The BART", "The Nomad", "Tiffin",
                "Toast", "Truffles", "Tshirt", "Valentine's card", "Vegan Feast", "Vegan mincepie",
                "Victorian Sponge"])
    
    period_day= st.selectbox("Period Day",["Morning","Afternoon","Evening","Night"])
    weekday_weekend= st.selectbox("Weekday/Weekend",["Weekday","Weekend"])
    month = st.select_slider("Month",["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    day = st.select_slider("Day",["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
    
    return item, period_day, weekday_weekend, month, day

item, period_day, weekday_weekend, month, day = user_input_features()
data = get_data(period_day.lower(), weekday_weekend.lower(), month, day)

def encode(x):
    if x <= 0:
        return 0
    elif x >= 1:
        return 1
    
if type(data) !=type ("no result!"):
    item_count = data.groupby(["Transaction","Item"])["Item"].count().reset_index(name="Count")
    item_count_pivot = item_count.pivot_table(index='Transaction', columns='Item', values='Count', aggfunc='sum').fillna(0)
    item_count_pivot = item_count_pivot.map(encode)

    support = 0.01
    frequent_itemsets = apriori(item_count_pivot, min_support=support, use_colnames=True)

    metric ="lift"
    min_threshold = 1

    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
    rules.sort_values('confidence', ascending=False, inplace = True)
    
def parse_list(x):
    x = list(x)
    if len(x) > 0:
        return x[0]
    else:
        return ", ".join(x)

def return_item_df(item_antecedents):
    data = rules[["antecedents", "consequents"]].copy()
    data["antecedents"] = data["antecedents"].apply(parse_list)
    data["consequents"] = data["consequents"].apply(parse_list)
    
    if item_antecedents in data['antecedents'].values:
        return list(data.loc[data['antecedents'] == item_antecedents].iloc[0,:])
    else:
        return None

if type(data) !=type ("no result!"):
    st.markdown("### Hasil Rekomendasi")
    result = return_item_df(item)
    
    if result is not None:
        st.success(f"Jika konsumen membeli **{item}**, maka membeli **{result[1]}** secara bersamaan")
    else:
        st.warning(f"Tidak ada rekomendasi untuk item **{item}** pada periode ini")