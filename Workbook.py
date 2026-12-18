#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
from pathlib import Path
import pandas as pd
import geopandas as gpd
import requests
import os
import numpy as np


# In[2]:


def clean_api(rows,run):
    if run == 0:
        df = pd.DataFrame(rows[1:], columns=rows[0])
        df["T01001_001N"] = pd.to_numeric(df["T01001_001N"])
        df["NAME"] = df["NAME"].str.split(",", expand=True,n=1)[0]
        name_combo = {"Chugach Census Area":"Valdez-Cordova Census Area", "Copper River Census Area":"Valdez-Cordova Census Area"}
        county_combo = {"066": "063/066", "063": "063/066"}
        df["NAME"] = df["NAME"].replace(name_combo)
        df["county"] = df["county"].replace(county_combo)
        # Marking out rows that include "uncounted" groups which are represented in the dataset as a large negative number
        counts = pd.to_numeric(df["T01001_001N"])
        df["suppressed"] = counts < 0
        df["T01001_001N"] = counts.where(counts >= 0, np.nan)
        # Merging populations for Chugach and Copper River census areas
        keys = ["NAME", "POPGROUP", "POPGROUP_LABEL", "state", "county"]
        merged = df.groupby(keys, as_index=False).agg(
            T01001_001N=("T01001_001N", lambda s: s.sum(min_count=1)),
            suppressed=("suppressed", "any"),
        )
    elif run == 1:
        countytot_df = pd.DataFrame(rows[1:], columns=rows[0])
        countytot_df["P1_001N"] = pd.to_numeric(countytot_df["P1_001N"])
        countytot_df["NAME"] = countytot_df["NAME"].str.split(",", expand=True,n=1)[0]
        name_combo = {"Chugach Census Area":"Valdez-Cordova Census Area", "Copper River Census Area":"Valdez-Cordova Census Area"}
        county_combo = {"066": "063/066", "063": "063/066"}
        countytot_df["NAME"] = countytot_df["NAME"].replace(name_combo)
        countytot_df["county"] = countytot_df["county"].replace(county_combo)
        # Marking out rows that include "uncounted" groups which are represented in the dataset as a large negative number
        counts = pd.to_numeric(countytot_df["P1_001N"])
        countytot_df["suppressed"] = counts < 0
        countytot_df["P1_001N"] = counts.where(counts >= 0, np.nan)
        # Merging populations for Chugach and Copper River census areas
        keys = ["NAME", "state", "county"]
        merged = countytot_df.groupby(keys, as_index=False)["P1_001N"].sum(min_count=0)

    return merged


# In[3]:


def tribe_assign(patients, distribution, tribe_to_lang, anrc, statewide, seed):
    categories = distribution.columns
    rng = np.random.default_rng(seed)
    patients = patients.copy()

    native = patients["RACE"] == "native"

    groups = patients[native].groupby("COUNTY").groups
    for county, idx in sorted(groups.items()):
        if county in distribution.index:
            p = distribution.loc[county, categories].to_numpy(dtype=float)
            
        else:
            p = statewide[categories].to_numpy(dtype=float)
            print(f"Fallback (not in shares): {county}, {len(idx)} patients")
        patients.loc[idx, "affiliation"] = rng.choice(categories, size=len(idx), p=p)
    patients.loc[native, "lang_group"] = patients.loc[native, "affiliation"].map(tribe_to_lang)
    patients.loc[~native, ["affiliation", "lang_group"]] = "not applicable"

    missing = patients.loc[native & patients["lang_group"].isna(), "affiliation"].unique()
    if len(missing) > 0:
        raise ValueError(f"No language group for : {list(missing)}")

    nat_mask = patients["RACE"] == "native"
    nat = patients.loc[nat_mask]

    
    pts = gpd.GeoDataFrame(
        nat,
        geometry=gpd.points_from_xy(nat["LON"], nat["LAT"]),
        crs="EPSG:4269",
    )
    pts = pts.to_crs(anrc.crs)
    joined = gpd.sjoin(pts, anrc[["NAME", "geometry"]], how = "left", predicate="within")
    assert joined.index.is_unique, "A patient matched more than one ANCSA region"
    patients.loc[nat_mask, "ancsa_region"] = joined["NAME"]
    patients.loc[~nat_mask, "ancsa_region"] = "not applicable"
    unmatched = nat_mask & patients["ancsa_region"].isna()
    patients.loc[unmatched, "ancsa_region"] = "no ANCSA region (outside boundaries)"


    return patients


# In[4]:


def add_levels(df):
    nat = df["RACE"] == "native"
    out = df.loc[nat].copy()
    out["an_level"] = np.where(out["lang_group"] == "not Alaska Native",
                               "AIAN, not identified as AN", "Alaska Native")
    out["aian_level"] = "AIAN"
    return out

def entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def compute_metrics(nat, size, seed, thresholds=(11, 20)):
    rows = []
    n = len(nat)
    for level in LEVELS:
        cells = nat.groupby(["COUNTY", level]).size()
        statewide = nat[level].value_counts()
        base = {"size": size, "seed": seed, "level": level}
        rows += [
            {**base, "threshold": None, "metric": "n_categories", "value": len(statewide)},
            {**base, "threshold": None, "metric": "entropy_bits", "value": entropy(statewide)},
        ]
        for k in thresholds:
            small = cells[cells < k]
            rows += [
                {**base, "threshold": k, "metric": "n_cells_suppressed", "value": len(small)},
                {**base, "threshold": k, "metric": "n_people_suppressed", "value": int(small.sum())},
                {**base, "threshold": k, "metric": "pct_people_suppressed", "value": small.sum() / n},
            ]

    # baseline loss (affiliation level, no threshold)
    lg = nat["lang_group"]
    for name, mask in {
        "pct_group_unknown": nat["affiliation"] == "Alaska Native, group unknown",
        "pct_multiple": lg.str.startswith("Multiple"),
        "pct_not_an": lg == "not Alaska Native",
    }.items():
        rows.append({"size": size, "seed": seed, "level": "baseline", "threshold": None,
                     "metric": name, "value": mask.mean()})
    return rows

def mismatch(nat, region_cultures):
    lg = nat["lang_group"]
    single = nat[~lg.isin(["Unknown", "not Alaska Native"])
                 & ~lg.str.startswith("Multiple")
                 & nat["ancsa_region"].isin(region_cultures)]
    match = [g in region_cultures[r] for g, r in zip(single["lang_group"], single["ancsa_region"])]
    return single.assign(match=match).groupby("ancsa_region")["match"].agg(["size", "mean"])


# In[5]:


url = "https://api.census.gov/data/2020/dec/dhc"
params = {"get":"NAME", "for":"county:*", "in": "state:02"}
params["key"] = os.environ["CENSUS_API_KEY"]
r = requests.get(url, params=params)
r.raise_for_status()
rows = r.json()


# In[6]:


popgroup_url = "https://api.census.gov/data/2020/dec/ddhca"

popgroup_params = {"get":"NAME,POPGROUP_LABEL,T01001_001N", "for":"county:*", "in": "state:02", "POPGROUP":"*"}
popgroup_params["key"] = os.environ["CENSUS_API_KEY"]
r = requests.get(popgroup_url, params=popgroup_params)
r.raise_for_status()
popgroup_rows = r.json()


# In[7]:


pop_df = clean_api(popgroup_rows,0)


# In[8]:


countytot_url = "https://api.census.gov/data/2020/dec/dhc"

countytot_params = {"get":"NAME,P1_001N", "for":"county:*", "in": "state:02"}
countytot_params["key"] = os.environ["CENSUS_API_KEY"]
r = requests.get(countytot_url, params=countytot_params)
r.raise_for_status()
countytot_rows = r.json()


# In[9]:


countytot_df = clean_api(countytot_rows,1)


# In[10]:


mask = pop_df["POPGROUP_LABEL"].str.contains("Total population|Alaska Native|American Indian", case=False)
native_groups = pop_df.loc[mask, ["POPGROUP", "POPGROUP_LABEL"]].drop_duplicates().sort_values("POPGROUP")


# # In[11]:


# totals = (pop_df[pop_df["POPGROUP"].isin(native_groups["POPGROUP"])]
#           .pivot(index=["county", "NAME"], columns="POPGROUP_LABEL", values="T01001_001N")
#           .reset_index())

# totals = pd.merge(totals,pop_df[["county","P1_001N"]], on = 'county')

# totals = totals.rename(columns = {"P1_001N":"County_total"})

aian_wide = (pop_df[pop_df["POPGROUP"].isin(native_groups["POPGROUP"])]
             .pivot(index=["county", "NAME"], columns="POPGROUP_LABEL", values="T01001_001N")
             .reset_index())

totals = (countytot_df[["county", "NAME", "P1_001N"]]
          .rename(columns={"P1_001N": "County_total"})
          .merge(aian_wide.drop(columns="NAME"), on="county", how="left")
          .fillna(0))

assert set(aian_wide["county"]) <= set(totals["county"])

# In[12]:





# In[13]:


totals.fillna(0, inplace=True)


# In[14]:


codes = pd.to_numeric(pop_df["POPGROUP"])
akn_popgroups = pop_df.loc[codes.between(1361, 1628), ["POPGROUP", "POPGROUP_LABEL"]].drop_duplicates()
tribes_detailed = (pop_df[pop_df["POPGROUP"].isin(akn_popgroups["POPGROUP"])]
          .pivot(index=["county", "NAME"], columns="POPGROUP_LABEL", values="T01001_001N")
          .reset_index())


# In[15]:


an_alone   = totals["Alaska Native alone"]
ai_alone   = totals["American Indian alone"]
aian_ns    = totals["American Indian and Alaska Native alone, not specified"]   # code 2560

totals["native_pop"]   = an_alone + ai_alone + aian_ns
totals["aian_not_an"]  = ai_alone + aian_ns

tribes_detailed = totals[["county", "NAME", "native_pop", "Alaska Native alone", "aian_not_an"]].merge(
    tribes_detailed, on=["county", "NAME"], how="left")

detailed_cols = akn_popgroups["POPGROUP_LABEL"].unique().tolist()
detailed_cols = [c for c in detailed_cols if c in tribes_detailed.columns]
detail_sum = tribes_detailed[detailed_cols].sum(axis=1)

tribes_detailed["Alaska Native, group unknown"] = tribes_detailed["Alaska Native alone"] - detail_sum
tribes_detailed["AIAN, not identified as AN"]   = tribes_detailed["aian_not_an"]


# In[16]:


group_cols = detailed_cols + ["Alaska Native, group unknown", "AIAN, not identified as AN"]

counts = tribes_detailed[group_cols].fillna(0)
shares = counts.div(tribes_detailed["native_pop"], axis=0)
shares.insert(0, "COUNTY", tribes_detailed["NAME"])
shares = shares.set_index("COUNTY")


# In[17]:


# Counties with no Native population at all -> statewide fallback
statewide = counts.sum() / tribes_detailed["native_pop"].sum()
fallback_counties = shares.index[shares.isna().any(axis=1)].tolist()
shares.loc[fallback_counties, group_cols] = statewide[group_cols].values

# Negative residuals (Census noise) -> clip and renormalize
clipped_counties = shares.index[(shares < 0).any(axis=1)].tolist()
shares = shares.clip(lower=0)
shares = shares.div(shares.sum(axis=1), axis=0)

# Validate
row_sums = shares.sum(axis=1)
bad = row_sums[(row_sums - 1).abs() > 1e-6]
if len(bad) or (shares < 0).any().any() or shares.isna().any().any():
    raise ValueError(f"Bad shares table. Rows not summing to 1: {bad.to_dict()}")

print(f"Fallback counties: {fallback_counties}")
print(f"Clipped counties: {clipped_counties}")


# In[18]:


# tribe_langs = {}
# for i in tribes_detailed.iloc[:,2:-2].columns.to_list():
#     tribe_langs[i] = None
# tribe_langs["Agdaagux Tribe of King Cove alone"] = "Aleut"
# tribe_langs["Ahtna, Inc. Corporation alone"] = "Athabascan"
# tribe_langs["Akiachak Native Community alone"] = "Inupiaq-Yupik"
# tribe_langs["Akiak Native Community alone"] = "Inupiaq-Yupik"
# tribe_langs["Alaskan Athabascan alone"] = "Athabascan"
# tribe_langs["Alatna Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Aleut Corporation alone"] = "Aleut"
# tribe_langs["Aleut alone"] = "Aleut"
# tribe_langs["Algaaciq Native Village (St. Mary's) alone"] = "Inupiaq-Yupik"
# tribe_langs["Allakaket Village alone"] = "Athabascan"
# tribe_langs["Alutiiq Tribe of Old Harbor alone"] = "Inupiaq-Yupik"
# tribe_langs["Alutiiq alone"] = "Inupiaq-Yupik"
# tribe_langs["Anvik Village alone"] = "Athabascan"
# tribe_langs["Arctic Slope Corporation alone"] = "Inupiaq-Yupik"
# tribe_langs["Asa'carsarmiut Tribe alone"] = "Inupiaq-Yupik"
# tribe_langs["Atqasuk Village (Atkasook) alone"] = "Inupiaq-Yupik"
# tribe_langs["Beaver Village alone"] = "Athabascan"
# tribe_langs["Bering Straits Inupiat alone"] = "Inupiaq-Yupik"
# tribe_langs["Bristol Bay alone"] = "Multiple: Athabascan/Inupiaq-Yupik"
# tribe_langs["Calista alone"] = "Multiple: Athabascan/Inupiaq-Yupik"
# tribe_langs["Chugach Corporation alone"] = "Multiple: Eyak/Inupiaq-Yupik/Tlingit"
# tribe_langs["Cook Inlet alone"] = "Multiple: urban (CIRI)"
# tribe_langs["Sealaska Corporation (Southeast Alaska) alone"] = "Multiple: Haida/Tlingit/Tsimshian"
# tribe_langs["Central Council of the Tlingit and Haida Indian Tribes alone"] = "Multiple: Haida/Tlingit"
# tribe_langs["Chevak Native Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Chickaloon Native Village alone"] = "Athabascan"
# tribe_langs["Chignik Bay Tribal Council (Native Village of Chignik) alone"] = "Inupiaq-Yupik"
# tribe_langs["Chignik Lake Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Chilkat Indian Village (Klukwan) alone"] = "Tlingit"
# tribe_langs["Chilkoot Indian Association (Haines) alone"] = "Tlingit"
# tribe_langs["Chinik Eskimo Community (Golovin) alone"] = "Inupiaq-Yupik"
# tribe_langs["Chugach Aleut alone"] = "Inupiaq-Yupik"
# tribe_langs["Circle Native Community alone"] = "Athabascan"
# tribe_langs["Curyung Tribal Council (Native Village of Dillingham) alone"] = "Inupiaq-Yupik"
# tribe_langs["Doyon alone"] = "Multiple: Athabascan/Inupiaq-Yupik"
# tribe_langs["Eklutna Native Village alone"] = "Athabascan"
# tribe_langs["Emmonak Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Eskimo alone"] = "Inupiaq-Yupik"
# tribe_langs["Galena Village (Louden Village) alone"] = "Athabascan"
# tribe_langs["Haida alone"] = "Haida"
# tribe_langs["Holy Cross Tribe alone"] = "Multiple: Athabascan/Inupiaq-Yupik"
# tribe_langs["Hoonah Indian Association alone"] = "Tlingit"
# tribe_langs["Hughes Village alone"] = "Athabascan"
# tribe_langs["Huslia Village alone"] = "Athabascan"
# tribe_langs["Hydaburg Cooperative Association alone"] = "Haida"
# tribe_langs["Inuit alone"] = "Inupiaq-Yupik"
# tribe_langs["Inupiat (Inupiaq) alone"] = "Inupiaq-Yupik"
# tribe_langs["Iqugmuit Traditional Council alone"] = "Inupiaq-Yupik"
# tribe_langs["Kaktovik Village (Barter Island) alone"] = "Inupiaq-Yupik"
# tribe_langs["Kasigluk Traditional Elders Council alone"] = "Inupiaq-Yupik"
# tribe_langs["Kenaitze Indian Tribe alone"] = "Athabascan"
# tribe_langs["Ketchikan Indian Corporation alone"] = "Tlingit"
# tribe_langs["King Island Native Community alone"] = "Inupiaq-Yupik"
# tribe_langs["Knik Tribe alone"] = "Athabascan"
# tribe_langs["Kodiak alone"] = "Inupiaq-Yupik"
# tribe_langs["Kokhanok Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Koniag Aleut alone"] = "Inupiaq-Yupik"
# tribe_langs["Koyukuk Native Village alone"] = "Athabascan"
# tribe_langs["Levelock Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Manokotak Village alone"] = "Inupiaq-Yupik"
# tribe_langs["McGrath Native Village alone"] = "Athabascan"
# tribe_langs["Mentasta Traditional Council alone"] = "Athabascan"
# tribe_langs["Metlakatla Indian Community, Annette Island Reserve alone"] = "Tsimshian"
# tribe_langs["Naknek Native Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Nana Inupiat alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Afognak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Akutan alone"] = "Aleut"
# tribe_langs["Native Village of Aleknagik alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Ambler alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Barrow Inupiat Traditional Government alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Brevig Mission alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Buckland alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Chanega (Chenega) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Chuathbaluk alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Council alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Deering alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Diomede (Inalik) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Eek alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Ekwok alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Elim alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Eyak (Cordova) alone"] = "Multiple: Aleut/Athabascan/Eyak/Tlingit"
# tribe_langs["Native Village of Fort Yukon alone"] = "Athabascan"
# tribe_langs["Native Village of Gambell alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Goodnews Bay alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Hooper Bay (Naparyarmiut) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kiana alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kipnuk alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kivalina alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kobuk alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kongiganak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kotzebue alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Koyuk alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kwigillingok alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Kwinhagak (Quinhagak) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Larsen Bay alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Marshall (Fortuna Ledge) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Mary's Igloo alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Mekoryuk alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Minto alone"] = "Athabascan"
# tribe_langs["Native Village of Nanwalek (English Bay) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Napakiak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Napaskiak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Nightmute alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Noatak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Nuiqsut (aka Nooiksut) alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Nunam Iqua alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Nunapitchuk alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Ouzinkie alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Point Hope alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Point Lay alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Port Graham alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Port Heiden alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Port Lions alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Ruby alone"] = "Athabascan"
# tribe_langs["Native Village of Saint Michael alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Savoonga alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Scammon Bay alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Selawik alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Shaktoolik alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Shishmaref alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Shungnak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Stevens alone"] = "Athabascan"
# tribe_langs["Native Village of Tanacross alone"] = "Athabascan"
# tribe_langs["Native Village of Tanana alone"] = "Athabascan"
# tribe_langs["Native Village of Teller alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Tetlin alone"] = "Athabascan"
# tribe_langs["Native Village of Tuntutuliak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Tununak alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Tyonek alone"] = "Athabascan"
# tribe_langs["Native Village of Unalakleet alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of Unga alone"] = "Aleut"
# tribe_langs["Native Village of Wales alone"] = "Inupiaq-Yupik"
# tribe_langs["Native Village of White Mountain alone"] = "Inupiaq-Yupik"
# tribe_langs["Nenana Native Association alone"] = "Athabascan"
# tribe_langs["New Koliganek Village Council alone"] = "Inupiaq-Yupik"
# tribe_langs["New Stuyahok Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Newhalen Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Nikolai Village alone"] = "Athabascan"
# tribe_langs["Ninilchik Village alone"] = "Athabascan"
# tribe_langs["Nome Eskimo Community alone"] = "Inupiaq-Yupik"
# tribe_langs["Nondalton Village alone"] = "Athabascan"
# tribe_langs["Noorvik Native Community alone"] = "Inupiaq-Yupik"
# tribe_langs["Northway Village alone"] = "Athabascan"
# tribe_langs["Nulato Village alone"] = "Athabascan"
# tribe_langs["Nunakauyarmiut Tribe (Toksook Bay) alone"] = "Inupiaq-Yupik"
# tribe_langs["Organized Village of Grayling (Holikachuk) alone"] = "Athabascan"
# tribe_langs["Organized Village of Kake alone"] = "Tlingit"
# tribe_langs["Organized Village of Kwethluk alone"] = "Inupiaq-Yupik"
# tribe_langs["Organized Village of Saxman alone"] = "Tlingit"
# tribe_langs["Orutsararmiut Traditional Native Council alone"] = "Inupiaq-Yupik"
# tribe_langs["Oscarville Traditional Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Pilot Station Traditional Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Pitka's Point Traditional Council alone"] = "Inupiaq-Yupik"
# tribe_langs["Qagan Tayagungin Tribe of Sand Point Village alone"] = "Aleut"
# tribe_langs["Qawalangin Tribe of Unalaska alone"] = "Aleut"
# tribe_langs["Saint George Island alone"] = "Aleut"
# tribe_langs["Saint Paul Island alone"] = "Aleut"
# tribe_langs["Seldovia Village Tribe alone"] = "Multiple: Aleut/Athabascan/Inupiaq-Yupik"
# tribe_langs["Shageluk Native Village alone"] = "Athabascan"
# tribe_langs["Siberian Yupik alone"] = "Inupiaq-Yupik"
# tribe_langs["Sitka Tribe of Alaska alone"] = "Tlingit"
# tribe_langs["South Naknek Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Stebbins Community Association alone"] = "Inupiaq-Yupik"
# tribe_langs["Sun'aq Tribe of Kodiak alone"] = "Inupiaq-Yupik"
# tribe_langs["Tanana Chiefs alone"] = "Athabascan"
# tribe_langs["Tangirnaq Native Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Tlingit alone"] = "Tlingit"
# tribe_langs["Traditional Village of Togiak alone"] = "Inupiaq-Yupik"
# tribe_langs["Tsimshian alone"] = "Tsimshian"
# tribe_langs["Tuluksak Native Community alone"] = "Inupiaq-Yupik"
# tribe_langs["Twin Hills Village alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Alakanuk alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Anaktuvuk Pass alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Aniak alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Atmautluak alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Bill Moore's Slough alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Chefornak alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Kalskag alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Kaltag alone"] = "Athabascan"
# tribe_langs["Village of Kotlik alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Lower Kalskag alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Ohogamiut alone"] = "Inupiaq-Yupik"
# tribe_langs["Village of Venetie alone"] = "Athabascan"
# tribe_langs["Yakutat Tlingit Tribe alone"] = "Tlingit"
# tribe_langs["Yup'ik (Yup'ik Eskimo) alone"] = "Inupiaq-Yupik"
# tribe_langs["Yupiit of Andreafski alone"] = "Inupiaq-Yupik"
# tribe_langs["Alaska Native, group unknown"] = "Unknown"
# tribe_langs["AIAN, not identified as AN"] = "not Alaska Native"


# In[19]:


xw = pd.read_csv("crosswalks/tribe_to_language.csv")
tribe_langs = dict(zip(xw["census_label"], xw["language_group"]))


# In[20]:


missing_keys = set(group_cols) - set(tribe_langs)
if missing_keys:
    raise ValueError(f"Crosswalk missing categories: {sorted(missing_keys)}")


# In[21]:

anrc = gpd.read_file("data/raw/tl_2024_02_anrc.zip")

LEVELS = ["affiliation", "lang_group", "an_level", "aian_level", "ancsa_region"]
REGION_CULTURES = {
    "Ahtna":          {"Athabascan"},
    "Aleut":          {"Aleut"},
    "Arctic Slope":   {"Inupiaq-Yupik"},
    "Bering Straits": {"Inupiaq-Yupik"},                       # Inupiaq, Central Yupik, Siberian Yupik
    "Bristol Bay":    {"Inupiaq-Yupik", "Athabascan"},         # Yup'ik, Sugpiaq/Alutiiq, Dena'ina (BBNC)
    "Calista":        {"Inupiaq-Yupik", "Athabascan"},         # Yup'ik, Cup'ik, Athabascan (Calista)
    "Chugach":        {"Inupiaq-Yupik", "Eyak", "Tlingit"},    # Alutiiq, Eyak, Tlingit
    "Cook Inlet":     {"Athabascan"},                          # see note below
    "Doyon":          {"Athabascan", "Inupiaq-Yupik"},         # 10 Athabascan + 1 Inupiaq language (Doyon)
    "Koniag":         {"Inupiaq-Yupik"},                       # Sugpiaq/Alutiiq
    "NANA":           {"Inupiaq-Yupik"},                       # Inupiaq
    "Sealaska":       {"Tlingit", "Haida", "Tsimshian"},       # Sealaska's own description
}

CULTURES_LAND = REGION_CULTURES                    # Cook Inlet = {"Athabascan"}
CULTURES_MIX = {**REGION_CULTURES,
                "Cook Inlet": {"Athabascan", "Tlingit", "Haida", "Tsimshian", "Inupiaq-Yupik", "Aleut"}}

all_metrics, log_rows = [], []
for run_dir in sorted(Path("output").glob("p*_s*")):
    size, seed = (int(x[1:]) for x in run_dir.name.split("_"))
    patients = pd.read_csv(run_dir / "csv" / "patients.csv")
    result = tribe_assign(patients, shares, tribe_langs, anrc, statewide, seed)
    keep = ["Id", "COUNTY", "RACE", "affiliation", "lang_group", "ancsa_region"]
    result[keep].to_csv(f"results/{run_dir.name}_assigned.csv", index=False)

    nat = add_levels(result)
    all_metrics += compute_metrics(nat, size, seed)
    mm = pd.concat([
        mismatch(nat, CULTURES_LAND).reset_index().assign(definition="culture of the land"),
        mismatch(nat, CULTURES_MIX).reset_index().assign(definition="current population mix"),]).assign(size=size, seed=seed)   
    mm.to_csv(f"results/{run_dir.name}_mismatch.csv", index=False)
    log_rows.append({"size": size, "seed": seed, "n_native": len(nat)})

pd.DataFrame(all_metrics).to_csv("results/metrics.csv", index=False)
pd.DataFrame(log_rows).to_csv("results/run_log.csv", index=False)


# In[ ]:





# In[ ]:




