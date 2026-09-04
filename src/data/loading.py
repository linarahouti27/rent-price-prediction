import pandas as pd
import glob
import os 
import json
from src.features.constants import CITY_MAP

def infer_city_from_filename(filepath):
    name = os.path.basename(filepath).lower()
    for key, city in CITY_MAP.items():
        if key in name:
            return city
    return None  # flag it instead of silently mislabeling

def load_files(folder_path):
    json_files = glob.glob(os.path.join(folder_path, "*.json"))
    df_list = []
    for file in json_files:
        df = pd.read_json(file).T
        city = infer_city_from_filename(file)
        if city is None:
            print(f"WARNING: couldn't infer city for {file}")
        df["city"] = city
        df_list.append(df)
    df = pd.concat(df_list, ignore_index=True)
    return df