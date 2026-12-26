import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def prepare_london_traffic(file_path, detectors_path):
    print("Načítání UTD19 dat...")
    # UTD19 je obrovský, doporučuji číst po částech nebo filtrovat při načítání
    # Pro Londýn je v 'utd19_u.csv' obvykle city_id nebo prefix v detektorech
    df = pd.read_csv(file_path)
    detectors = pd.read_csv(detectors_path)
    
    # 1. Filtrace pouze pro Londýn
    london_detectors = detectors[detectors['city'] == 'london']['detid']
    df_london = df[df['detid'].isin(london_detectors)].copy()
    
    print(f"Nalezeno {len(df_london)} záznamů pro Londýn.")
    
    # 2. Převod času (UTD19 používá sekundy od epochy nebo relativní čas)
    df_london['timestamp'] = pd.to_datetime(df_london['t'], unit='s')
    df_london.set_index('timestamp', inplace=True)
    
    # 3. Agregace na 15minutové intervaly (pro vyhlazení šumu)
    # q = flow (počet aut), occ = occupancy (obsazenost silnice)
    traffic_series = df_london.groupby('detid').resample('15Min').agg({
        'q': 'mean',
        'occ': 'mean'
    }).fillna(0)
    
    # 4. Feature Engineering: Časové rysy
    traffic_series['hour'] = traffic_series.index.get_level_values(1).hour
    traffic_series['day_of_week'] = traffic_series.index.get_level_values(1).dayofweek
    
    # 5. Vytvoření Targetu (predikce flow v příštím intervalu)
    traffic_series['target_flow'] = traffic_series.groupby(level=0)['q'].shift(-1)
    
    # 6. Škálování
    scaler = MinMaxScaler()
    traffic_series[['q', 'occ']] = scaler.fit_transform(traffic_series[['q', 'occ']])
    
    return traffic_series.dropna()

# --- EXEKUCE ---
# Cesty k souborům (musíš mít staženo z utd19.ethz.ch)
RAW_DATA = "utd19_u.csv"
DETECTORS_META = "detectors.csv"

# final_df = prepare_london_traffic(RAW_DATA, DETECTORS_META)
# final_df.to_csv("london_traffic_ready.csv")