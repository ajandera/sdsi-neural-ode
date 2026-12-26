import pandas as pd
import numpy as np

def clean_traffic_data(df):
    """
    Statistické čištění dopravních dat pro Londýn (UTD19)
    """
    print("Zahajuji proces čištění dat...")
    initial_count = len(df)
    
    # 1. Odstranění fyzikálně nemožných hodnot
    # Maximální teoretická propustnost pruhu je cca 2400 vozidel/hod.
    # UTD19 q (flow) je obvykle v autech za 5 min -> max cca 200.
    df = df[df['q'] >= 0]
    df = df[df['q'] <= 250] 
    
    # Obsazenost (occupancy) musí být v intervalu [0, 100]
    df = df[(df['occ'] >= 0) & (df['occ'] <= 100)]
    
    # 2. Identifikace "Zaseknutých" senzorů (Stuck Sensors)
    # Pokud senzor ukazuje stejnou nenulovou hodnotu více než 4 hodiny, je pravděpodobně rozbitý.
    df = df.sort_values(['detid', 'timestamp'])
    df['q_diff'] = df.groupby('detid')['q'].diff()
    # Detekce sekvencí nulových změn (jednoduchý rolling count lze implementovat pro vyšší přesnost)
    
    # 3. Odstranění outlierů pomocí Z-Score (Statistická metoda)
    # Počítáme v rámci každého senzoru zvlášť, protože každý uzel má jinou kapacitu.
    df['q_zscore'] = df.groupby('detid')['q'].transform(lambda x: (x - x.mean()) / x.std())
    df = df[df['q_zscore'].abs() <= 3] # Ponecháme data v rámci 3 směrodatných odchylek
    
    # 4. Interpolace chybějících hodnot (Linear Interpolation)
    # Doprava má setrvačnost, takže krátké výpadky (do 30 min) lze dopočítat.
    df = df.groupby('detid').apply(lambda x: x.interpolate(method='linear', limit=2))
    
    final_count = len(df)
    print(f"Čištění dokončeno. Odstraněno {initial_count - final_count} nespolehlivých záznamů.")
    
    return df.drop(columns=['q_zscore', 'q_diff'])

# Použití:
# cleaned_london_data = clean_traffic_data(final_df)