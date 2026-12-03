import numpy as np
import struct
import time

# --- KONFIGURACJA ---
N = 10_000_000  # 10 milionów punktów
d = 5          # 16 wymiarów
k = 20          # 20 klastrów
filename = "test_data_10M.bin"
# --------------------

print(f"Alokowanie pamięci dla {N} punktów ({d}D)...")
start = time.time()

# Generowanie punktów w precyzji 64-bitowej (double) z zakresu 0.0 - 1000.0
# Zapis w pamięci to automatycznie układ punkt po punkcie (AoS), tak jak wczytuje Twój kod w C
points = np.random.uniform(0.0, 1000.0, (N, d)).astype(np.float64)

print(f"Wygenerowano w {time.time() - start:.2f} s. Zapisywanie do pliku...")
start = time.time()

with open(filename, "wb") as f:
    # Zapis nagłówka: 3 x int32 (łącznie 12 bajtów)
    f.write(struct.pack("iii", N, d, k))

    # Zrzut całej tablicy wprost z pamięci RAM do pliku z prędkością dysku
    points.tofile(f)

print(f"Zapisano {filename} w {time.time() - start:.2f} s.")
print(f"Rozmiar pliku na dysku: {(12 + N * d * 8) / (1024**3):.2f} GB")