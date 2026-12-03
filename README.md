# Instrukcja kompilacji i uruchamiania K-Means (Linux / Terminal)

Wymagania: zainstalowany pakiet `cmake`, kompilator `gcc` oraz `nvcc` (CUDA Toolkit).

## 1. Kompilacja programu

Należy otworzyć terminal w głównym katalogu projektu (tam, gdzie znajduje się plik `CMakeLists.txt`) i wykonać poniższą sekwencję poleceń:

# 1. Utworzenie i wejście do folderu budowania
```bash
mkdir -p build
cd build
```

# Generowanie plików Makefiles z wymuszeniem trybu Release
```bash
cmake .. -DCMAKE_BUILD_TYPE=Release
```

# Kompilacja
```bash
make
```

# Uruchamianie

Nastepnie można uruchamiać program z folderu build:
```bash
KMeans data_format computation_method input_file output_file
```
