# MRI non-linear gradient correction
---

Algoritmo de reconstruccion mediante una transformada de fourier rápida no uniforme según mediciones o simulaciones de gradientes usable en Magripy.

## Dependencias

Solo se usan paquetes disponibles en Magripy (numpy), a excepción de (finufft)[https://pypi.org/project/finufft/]. Instalar mediante:
```
pip install finufft
```

## Uso

Actualmente solo está disponible la transformada 2D. Dentro del experimento, antes del loop de reconstrucción, definir la función de reconstrucción mediante

```
non_linear_rec = prepare_non_linear_rec(par)
```

Esto define la función `non_linear_rec(kData)` que recibe un k-space y entrega la imagen. Usar dentro del loop de reconstrucción según
```
iData = non_linear_rec(kData)
```

# `par` format

La función de preparación recibe los parámetros del experimentos. Los parámetros que asumen un formato estándar son
