# MRI non-linear gradient correction

Algoritmo de reconstruccion mediante una transformada de fourier rápida no uniforme según mediciones o simulaciones de gradientes usable en Magripy.

## Dependencias

Solo se usan paquetes disponibles en Magripy (numpy), a excepción de [finufft](https://pypi.org/project/finufft/). Instalar mediante:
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

## `par` format

La función de preparación recibe los parámetros del experimento. Los parámetros que asumen un formato estándar son

- `par.FOVx`: FOV de adquisición en x.
- `par.FOVy`: FOV de adquisición en y.
- `par.FOVz`: FOV de adquisición en z.
- `par.FOV`: FOV de adquisición si las anteriores no están definidas.
- `par.Orientation`: Orientación de adquisición en proyección 2D. `str` entre `['xy','yx', ...]`.
- `par.plane`: Orientación si `Orientation` no está definida.
- `par.nrPoints`: Puntos de lectura.
- `par.phases`: Puntos de fases. Si no está definido, se usa `nrPoints`.

Para funcionar correctamente, se añaden los siguientes parámetros

- `par.reconGxPath`: Ruta al CSV del mapa de gradiente X. Si está vacía, se utiliza el gradiente lineal ideal.
- `par.reconGyPath`: Ruta al CSV del mapa de gradiente Y. Si está vacía, se utiliza el gradiente lineal ideal.
- `par.reconGzPath`: Ruta al CSV del mapa de gradiente Z. Si está vacía, se utiliza el gradiente lineal ideal.
- `par.reconDegree`: Grado del ajuste polinómico. int, por defecto 5.
- `par.reconApodization`: Activar la ventana de apodización coseno². bool, por defecto False.

## Pendiente

- [ ] Función para seleccionar estos parámetros automáticamente en UI.

- [ ] Si se elige gradientes solo lineales ideales, cambiar el algoritmo a FFT. Esto mejoraría el rendimiento si se decide no hacer corrección.

- [ ] Reconstrucción 3D. Idealmente implementado en la misma función.