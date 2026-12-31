import numpy as np
from finufft import nufft2d2

###FUNCIÓN PRINCIPAL###

def prepare_non_linear_rec(par):

    """
    Recibe `par`, que debe, por lo menos, tener las siguientes variables:
    - `FOV`: Campo de visión en mm
    - `nrPoint`: Número de puntos de lectura
    - `phases`: Número de puntos de fase
    - `plane`: Plano de adquisión en coordenadas de medición (`"xy"`, `"yz"`, etc.)

    Usando los mapas de gradientes en `csv`s entregados según la UI, reconstruye la imagen por medio de una non-uniform FFT.

    Retorna una función de reconstrucción, que toma como entrada un espacio-k 2D `kData` y retorna la reconstrucción `iData`.

    El objetivo de esta función es ser usada fuera del loop de reconstrucción, para precalcular variables.
    """

    x_gradient_path = par.reconGxPath
    y_gradient_path = par.reconGyPath
    z_gradient_path = par.reconGzPath

    degree = par.reconDegree

    plane = par.plane

    FOV = par.FOV * 1e-3  # mm a metros, como las coordenadas de los mapas

    gx, jx = load_gradient_map(x_gradient_path, "x", degree = degree)
    gy, jy = load_gradient_map(y_gradient_path, "y", degree = degree)
    gz, jz = load_gradient_map(z_gradient_path, "z", degree = degree)

    Gr, Gp, Jr, Jp = xyz_to_rp(
        gx, gy, gz,
        jx, jy, jz,
        plane
    )

    shape = (par.phases, par.nrPoints)

    theta_r, theta_p, jacobian_weight, window = prepare_nufft2d(shape, FOV, Gr, Gp, Jr, Jp)

    def non_linear_rec(kData):
        return nufft2d(kData, theta_r, theta_p, jacobian_weight, window)

    return non_linear_rec


#######FUNCIÓN DE ADICIÓN A GUI########

def reconstruction_ui():
    return [
        ('Reconstruction',       '----'),
        ('Method',               'reconMethod',   ['FFT', 'NUFFT']),
        ('Gradient X',           'reconGxPath',   ''),
        ('Gradient Y',           'reconGyPath',   ''),
        ('Gradient Z',           'reconGzPath',   ''),
        ('Polynomial degree',    'reconDegree',   5)
    ]

#######AJUSTE DE UI########



#####FUNCIONES######

def fit_gradient(x, y, z, Bx, By, Bz, axis, b0 = np.array([0, -1, 0]), degree = 5):
    """
    Entrega una función G_i(x, y, z) que es un ajuste polinómico de grado `degree` del gradiente en el eje `axis`.

    POSIBLE MEJORA: Incorporar cumplimiento de la ecuación de laplace (del^2B = 0) en el polinomio.
    """

    # Corroborar y normalizar b0
    b0 = np.asarray(b0, dtype=float)
    b0_norm = np.linalg.norm(b0)

    if not np.isfinite(b0_norm) or b0_norm == 0:
        raise ValueError("Dirección de B0 inválida")

    b0 = b0 / b0_norm

    # Normalizar por radio para mejor precision numerica
    R = np.max(np.sqrt(x**2 + y**2 + z**2))

    # Revisar error de radio de normalización
    if not np.isfinite(R) or R <= 0:
        raise ValueError("Radio de normalización inválido")

    # combinaciones de exponentes que cumplen el grado
    exponents = [
            (a, b, c)
            for a in range(degree + 1)
            for b in range(degree + 1 - a)
            for c in range(degree + 1 - a - b)
        ]

    # Construir matrices de coordenadas A y de campo B en xyz, tales que
    # AC = B, con C matriz de coeficientes en xyz.

    A = np.column_stack([
        (x/R)**a * (y/R)**b * (z/R)**c
        for a, b, c in exponents
    ])

    B = np.column_stack([Bx, By, Bz])

    # Resolver problema de minimos cuadrados, C^hat = argmin(|AC-B|^2)
    # Obtenemos matriz de coeficientes
    coefficients, _, rank, _ = np.linalg.lstsq(A, B, rcond=None)

    # Revisar rango
    if rank < len(exponents):
        raise ValueError("Matriz de ajuste de rango insuficiente")

    
    ###normalizar gradiante T -> m
    linear_terms = {
        "x": (1, 0, 0),
        "y": (0, 1, 0),
        "z": (0, 0, 1)
    }

    idx = exponents.index(linear_terms[axis])
    slope = np.linalg.norm(coefficients[idx]) / R

    #Verificación de problemas con slope
    if not np.isfinite(slope) or slope <= np.finfo(float).eps:
        raise ValueError("Pendiente de gradiente inválida")

    # Es más eficiente proyectar los coeficientes del polinomio que proyectar
    # cada cálculo de vector
    #normalizamos por slope

    coefficients_projected = (coefficients @ b0) / slope

    # Para eliminar todo offset y poner el 0 en 0, eliminar coeficiente constante
    coefficients_projected[exponents.index((0, 0, 0))] = 0.0

    # Ajuste
    def gi(x, y, z):

        # cambio de variable para no dividir en cada iteración
        u, v, w = x/R, y/R, z/R

        # para permitir matrices, el resultado debe tener la misma forma
        result = np.zeros(np.broadcast_shapes(
            np.shape(u), np.shape(v), np.shape(w)
        ))

        # vamos sumando progresivamente los monomios usando operaciones que permiten uvw matrices.
        for (a, b, c), C in zip(exponents, coefficients_projected):
            result += C * u**a * v**b * w**c


        return result
    


    ####Calcular Jacoviano####

    def J(x, y, z):

        u, v, w = np.broadcast_arrays(x / R, y / R, z / R)
        J = np.zeros((3, *u.shape))

        for (a, b, c), C in zip(exponents, coefficients_projected):

            # si es cero, se anula entonces no suma
            # mejor omitir para evitar 0/0

            if a > 0:
                #El exponente baja por regla de la cadena
                J[0] += C * a * u**(a-1) * v**b * w**c

            if b > 0:
                J[1] += C * b * u**a * v**(b-1) * w**c

            if c > 0:
                J[2] += C * c * u**a * v**b * w**(c-1)

        #Por regla de la cadena, hay que dividir por R

        return J / R

    return gi, J


def xyz_to_rp(Gx, Gy, Gz, Jx, Jy, Jz, plane):
    """
    Pasar de funciones escalares tridimensionales Gi(x, y, z) a funciones bidimensionales Gi(r, p) con i in {r, p}.
    Recible plane, un str del plano a usar y devuelve gradientes y derivadas.

    plane[0]: eje de lectura
    plane[1]: eje de fase

    Retorna Gr, Gp, Jr, Jp.
    """

    plane = plane.lower()

    if plane not in ("xy", "yx", "xz", "zx", "yz", "zy"):
        raise ValueError("Plano de adquisición inválido")

    # Índices de los ejes físicos
    axis = {"x": 0, "y": 1, "z": 2}

    ir = axis[plane[0]]
    ip = axis[plane[1]]

    # Agrupar funciones
    G = (Gx, Gy, Gz)
    J = (Jx, Jy, Jz)

    # Convertir coordenadas (r, p) a (x, y, z)
    def coordinates(r, p):
        point = [0.0, 0.0, 0.0]
        point[ir] = r
        point[ip] = p
        return point

    # Gradientes proyectados en el plano
    def Gr(r, p):
        return G[ir](*coordinates(r, p))

    def Gp(r, p):
        return G[ip](*coordinates(r, p))

    # Derivadas respecto de lectura y fase
    # Son matrices
    def Jr(r, p):
        return np.asarray(J[ir](*coordinates(r, p)))[[ir, ip]]

    def Jp(r, p):
        return np.asarray(J[ip](*coordinates(r, p)))[[ir, ip]]

    return Gr, Gp, Jr, Jp


def load_gradient_map(path, axis, b0=(0, -1, 0), degree=5):
    """
    Lee un CSV de mediciones de gradiente y retorna las funciones
    gi(x,y,z) y ji(x,y,z), normalizadas y proyectadas sobre B0.
    """

    if not path:
        return {"x": (gx_lin, jx_lin), "y": (gy_lin, jy_lin), "z": (gz_lin, jz_lin)}[axis]

    with open(path, newline="", encoding="utf-8-sig") as f:

        # Saltar metadatos hasta encontrar el encabezado
        for line in f:
            if line.startswith("Timestamp,"):
                break
        else:
            raise ValueError("Encabezado del CSV no encontrado")

        # Leer posiciones y componentes del campo
        x, y, z, Bx, By, Bz = np.loadtxt(
            f,
            delimiter=",",
            usecols=(4, 5, 6, 10, 11, 12),
            unpack=True
        )

    # Conversión de unidades
    x, y, z = x*1e-3, y*1e-3, z*1e-3
    Bx, By, Bz = Bx*1e-4, By*1e-4, Bz*1e-4

    return fit_gradient(x, y, z, Bx, By, Bz, axis, b0, degree)

def prepare_nufft2d(shape, FOV, Gr, Gp, Jr, Jp):

    # N_lectura, N_fase
    height, width = shape

    x_w = np.linspace(0, width - 1, width)
    filterX = np.cos(0.5 * np.pi * (x_w - width / 2) / (width / 2)) ** 2

    y_w = np.linspace(0, height - 1, height)
    filterY = np.cos(0.5 * np.pi * (y_w - height / 2) / (height / 2)) ** 2

    # Mapa de ventana
    window = np.outer(filterY, filterX)


    # Hay que obtener coordenadas en metros
    dr = FOV / width
    dp = FOV / height

    # Obtenemos vectores de coordenadas físicas centradas en 0
    r = (np.arange(width) - width // 2) * dr
    p = (np.arange(height) - height // 2) * dp


    R_grid, P_grid = np.meshgrid(r, p)

    dgr = Jr(R_grid, P_grid)
    dgp = Jp(R_grid, P_grid)

    jacobian_weight = np.abs(
        dgr[0] * dgp[1] - dgr[1] * dgp[0]
    )

    theta_r = 2*np.pi/FOV * Gr(R_grid, P_grid)
    theta_p = 2*np.pi/FOV * Gp(R_grid, P_grid)

    return theta_r, theta_p, jacobian_weight, window

##############Gradientes por defecto####################
def gx_lin(x, y, z):
    return x

def gy_lin(x, y, z):
    return y

def gz_lin(x, y, z):
    return z

def jx_lin(x, y, z):
    return np.array([1, 0, 0])

def jy_lin(x, y, z):
    return np.array([0, 1, 0])

def jz_lin(x, y, z):
    return np.array([0, 0, 1])
############################################################

def nufft2d(kData, theta_r, theta_p, jacobian_weight, window):
    """
    NUFFT por filas y columnas con apodización coseno² considerando funciones de gradientes de lectura y fase.
    Jr y Jp son vectores de las derivadas de las proyecciones en B0, solo en coordenadas r y p.
    Las funcinoes hay que obtenerlas desde `xyz_to_rp(...)`
    """

    # Espectro calculado como producto término a término de la matriz de la ventana
    kData_w = kData * window

    iData = nufft2d2(theta_p.ravel(), theta_r.ravel(), kData_w,
                isign=1, eps=1e-9, modeord=0)


    iData = iData.reshape(kData.shape) * jacobian_weight 

    return iData
