# -*- coding: utf-8 -*-
"""
Python 3
05 / 07 / 2024
@author: z_tjona

"I find that I don't understand things unless I try to program them."
-Donald E. Knuth
"""

# ----------------------------- logging --------------------------
import logging
from sys import stdout
from datetime import datetime
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    stream=stdout,
    datefmt="%m-%d %H:%M:%S",
)
logging.info(datetime.now())

# ####################################################################
def eliminacion_gaussiana(A: np.ndarray | list[list[float | int]]) -> np.ndarray:
    """Resuelve un sistema de ecuaciones lineales mediante el método de eliminación gaussiana.
    
    ## Return
    ``solucion``: vector con la solución del sistema de ecuaciones lineales.
    """
    # Contadores para el Taller
    stats = {'swaps': 0, 'mult_div': 0, 'sum_rest': 0}

    if not isinstance(A, np.ndarray):
        logging.debug("Convirtiendo A a numpy array.")
        A = np.array(A, dtype=float) # <--- BUG ARREGLADO (float)
    else:
        A = A.astype(float) # Aseguramos float

    assert A.shape[0] == A.shape[1] - 1, "La matriz A debe ser de tamaño n-by-(n+1)."
    n = A.shape[0]

    for i in range(0, n - 1):  # loop por columna

        # --- encontrar pivote
        p = None  
        for pi in range(i, n):
            if A[pi, i] == 0: continue

            if p is None:
                p = pi
                continue

            if abs(A[pi, i]) < abs(A[p, i]):
                p = pi

        if p is None:
            raise ValueError("No existe solución única.")

        if p != i:
            # swap rows
            stats['swaps'] += 1
            logging.debug(f"Intercambiando filas {i} y {p}")
            _aux = A[i, :].copy()
            A[i, :] = A[p, :].copy()
            A[p, :] = _aux

        # --- Eliminación: loop por fila
        for j in range(i + 1, n):
            # m = A[j, i] / A[i, i]
            stats['mult_div'] += 1
            m = A[j, i] / A[i, i]
            
            # Operaciones vectorizadas (resta y multiplicacion)
            n_elem = (n + 1) - i
            stats['mult_div'] += n_elem
            stats['sum_rest'] += n_elem
            
            A[j, i:] = A[j, i:] - m * A[i, i:]

        logging.info(f"\n{A}")

    if A[n - 1, n - 1] == 0:
        raise ValueError("No existe solución única.")

    # --- Sustitución hacia atrás
    solucion = np.zeros(n)
    
    stats['mult_div'] += 1
    solucion[n - 1] = A[n - 1, n] / A[n - 1, n - 1]

    for i in range(n - 2, -1, -1):
        suma = 0
        for j in range(i + 1, n):
            stats['mult_div'] += 1
            stats['sum_rest'] += 1
            suma += A[i, j] * solucion[j]
        
        stats['sum_rest'] += 1
        stats['mult_div'] += 1
        solucion[i] = (A[i, n] - suma) / A[i, i]

    # IMPRIMIMOS LAS ESTADISTICAS AQUI EN VEZ DE RETORNARLAS
    print(f"--- Estadísticas Gaussiana: {stats} ---")
    
    return solucion


# ####################################################################
def descomposicion_LU(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Realiza la descomposición LU de una matriz cuadrada A."""
    A = np.array(A, dtype=float) # Corrección float

    assert A.shape[0] == A.shape[1], "La matriz A debe ser cuadrada."
    n = A.shape[0]

    L = np.zeros((n, n), dtype=float)

    for i in range(0, n):  # loop por columna
        if A[i, i] == 0:
            raise ValueError("No existe solución única.")

        L[i, i] = 1
        for j in range(i + 1, n):
            m = A[j, i] / A[i, i]
            A[j, i:] = A[j, i:] - m * A[i, i:]
            L[j, i] = m
        logging.info(f"\n{A}")

    if A[n - 1, n - 1] == 0:
        raise ValueError("No existe solución única.")

    return L, A


# ####################################################################
def resolver_LU(L: np.ndarray, U: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve un sistema de ecuaciones lineales mediante la descomposición LU."""
    n = L.shape[0]

    # --- Sustitución hacia adelante
    logging.info("Sustitución hacia adelante")
    y = np.zeros((n, 1), dtype=float)
    y[0] = b[0] / L[0, 0]

    for i in range(1, n):
        suma = 0
        for j in range(i):
            suma += L[i, j] * y[j]
        y[i] = (b[i] - suma) / L[i, i]

    # --- Sustitución hacia atrás
    logging.info("Sustitución hacia atrás")
    sol = np.zeros((n, 1), dtype=float)
    sol[-1] = y[-1] / U[-1, -1]

    for i in range(n - 2, -1, -1):
        suma = 0
        for j in range(i + 1, n):
            suma += U[i, j] * sol[j]
        sol[i] = (y[i] - suma) / U[i, i]

    return sol


# ####################################################################
def matriz_aumentada(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not isinstance(A, np.ndarray):
        logging.debug("Convirtiendo A a numpy array.")
        A = np.array(A, dtype=float)
    if not isinstance(b, np.ndarray):
        b = np.array(b, dtype=float)
    assert A.shape[0] == b.shape[0], "Las dimensiones de A y b no coinciden."
    return np.hstack((A, b.reshape(-1, 1)))


# ####################################################################
def separar_m_aumentada(Ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logging.debug(f"Ab = \n{Ab}")
    if not isinstance(Ab, np.ndarray):
        logging.debug("Convirtiendo Ab a numpy array")
        Ab = np.array(Ab, dtype=float)
    return Ab[:, :-1], Ab[:, -1].reshape(-1, 1)


# ####################################################################
# AGREGO GAUSS JORDAN AQUI ABAJO PARA QUE LO TENGAS DISPONIBLE
# SI LO NECESITAS (pero no cambio la estructura de lo de arriba)
# ####################################################################
def gauss_jordan(A: np.ndarray | list[list[float | int]]) -> np.ndarray:
    """Resuelve mediante Gauss-Jordan. Retorna SOLO solucion. Imprime stats."""
    stats = {'swaps': 0, 'mult_div': 0, 'sum_rest': 0}
    if not isinstance(A, np.ndarray): A = np.array(A, dtype=float)
    else: A = A.astype(float)
    n = A.shape[0]

    for i in range(n):
        p = None
        for pi in range(i, n):
            if A[pi, i] == 0: continue
            if p is None: p = pi; continue
            if abs(A[pi, i]) > abs(A[p, i]): p = pi
        if p is None: raise ValueError("No existe solución única.")
        if p != i:
            stats['swaps'] += 1
            _aux = A[i, :].copy(); A[i, :] = A[p, :].copy(); A[p, :] = _aux

        pivote = A[i, i]
        stats['mult_div'] += (n + 1)
        A[i, :] = A[i, :] / pivote 

        for j in range(n):
            if i != j:
                factor = A[j, i]
                stats['mult_div'] += (n + 1)
                stats['sum_rest'] += (n + 1)
                A[j, :] = A[j, :] - factor * A[i, :]
    
    print(f"--- Estadísticas Gauss-Jordan: {stats} ---")
    return A[:, -1]