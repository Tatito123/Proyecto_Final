import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt

SALIDA = "resultados"

def limpiar(tabla):
    """Conserva las columnas numéricas y elimina las filas incompletas."""
    columnas = {}
    for nombre in tabla.columns:
        texto = tabla[nombre].astype(str).str.strip()
        num = pd.to_numeric(texto, errors="coerce").replace([np.inf, -np.inf], np.nan)
        llenas = tabla[nombre].notna() & (texto != "")
        if llenas.sum() and num[llenas].notna().mean() >= 0.8:
            columnas[str(nombre)] = num
        else:
            print(f"  Columna omitida (no es numérica): {nombre}")
    limpia = pd.DataFrame(columnas).dropna()
    if len(limpia.columns) == 0 or len(limpia) < 2:
        raise ValueError("se necesitan al menos 2 filas con datos numéricos")
    if len(limpia) < len(tabla):
        print(f"  Se descartaron {len(tabla) - len(limpia)} filas incompletas o inválidas")
    return {c: limpia[c].astype(float).tolist() for c in limpia.columns}

def leer_archivo(ruta):
    """Lee CSV, TXT, TSV o Excel. La primera fila debe tener los nombres."""
    ruta = ruta.strip().strip("\"'")
    ext = os.path.splitext(ruta)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        tabla = pd.read_excel(ruta)
    elif ext in (".csv", ".txt", ".tsv"):
        try:                                     
            with open(ruta, encoding="utf-8-sig") as f:
                texto = f.read()
            cod = "utf-8-sig"
        except UnicodeDecodeError:
            cod = "latin-1"
            with open(ruta, encoding=cod) as f:
                texto = f.read()
        primera = texto.splitlines()[0] if texto else ""
        sep = next((s for s in ("\t", ";", ",") if s in primera), r"\s+")
        tabla = pd.read_csv(ruta, sep=sep, encoding=cod, engine="python",
                            decimal="," if sep == ";" else ".")
    else:
        raise ValueError("formato no admitido (usa .csv, .txt, .tsv o .xlsx)")
    return limpiar(tabla)

def pedir_numeros(mensaje):
    while True:
        try:
            v = [float(t) for t in input(mensaje).replace(",", " ").split()]
            if len(v) >= 2 and all(np.isfinite(v)):
                return v
            print("  Escribe al menos 2 números.")
        except ValueError:
            print("  Hay un valor que no es número; intenta de nuevo.")

def captura_manual():
    print("Separa los números con espacios o comas. Usa punto decimal (ej. 3.5).")
    while True:
        k = input("¿Cuántas variables? ").strip()
        if k.isdigit() and int(k) > 0:
            break
    datos = {}
    for i in range(int(k)):
        base = input(f"Nombre de la variable {i+1}: ").strip() or f"Variable {i+1}"
        nombre = base if base not in datos else f"{base} ({i+1})"
        while True:
            v = pedir_numeros(f"Datos de {nombre}: ")
            n = len(next(iter(datos.values()))) if datos else len(v)
            if len(v) == n:
                break
            print(f"  Deben ser {n} datos, igual que la primera variable.")
        datos[nombre] = v
    return datos

def datos_ejemplo():
    """Ventas simuladas de un negocio (60 días)."""
    r = np.random.default_rng(42)
    publicidad = np.round(r.uniform(100, 1000, 60), 0)
    visitas = np.round(50 + 0.35*publicidad + r.normal(0, 30, 60))
    ventas = np.round(500 + 4*publicidad + r.normal(0, 400, 60), 2)
    return {"Publicidad": publicidad.tolist(), "Visitas": visitas.tolist(),
            "Ventas": ventas.tolist()}

def media(x):
    return sum(x) / len(x)

def mediana(x):
    s, n = sorted(x), len(x)
    m = n // 2
    return s[m] if n % 2 else (s[m-1] + s[m]) / 2

def moda(x):
    """Devuelve todas las modas; lista vacía si ningún valor se repite."""
    frec = {}
    for v in x:
        frec[v] = frec.get(v, 0) + 1
    maximo = max(frec.values())
    return sorted(v for v, f in frec.items() if f == maximo) if maximo > 1 else []

def covarianza(x, y):
    """Covarianza muestral (divide entre n - 1)."""
    mx, my = media(x), media(y)
    return sum((a-mx)*(b-my) for a, b in zip(x, y)) / (len(x) - 1)

def varianza(x):
    return covarianza(x, x)

def desviacion(x):
    return varianza(x) ** 0.5

def correlacion(x, y):
    """Coeficiente de Pearson (nan si una variable es constante)."""
    if min(x) == max(x) or min(y) == max(y):
        return float("nan")
    return covarianza(x, y) / (desviacion(x) * desviacion(y))

def matriz_correlacion(variables):
    return [[correlacion(a, b) for b in variables] for a in variables]

def percentil(x, p):
    """Percentil p (0-100) con interpolación lineal."""
    s = sorted(x)
    pos = (len(s) - 1) * p / 100
    i = int(pos)
    j = min(i + 1, len(s) - 1)
    return s[i] + (pos - i) * (s[j] - s[i])

def ajuste_polinomial(x, y, grado):
    """Resuelve las ecuaciones normales (A^T A) c = A^T y."""
    A = np.array([[xi**k for k in range(grado+1)] for xi in x])
    return np.linalg.solve(A.T @ A, A.T @ np.array(y))     

def r_cuadrada(x, y, coef):
    pred = [sum(c * xi**k for k, c in enumerate(coef)) for xi in x]
    my = media(y)
    ss_res = sum((a-b)**2 for a, b in zip(y, pred))
    ss_tot = sum((a-my)**2 for a in y)
    return 1 - ss_res / ss_tot if ss_tot else float("nan")

def kmeans(puntos, k=3, iteraciones=100, semilla=1):
    P = np.array(puntos, dtype=float)
    escala = np.where(P.std(axis=0) == 0, 1, P.std(axis=0))
    Z = (P - P.mean(axis=0)) / escala                      
    g = np.random.default_rng(semilla)
    centros = Z[g.choice(len(Z), k, replace=False)]
    for _ in range(iteraciones):
        dist = np.linalg.norm(Z[:, None, :] - centros[None, :, :], axis=2)
        etiquetas = dist.argmin(axis=1)
        nuevos = np.array([Z[etiquetas == i].mean(axis=0) if np.any(etiquetas == i)
                           else centros[i] for i in range(k)])
        if np.allclose(nuevos, centros):
            break
        centros = nuevos
    originales = centros * escala + P.mean(axis=0)
    return etiquetas, originales

def pruebas():
    d = [2, 4, 4, 5, 7, 9]
    x, y = [1, 2, 3, 4, 5], [2, 4, 5, 4, 7]
    casos = [
        ("Media", media(d), 31/6),
        ("Mediana", mediana(d), 4.5),
        ("Moda", moda(d), [4]),
        ("Varianza", varianza(x), np.var(x, ddof=1)),
        ("Desviación estándar", desviacion(x), np.std(x, ddof=1)),
        ("Covarianza", covarianza(x, y), np.cov(x, y)[0, 1]),
        ("Correlación", correlacion(x, y), np.corrcoef(x, y)[0, 1]),
        ("Matriz de correlación", matriz_correlacion([x, y]), np.corrcoef([x, y])),
        ("Percentiles", [percentil(y, p) for p in (10, 25, 50, 75, 90)],
                        np.percentile(y, [10, 25, 50, 75, 90])),
        ("Ajuste de curvas", ajuste_polinomial([0, 1, 2], [1, 3, 5], 1), [1, 2]),
        ("Histograma (suma = n)", sum(np.histogram(y)[0]), 5),
        ("Clusters", len(set(kmeans([[0, 0], [0, 1], [9, 9], [9, 8]], 2)[0][:2])), 1),
    ]
    return [(n, "CORRECTA" if np.shape(o) == np.shape(e) and np.allclose(o, e) else "FALLÓ")
            for n, o, e in casos]

def guardar(nombre):
    plt.tight_layout()
    plt.savefig(os.path.join(SALIDA, nombre), dpi=160)
    plt.close()

def resumen(datos):
    lineas = [f"RESULTADOS ({len(next(iter(datos.values())))} registros)"]
    for i, (n, v) in enumerate(datos.items(), 1):
        m = moda(v)
        lineas += [f"\n{n}",
                   f"  Media: {media(v):.3f}   Mediana: {mediana(v):.3f}",
                   f"  Moda: {m[:10] if m else 'sin moda'}" + (" ..." if len(m) > 10 else ""),
                   f"  Varianza: {varianza(v):.3f}   Desv. estándar: {desviacion(v):.3f}",
                   f"  Cuartiles: {[round(percentil(v, p), 3) for p in (25, 50, 75)]}",
                   f"  Deciles: {[round(percentil(v, p), 3) for p in range(10, 100, 10)]}"]
        plt.figure(figsize=(7, 4))
        plt.hist(v, bins="sturges", edgecolor="black")
        plt.title(f"Histograma: {n}"); plt.xlabel(n); plt.ylabel("Frecuencia")
        guardar(f"histograma_{i}.png")
        plt.figure(figsize=(7, 4))
        plt.boxplot(v); plt.title(f"Caja y bigote: {n}"); plt.xticks([])
        guardar(f"caja_{i}.png")
    return lineas

def relaciones(datos, nx, ny, k):
    """Covarianza, correlación, gráfico XY, ajuste y clusters."""
    nombres, x, y = list(datos), datos[nx], datos[ny]
    M = matriz_correlacion(list(datos.values()))
    lineas = [f"\nCovarianza ({nx}, {ny}): {covarianza(x, y):.3f}",
              f"Correlación ({nx}, {ny}): {correlacion(x, y):.3f}",
              "\nMatriz de correlación:"]
    lineas += [f"  {n}: {[round(a, 3) for a in fila]}" for n, fila in zip(nombres, M)]

    lado = max(5.5, 0.8*len(nombres) + 2)
    plt.figure(figsize=(lado, lado - 1))
    plt.imshow(M, vmin=-1, vmax=1, cmap="coolwarm"); plt.colorbar()
    plt.xticks(range(len(nombres)), nombres, rotation=45, ha="right")
    plt.yticks(range(len(nombres)), nombres)
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            plt.text(j, i, f"{M[i][j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Matriz de correlación")
    guardar("matriz.png")

    plt.figure(figsize=(7, 4))
    plt.scatter(x, y)
    plt.title("Gráfico XY"); plt.xlabel(nx); plt.ylabel(ny)
    guardar("xy.png")

    plt.figure(figsize=(7, 4))
    plt.scatter(x, y, color="gray", label="Datos")
    xs = np.linspace(min(x), max(x), 100)
    for grado, tipo in ((1, "Lineal"), (2, "Cuadrático")):
        if len(set(x)) <= grado:
            continue                     
        c = ajuste_polinomial(x, y, grado)
        lineas.append(f"Ajuste {tipo.lower()}: coef = {[float(f'{a:.6g}') for a in c]}"
                      f"  R² = {r_cuadrada(x, y, c):.4f}")
        plt.plot(xs, sum(ci * xs**p for p, ci in enumerate(c)), label=tipo)
    plt.title("Ajuste de curvas"); plt.xlabel(nx); plt.ylabel(ny); plt.legend()
    guardar("ajuste.png")

    puntos = list(zip(x, y))
    k = min(k, len(set(puntos)))
    etiquetas, centros = kmeans(puntos, k)
    plt.figure(figsize=(7, 4))
    for i in range(k):
        m = etiquetas == i
        plt.scatter(np.array(x)[m], np.array(y)[m], label=f"Grupo {i+1}")
        lineas.append(f"Grupo {i+1}: {int(m.sum())} datos, centro "
                      f"({nx}={centros[i, 0]:.2f}, {ny}={centros[i, 1]:.2f})")
    plt.scatter(centros[:, 0], centros[:, 1], marker="X", s=150, color="black", label="Centros")
    plt.title(f"Clusters (k = {k})"); plt.xlabel(nx); plt.ylabel(ny); plt.legend()
    guardar("clusters.png")
    return lineas

def analizar(datos, nx=None, ny=None, k=3):
    os.makedirs(SALIDA, exist_ok=True)
    nombres = list(datos)
    lineas = resumen(datos)
    if len(nombres) > 1:
        lineas += relaciones(datos, nx or nombres[0], ny or nombres[-1], k)
    else:
        lineas.append("\nCon una sola variable no se calculan correlación, XY, ajuste ni clusters.")
    texto = "\n".join(lineas)
    print(texto)
    with open(os.path.join(SALIDA, "resumen.txt"), "w", encoding="utf-8") as f:
        f.write(texto)
    print(f"\nGráficas y resumen guardados en: {os.path.abspath(SALIDA)}")

def elegir(nombres, mensaje, defecto):
    r = input(f"{mensaje} [Enter = {nombres[defecto]}]: ").strip()
    if r.isdigit() and 1 <= int(r) <= len(nombres):
        return nombres[int(r) - 1]
    return nombres[defecto]

def obtener_datos():
    if len(sys.argv) > 1:
        return leer_archivo(sys.argv[1])
    while True:
        print("\n1) Leer un archivo  2) Capturar datos  3) Datos de ejemplo  4) Salir")
        op = input("Opción: ").strip()
        try:
            if op == "1":
                return leer_archivo(input("Ruta del archivo: "))
            if op == "2":
                return captura_manual()
            if op == "3":
                return datos_ejemplo()
            if op == "4":
                return None
        except Exception as error:
            print(f"No se pudieron leer los datos: {error}")

def main():
    datos = obtener_datos()
    if datos is None:
        return
    nombres = list(datos)
    nx = ny = None
    k = 3
    if len(nombres) > 1:
        print("\nVariables:", ", ".join(f"{i}) {n}" for i, n in enumerate(nombres, 1)))
        nx = elegir(nombres, "Número de la variable X", 0)
        ny = elegir(nombres, "Número de la variable Y", len(nombres) - 1)
        r = input("Número de grupos para clusters [Enter = 3]: ").strip()
        k = int(r) if r.isdigit() and int(r) > 0 else 3
    analizar(datos, nx, ny, k)
    print("\nPRUEBAS")
    for nombre, estado in pruebas():
        print(f"  {nombre}: {estado}")

if __name__ == "__main__":
    main()
