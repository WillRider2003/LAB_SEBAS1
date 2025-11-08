# file: async_wikipedia_benchmark.py
"""
Benchmark asíncrono de requests a Wikipedia.
- Lee links.csv y obtiene URLs.
- Usa aiohttp + asyncio.Queue para hacer requests concurrentes.
- Mide tiempos individuales.
- Calcula media/mediana/desviación estándar para N en {50,100,250,500}.
- Genera histogramas y CSVs de resultados.

Requisitos:
  pip install aiohttp matplotlib

Ejecución:
  python async_wikipedia_benchmark.py --csv links.csv --concurrency 50 --timeout 10 \
      --outdir results --ns 50 100 250 500
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

# Matplotlib: 1 figura por histograma, sin estilos/colores explícitos (requisito)
import matplotlib
matplotlib.use("Agg")  # Para entornos sin display
import matplotlib.pyplot as plt  # noqa: E402

try:
    import aiohttp
except Exception as exc:  # pragma: no cover
    print(
        "Error: falta 'aiohttp'. Instale con 'pip install aiohttp' y vuelva a ejecutar.",
        file=sys.stderr,
    )
    raise


@dataclass
class FetchResult:
    url: str
    status: Optional[int]
    elapsed_s: float
    nbytes: int
    ok: bool
    error: Optional[str] = None


def read_csv(csv_path: str | os.PathLike) -> List[str]:
    """
    Lee links.csv y devuelve una lista de URLs (no vacías).
    Líneas con columnas adicionales: se toma la primera columna como URL.
    """
    urls: List[str] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            url = (row[0] or "").strip()
            if url:
                urls.append(url)
    if not urls:
        raise ValueError("El archivo CSV no contiene URLs válidas.")
    return urls


async def fetch_url(session: aiohttp.ClientSession, url: str, *, timeout_s: float) -> FetchResult:
    """
    Versión asíncrona: hace GET a 'url' con timeout.
    Devuelve tiempos y tamaño de la respuesta. Maneja errores sin lanzar excepciones.
    """
    start = time.perf_counter()
    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with session.get(url, timeout=timeout) as resp:
            content = await resp.read()
            elapsed = time.perf_counter() - start
            return FetchResult(
                url=url,
                status=resp.status,
                elapsed_s=elapsed,
                nbytes=len(content),
                ok=200 <= resp.status < 400,
                error=None,
            )
    except Exception as e:  # por qué: no abortar lote ante fallos individuales
        elapsed = time.perf_counter() - start
        return FetchResult(
            url=url,
            status=None,
            elapsed_s=elapsed,
            nbytes=0,
            ok=False,
            error=type(e).__name__,
        )


async def worker(name: str,
                 queue: asyncio.Queue[str],
                 session: aiohttp.ClientSession,
                 results: List[FetchResult],
                 timeout_s: float) -> None:
    """
    Worker consumidor: procesa URLs de la cola hasta recibir 'None' como señal de parada.
    """
    while True:
        url = await queue.get()
        if url is None:  # type: ignore
            queue.task_done()
            break
        res = await fetch_url(session, url, timeout_s=timeout_s)
        results.append(res)
        queue.task_done()


async def run_batch(urls: List[str],
                    N: int,
                    *,
                    concurrency: int,
                    timeout_s: float,
                    user_agent: str) -> List[FetchResult]:
    """
    Ejecuta un lote de N requests con 'concurrency' workers usando asyncio.Queue.
    """
    urls = urls[:N]
    queue: asyncio.Queue[str] = asyncio.Queue()
    for u in urls:
        queue.put_nowait(u)

    # Señales de parada para los workers
    for _ in range(concurrency):
        queue.put_nowait(None)  # type: ignore

    results: List[FetchResult] = []
    connector = aiohttp.TCPConnector(limit=None, ssl=False)  # por qué: evitar cuellos artificiales
    headers = {"User-Agent": user_agent}

    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        tasks = [
            asyncio.create_task(worker(f"w{i+1}", queue, session, results, timeout_s))
            for i in range(concurrency)
        ]
        await queue.join()
        # Cancelar tareas restantes si las hubiera (deben salir por None)
        for t in tasks:
            if not t.done():
                t.cancel()
        # Recolectar sin propagar CancelledError
        for t in tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass

    # Mantener el orden no es necesario; ya tenemos tiempos individuales.
    return results


def summarize(times: List[float]) -> Dict[str, float]:
    """
    Calcula media, mediana y desviación estándar muestral.
    """
    if not times:
        return {"mean": float("nan"), "median": float("nan"), "stdev": float("nan")}
    mean = statistics.fmean(times)
    median = statistics.median(times)
    stdev = statistics.stdev(times) if len(times) >= 2 else 0.0
    return {
        "mean": round(mean, 6),
        "median": round(median, 6),
        "stdev": round(stdev, 6),
    }


def plot_hist(times: List[float], N: int, outdir: Path) -> Path:
    """
    Genera histograma de tiempos individuales y lo guarda como PNG.
    Restricciones: una figura por gráfico; sin estilos/colores específicos.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure()
    try:
        plt.hist(times, bins="auto")
        plt.title(f"Histograma de tiempos (N={N})")
        plt.xlabel("Tiempo por request (s)")
        plt.ylabel("Frecuencia")
        png_path = outdir / f"hist_N{N}.png"
        plt.savefig(png_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return png_path


def save_results(per_request_rows: List[Dict[str, object]],
                 summary_rows: List[Dict[str, object]],
                 outdir: Path) -> Tuple[Path, Path]:
    """
    Guarda CSV de resultados por request y CSV de resumen por N.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    per_request_csv = outdir / "per_request_times.csv"
    summary_csv = outdir / "summary.csv"

    # Per-request
    if per_request_rows:
        with open(per_request_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["N", "url", "status", "elapsed_s", "nbytes", "ok", "error"],
            )
            writer.writeheader()
            writer.writerows(per_request_rows)

    # Resumen
    if summary_rows:
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["N", "count", "mean_s", "median_s", "stdev_s", "ok_ratio"],
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    return per_request_csv, summary_csv


async def main_async(csv_path: str,
                     outdir: str,
                     ns: List[int],
                     concurrency: int,
                     timeout_s: float,
                     user_agent: str) -> None:
    # Leer URLs
    urls = read_csv(csv_path)

    per_request_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    outdir_path = Path(outdir).resolve()

    for N in ns:
        results = await run_batch(
            urls, N, concurrency=concurrency, timeout_s=timeout_s, user_agent=user_agent
        )
        times = [r.elapsed_s for r in results]
        stats = summarize(times)
        ok_ratio = round(sum(1 for r in results if r.ok) / max(1, len(results)), 4)

        # Guardar filas por request
        for r in results:
            per_request_rows.append({
                "N": N,
                "url": r.url,
                "status": r.status if r.status is not None else "",
                "elapsed_s": round(r.elapsed_s, 6),
                "nbytes": r.nbytes,
                "ok": r.ok,
                "error": r.error or "",
            })

        # Fila resumen
        summary_rows.append({
            "N": N,
            "count": len(results),
            "mean_s": stats["mean"],
            "median_s": stats["median"],
            "stdev_s": stats["stdev"],
            "ok_ratio": ok_ratio,
        })

        # Histograma
        plot_hist(times, N, outdir_path)

    # Guardar CSVs
    save_results(per_request_rows, summary_rows, outdir_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark asíncrono de requests a Wikipedia.")
    p.add_argument("--csv", type=str, default="links.csv", help="Ruta a links.csv")
    p.add_argument("--outdir", type=str, default="results", help="Directorio de salida")
    p.add_argument("--ns", type=int, nargs="+", default=[50, 100, 250, 500],
                   help="Valores de N a ejecutar")
    p.add_argument("--concurrency", type=int, default=50, help="Número de workers concurrentes")
    p.add_argument("--timeout", type=float, default=10.0, help="Timeout total por request (s)")
    p.add_argument("--user-agent", type=str,
                   default="PUCP-AsyncBenchmark/1.0 (+https://wikipedia.org)",
                   help="User-Agent HTTP")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    # por qué: asyncio.run establece y cierra el bucle limpio para cada ejecución
    asyncio.run(
        main_async(
            csv_path=args.csv,
            outdir=args.outdir,
            ns=args.ns,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
            user_agent=args.user_agent,
        )
    )


if __name__ == "__main__":
    main()
