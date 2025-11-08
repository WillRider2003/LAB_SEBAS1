# file: Q2_client.py
"""
Cliente asíncrono para Q2:
- Envía K requests (mezcla de fib/prime/fact) con límite de concurrencia (Semaphore).
- Mide RTT por request y recoge 'compute_time_s' del servidor.
- Calcula estadísticos: media, stdev, p90, p99 (RTT y compute).
- Compara secuencial (concurrency=1) vs concurrente (N) y calcula SpeedUp.
- Busca el umbral de concurrencia antes de degradación.
- Genera CSVs y gráficos para evidencias.

Requisitos:
  pip install matplotlib

Ejecución típica:
  # Paso 1: detectar umbral
  python Q2_client.py discover --host 127.0.0.1 --port 8765

  # Paso 2: benchmarks con K en {200,500,800,1200}
  python Q2_client.py bench --host 127.0.0.1 --port 8765 --out results_q2
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Gráficos (1 figura por gráfico; sin estilos/colores explícitos)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class RequestSpec:
    op: str
    n: int
    request_id: int


@dataclass
class RequestResult:
    request_id: int
    op: str
    n: int
    ok: bool
    error: str
    rtt_s: float
    server_compute_s: float


async def send_request(spec: RequestSpec, host: str, port: int, timeout_s: float) -> RequestResult:
    t0 = time.perf_counter()
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout_s)
        payload = {"op": spec.op, "n": spec.n, "request_id": spec.request_id}
        writer.write((json.dumps(payload) + "\n").encode("utf-8"))
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
        if not line:
            dt = time.perf_counter() - t0
            return RequestResult(spec.request_id, spec.op, spec.n, False, "EmptyResponse", dt, 0.0)
        resp = json.loads(line.decode("utf-8"))
        dt = time.perf_counter() - t0
        ok = bool(resp.get("ok", False))
        err = "" if ok else str(resp.get("error", "ServerError"))
        compute_t = float(resp.get("compute_time_s", 0.0))
        return RequestResult(spec.request_id, spec.op, spec.n, ok, err, dt, compute_t)
    except Exception as e:
        dt = time.perf_counter() - t0
        return RequestResult(spec.request_id, spec.op, spec.n, False, type(e).__name__, dt, 0.0)


def gen_workload(K: int, pattern: str, seed: int = 123) -> List[RequestSpec]:
    random.seed(seed)
    ops = ["fib", "prime", "fact"]
    ns_pool = {
        "fib": [10, 20, 25, 30, 32, 35],          # por qué: evitar números astronómicos de BigInt
        "prime": [100, 500, 1000, 2000, 3000],
        "fact": [50, 100, 150, 200, 250],
    }
    specs: List[RequestSpec] = []
    if pattern == "roundrobin":
        i = 0
        for rid in range(1, K + 1):
            op = ops[i % len(ops)]
            n = random.choice(ns_pool[op])
            specs.append(RequestSpec(op, n, rid))
            i += 1
    else:  # random
        for rid in range(1, K + 1):
            op = random.choice(ops)
            n = random.choice(ns_pool[op])
            specs.append(RequestSpec(op, n, rid))
    return specs


async def run_batch(host: str, port: int, K: int, concurrency: int, timeout_s: float, pattern: str) -> List[RequestResult]:
    sem = asyncio.Semaphore(concurrency)

    async def _task(spec: RequestSpec) -> RequestResult:
        async with sem:
            return await send_request(spec, host, port, timeout_s)

    workload = gen_workload(K, pattern)
    tasks = [asyncio.create_task(_task(spec)) for spec in workload]
    results = await asyncio.gather(*tasks, return_exceptions=False)
    return results


def stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "stdev": float("nan"), "p90": float("nan"), "p99": float("nan"), "count": 0}
    vals = sorted(values)
    n = len(vals)
    def pct(p: float) -> float:
        idx = max(0, min(n - 1, int(round(p * (n - 1)))))
        return vals[idx]
    return {
        "mean": round(statistics.fmean(vals), 6),
        "stdev": round(statistics.pstdev(vals), 6),  # por qué: dispersión poblacional en RTT
        "p90": round(pct(0.90), 6),
        "p99": round(pct(0.99), 6),
        "count": n,
    }


def save_per_request(results: List[RequestResult], path: Path, meta: Dict[str, str]):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "K", "concurrency", "host", "port", "op", "n", "ok", "error", "rtt_s", "server_compute_s"])
        for r in results:
            w.writerow([meta["run_id"], meta["K"], meta["concurrency"], meta["host"], meta["port"],
                        r.op, r.n, r.ok, r.error, round(r.rtt_s, 6), round(r.server_compute_s, 6)])


def save_summary(rows: List[Dict[str, object]], path: Path):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        cols = ["run_id", "K", "mode", "concurrency", "total_time_s",
                "rtt_mean", "rtt_stdev", "rtt_p90", "rtt_p99",
                "comp_mean", "comp_stdev", "comp_p90", "comp_p99",
                "ok_ratio", "errors"]
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        for row in rows:
            w.writerow(row)


def plot_hist(values: List[float], title: str, path: Path):
    fig = plt.figure()
    try:
        plt.hist(values, bins="auto")
        plt.title(title)
        plt.xlabel("Segundos")
        plt.ylabel("Frecuencia")
        plt.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_bars(labels: List[str], totals: List[float], title: str, path: Path):
    fig = plt.figure()
    try:
        plt.bar(labels, totals)
        plt.title(title)
        plt.ylabel("Segundos")
        plt.xticks(rotation=20)
        plt.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


async def discover_capacity(host: str, port: int, timeout_s: float, max_k: int = 1500, step: int = 100) -> int:
    # Medimos baseline con concurrencia 1
    base_results = await run_batch(host, port, K=60, concurrency=1, timeout_s=timeout_s, pattern="roundrobin")
    base_rtt = stats([r.rtt_s for r in base_results if r.ok])["median"] if "median" in stats([r.rtt_s for r in base_results if r.ok]) else statistics.median([r.rtt_s for r in base_results if r.ok]) if any(r.ok for r in base_results) else 0.05
    threshold = None
    for conc in range(step, max_k + 1, step):
        results = await run_batch(host, port, K=conc, concurrency=conc, timeout_s=timeout_s, pattern="roundrobin")
        oks = [r for r in results if r.ok]
        err_rate = 1.0 - (len(oks) / max(1, len(results)))
        med_rtt = statistics.median([r.rtt_s for r in oks]) if oks else float("inf")
        if err_rate > 0.01 or med_rtt > 3 * base_rtt:
            threshold = conc - step
            break
    if threshold is None:
        threshold = max_k
    # margen de seguridad
    return max(1, int(threshold * 0.9))


async def bench(host: str, port: int, outdir: Path, timeout_s: float, pattern: str,
                ks: List[int], capacity_hint: Optional[int]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    per_request_csv = outdir / "client_per_request.csv"
    summary_csv = outdir / "client_summary.csv"
    # Descubrir capacidad si no se provee
    if capacity_hint is None:
        print("Descubriendo umbral de concurrencia…")
        capacity = await discover_capacity(host, port, timeout_s)
        print(f"Umbral recomendado de concurrencia: {capacity}")
    else:
        capacity = capacity_hint

    for K in ks:
        # Secuencial
        run_id_seq = f"K{K}_seq"
        t0 = time.perf_counter()
        seq_results = await run_batch(host, port, K=K, concurrency=1, timeout_s=timeout_s, pattern=pattern)
        total_seq = time.perf_counter() - t0

        save_per_request(seq_results, per_request_csv, meta={"run_id": run_id_seq, "K": str(K), "concurrency": "1",
                                                             "host": host, "port": str(port)})
        rtt_seq = [r.rtt_s for r in seq_results if r.ok]
        comp_seq = [r.server_compute_s for r in seq_results if r.ok]
        rtt_s = stats(rtt_seq); comp_s = stats(comp_seq)
        row_seq = {
            "run_id": run_id_seq, "K": K, "mode": "secuencial", "concurrency": 1,
            "total_time_s": round(total_seq, 6),
            "rtt_mean": rtt_s["mean"], "rtt_stdev": rtt_s["stdev"], "rtt_p90": rtt_s["p90"], "rtt_p99": rtt_s["p99"],
            "comp_mean": comp_s["mean"], "comp_stdev": comp_s["stdev"], "comp_p90": comp_s["p90"], "comp_p99": comp_s["p99"],
            "ok_ratio": round(len(rtt_seq)/max(1,len(seq_results)), 4),
            "errors": len(seq_results) - len(rtt_seq),
        }

        # Concurrente (limitado por umbral y K)
        conc = max(2, min(capacity, K))
        run_id_conc = f"K{K}_conc{conc}"
        t0 = time.perf_counter()
        conc_results = await run_batch(host, port, K=K, concurrency=conc, timeout_s=timeout_s, pattern=pattern)
        total_conc = time.perf_counter() - t0

        save_per_request(conc_results, per_request_csv, meta={"run_id": run_id_conc, "K": str(K), "concurrency": str(conc),
                                                              "host": host, "port": str(port)})
        rtt_conc = [r.rtt_s for r in conc_results if r.ok]
        comp_conc = [r.server_compute_s for r in conc_results if r.ok]
        rtt_c = stats(rtt_conc); comp_c = stats(comp_conc)
        row_conc = {
            "run_id": run_id_conc, "K": K, "mode": "concurrente", "concurrency": conc,
            "total_time_s": round(total_conc, 6),
            "rtt_mean": rtt_c["mean"], "rtt_stdev": rtt_c["stdev"], "rtt_p90": rtt_c["p90"], "rtt_p99": rtt_c["p99"],
            "comp_mean": comp_c["mean"], "comp_stdev": comp_c["stdev"], "comp_p90": comp_c["p90"], "comp_p99": comp_c["p99"],
            "ok_ratio": round(len(rtt_conc)/max(1,len(conc_results)), 4),
            "errors": len(conc_results) - len(rtt_conc),
        }

        # SpeedUp y gráficos de evidencia
        speedup = total_seq / total_conc if total_conc > 0 else float("inf")
        print(f"K={K}: secuencial={total_seq:.3f}s, concurrente(c={conc})={total_conc:.3f}s, SpeedUp={speedup:.2f}x")

        # Guardar resumen
        save_summary([row_seq, row_conc], summary_csv)

        # Histogramas
        plot_hist(rtt_seq, f"RTT secuencial (K={K})", outdir / f"hist_rtt_seq_K{K}.png")
        plot_hist(rtt_conc, f"RTT concurrente (K={K}, c={conc})", outdir / f"hist_rtt_conc_K{K}.png")
        plot_hist(comp_seq, f"Compute time servidor secuencial (K={K})", outdir / f"hist_comp_seq_K{K}.png")
        plot_hist(comp_conc, f"Compute time servidor concurrente (K={K}, c={conc})", outdir / f"hist_comp_conc_K{K}.png")

        # Barras comparación tiempos totales y SpeedUp
        plot_bars(["Secuencial", f"Concurrente c={conc}"],
                  [total_seq, total_conc],
                  f"Tiempos totales K={K} (SpeedUp={speedup:.2f}x)",
                  outdir / f"total_times_K{K}.png")

    print(f"Evidencias guardadas en: {outdir}")


def parse_args():
    p = argparse.ArgumentParser(prog="Q2_client")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("bench", help="Ejecutar benchmarks")
    pb.add_argument("--host", default="127.0.0.1")
    pb.add_argument("--port", type=int, default=8765)
    pb.add_argument("--out", type=str, default="results_q2")
    pb.add_argument("--timeout", type=float, default=10.0)
    pb.add_argument("--pattern", choices=["roundrobin", "random"], default="roundrobin")
    pb.add_argument("--ks", type=int, nargs="+", default=[200, 500, 800, 1200])
    pb.add_argument("--capacity", type=int, default=None, help="Concurrencia a usar (omite 'discover')")

    pd = sub.add_parser("discover", help="Descubrir umbral de concurrencia")
    pd.add_argument("--host", default="127.0.0.1")
    pd.add_argument("--port", type=int, default=8765)
    pd.add_argument("--timeout", type=float, default=10.0)
    pd.add_argument("--max", type=int, default=1500)
    pd.add_argument("--step", type=int, default=100)

    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == "discover":
        cap = asyncio.run(discover_capacity(args.host, args.port, args.timeout, args.max, args.step))
        print(f"Concurrencia recomendada (90% del umbral detectado): {cap}")
    else:
        outdir = Path(args.out).resolve()
        asyncio.run(bench(args.host, args.port, outdir, args.timeout, args.pattern, args.ks, args.capacity))


if __name__ == "__main__":
    main()
