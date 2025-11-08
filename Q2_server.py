# file: Q2_server.py
"""
Servidor asíncrono (TCP) para operaciones: Fib(N), Fact(N), Prime(N).
- Protocolo JSONL (un JSON por línea).
- Computo CPU-bound en 'asyncio.to_thread' para no bloquear el bucle.
- Mide 'compute_time_s' interno y lo devuelve al cliente.
- Log opcional a CSV para evidencia.

Ejecución:
  python Q2_server.py --host 127.0.0.1 --port 8765 --log server_logs.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class ServerConfig:
    host: str
    port: int
    log_path: Optional[Path]


# ---- Cálculos (sin I/O) ------------------------------------------------------

def fib_iter(n: int) -> int:
    if n < 0:
        raise ValueError("N debe ser >= 0")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fact_iter(n: int) -> int:
    if n < 0:
        raise ValueError("N debe ser >= 0")
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res


def nth_prime_sieve(n: int) -> int:
    if n <= 0:
        raise ValueError("N debe ser >= 1")
    if n == 1:
        return 2
    # Cota superior por PNT; ajustamos para n pequeño
    if n < 6:
        bound = 15
    else:
        ln = math.log
        bound = int(n * (ln(n) + ln(ln(n)))) + 10
    # Sieve
    sieve = bytearray(b"\x01") * (bound + 1)
    sieve[0:2] = b"\x00\x00"
    p = 2
    while p * p <= bound:
        if sieve[p]:
            step = p
            start = p * p
            sieve[start:bound + 1:step] = b"\x00" * ((bound - start) // step + 1)
        p += 1
    count = 0
    for i in range(2, bound + 1):
        if sieve[i]:
            count += 1
            if count == n:
                return i
    # En caso patológico, ampliamos y repetimos (raro para n moderado)
    return nth_prime_sieve(n + 1)  # por qué: fallback sencillo


def compute(op: str, n: int) -> int:
    if op == "fib":
        return fib_iter(n)
    if op == "fact":
        return fact_iter(n)
    if op == "prime":
        return nth_prime_sieve(n)
    raise ValueError(f"Operación no soportada: {op}")


# ---- Servidor ---------------------------------------------------------------

async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, cfg: ServerConfig):
    peer = writer.get_extra_info("peername")
    while True:
        try:
            line = await reader.readline()
            if not line:
                break
            try:
                req = json.loads(line.decode("utf-8"))
                op = str(req.get("op", "")).lower()
                n = int(req.get("n", -1))
                req_id = req.get("request_id", None)
            except Exception as e:
                resp = {"ok": False, "error": f"BadRequest:{type(e).__name__}", "result": None, "compute_time_s": 0.0, "request_id": None}
                writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                await writer.drain()
                continue

            t0 = time.perf_counter()
            try:
                # Offload CPU para no bloquear el loop
                result = await asyncio.to_thread(compute, op, n)
                ok = True
                err = None
            except Exception as e:
                result = None
                ok = False
                err = f"{type(e).__name__}: {e}"
            compute_time = time.perf_counter() - t0

            resp = {
                "ok": ok,
                "result": result,
                "error": err,
                "compute_time_s": round(compute_time, 6),
                "request_id": req_id,
            }
            writer.write((json.dumps(resp) + "\n").encode("utf-8"))
            await writer.drain()

            # Log mínimo para evidencia (opcional)
            if cfg.log_path is not None:
                await asyncio.to_thread(_append_log, cfg.log_path, op, n, compute_time, ok, err)

        except ConnectionResetError:
            break
        except Exception:
            break
    try:
        writer.close()
        await writer.wait_closed()
    except Exception:
        pass


def _append_log(path: Path, op: str, n: int, compute_time: float, ok: bool, error: Optional[str]):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts", "op", "n", "compute_time_s", "ok", "error"])
        w.writerow([time.time(), op, n, round(compute_time, 6), ok, error or ""])


async def main_async(host: str, port: int, log: Optional[str]):
    cfg = ServerConfig(host=host, port=port, log_path=Path(log).resolve() if log else None)
    server = await asyncio.start_server(lambda r, w: handle_client(r, w, cfg), host, port)
    addrs = ", ".join(str(sock.getsockname()) for sock in server.sockets or [])
    print(f"Servidor escuchando en: {addrs}")
    async with server:
        await server.serve_forever()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log", type=str, default="server_logs.csv")
    return p.parse_args()


def main():
    args = parse_args()
    asyncio.run(main_async(args.host, args.port, args.log))


if __name__ == "__main__":
    main()