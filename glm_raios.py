"""
Raios do satelite GOES-19 (GLM) -> Worker.

Le os arquivos publicos de 20 s da NOAA (sem conta), conta os raios perto
da estacao em blocos de 10 minutos e envia so os numeros ao Worker.
A latitude e a longitude vem do proprio Worker (nao ficam neste
repositorio) e nunca sao escritas no log.

Variaveis de ambiente (Secrets do GitHub):
  WORKER_URL       endereco do Worker (sem barra no fim)
  SATELLITE_TOKEN  senha exclusiva deste script
"""
import io
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

BUCKET = "https://noaa-goes19.s3.amazonaws.com"   # GOES-19 = GOES-East
PRODUTO = "GLM-L2-LCFA"

BLOCO_MIN = 10
ARQUIVOS_POR_BLOCO = 30        # arquivos de 20 s em 10 min
MIN_ARQUIVOS_BLOCO = 20        # abaixo disso o bloco e considerado incompleto
ATRASO_MIN = 6                 # so processa blocos que terminaram ha 6 min
REPROCESSAR_MIN = 20           # refaz os ultimos blocos (chegada tardia)
JANELA_INICIAL_H = 12          # primeira execucao / apos parada longa
MAX_BLOCOS_POR_ENVIO = 90
THREADS = 8


def pedir(metodo, url, tentativas=3, **kw):
    """HTTP com repeticao. Nunca escreve a URL no log."""
    ultimo = None
    for i in range(tentativas):
        try:
            r = requests.request(metodo, url, timeout=90, **kw)
            if r.status_code < 500:
                return r
            ultimo = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            ultimo = type(e).__name__
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"falha de rede ({ultimo})")


def km(lat0, lon0, lat, lon):
    r = 6371.0
    p1, p2 = np.radians(lat0), np.radians(lat)
    dphi = p2 - p1
    dl = np.radians(lon) - np.radians(lon0)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def listar_hora(t):
    prefixo = f"{PRODUTO}/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    chaves, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefixo}"
        if token:
            url += f"&continuation-token={requests.utils.quote(token)}"
        r = pedir("GET", url)
        r.raise_for_status()
        raiz = ET.fromstring(r.content)
        ns = {"s": raiz.tag.split("}")[0].strip("{")}
        chaves += [k.text for k in raiz.findall("s:Contents/s:Key", ns)]
        cont = raiz.find("s:NextContinuationToken", ns)
        if cont is None:
            break
        token = cont.text
    return chaves


def tempo_do_arquivo(chave):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", chave)
    a, d, h, mi, s = map(int, m.groups())
    return datetime(a, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=d - 1, hours=h, minutes=mi, seconds=s)


def ler_flashes(conteudo):
    """(lat, lon) de todos os raios do arquivo."""
    import h5py
    with h5py.File(io.BytesIO(conteudo), "r") as f:
        def pega(nome):
            d = f[nome]
            v = d[...].astype("float64")
            if "scale_factor" in d.attrs:
                v = v * float(np.ravel(d.attrs["scale_factor"])[0])
            if "add_offset" in d.attrs:
                v = v + float(np.ravel(d.attrs["add_offset"])[0])
            return v
        if "flash_lat" not in f:
            return np.array([]), np.array([])
        lat, lon = pega("flash_lat"), pega("flash_lon")
    ok = (np.isfinite(lat) & np.isfinite(lon)
          & (np.abs(lat) <= 90) & (np.abs(lon) <= 180))
    return lat[ok], lon[ok]


def baixar(chave):
    r = pedir("GET", f"{BUCKET}/{chave}")
    r.raise_for_status()
    lat, lon = ler_flashes(r.content)
    return chave, lat, lon


def piso_bloco(t):
    return t.replace(minute=t.minute - t.minute % BLOCO_MIN,
                     second=0, microsecond=0)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:00.000Z")


def main():
    url = os.environ.get("WORKER_URL", "").rstrip("/")
    token = os.environ.get("SATELLITE_TOKEN", "")
    if not url or not token:
        print("Faltam os Secrets WORKER_URL e SATELLITE_TOKEN.")
        return 1
    cab = {"Authorization": f"Bearer {token}"}

    # 1) estado e coordenadas (vindos do Worker)
    r = pedir("GET", f"{url}/api/satellite/status", headers=cab)
    if r.status_code != 200:
        print(f"Worker recusou o status (HTTP {r.status_code}).")
        return 1
    st = r.json()
    lat0, lon0 = st.get("latitude"), st.get("longitude")
    if lat0 is None or lon0 is None:
        print("O Worker nao informou as coordenadas da estacao.")
        return 1
    # esconde as coordenadas caso algo seja impresso por engano
    print(f"::add-mask::{lat0}")
    print(f"::add-mask::{lon0}")

    agora = datetime.now(timezone.utc)
    fim_bloco = piso_bloco(agora - timedelta(minutes=ATRASO_MIN + BLOCO_MIN))
    ultimo_fim = fim_bloco + timedelta(minutes=BLOCO_MIN)   # fim do ultimo bloco elegivel
    inicio_min = piso_bloco(agora - timedelta(hours=JANELA_INICIAL_H))

    ultimo = st.get("last_lightning_block_utc")
    if ultimo:
        t = datetime.strptime(ultimo, "%Y-%m-%dT%H:%M:%S.%fZ").replace(
            tzinfo=timezone.utc)
        inicio = max(inicio_min, t - timedelta(minutes=REPROCESSAR_MIN))
    else:
        inicio = inicio_min

    blocos = []
    b = inicio
    while b <= fim_bloco:
        blocos.append(b)
        b += timedelta(minutes=BLOCO_MIN)
    if not blocos:
        print("Nada novo para processar.")
        return 0
    print(f"Blocos a processar: {len(blocos)} "
          f"({blocos[0]:%d/%m %H:%M} a {blocos[-1]:%d/%m %H:%M} UTC)")

    # 2) lista os arquivos de cada hora envolvida
    chaves, h = [], blocos[0].replace(minute=0)
    while h <= blocos[-1]:
        chaves += listar_hora(h)
        h += timedelta(hours=1)
    ini, fim = blocos[0], blocos[-1] + timedelta(minutes=BLOCO_MIN)
    chaves = [k for k in chaves if ini <= tempo_do_arquivo(k) < fim]
    por_bloco = {}
    for k in chaves:
        por_bloco.setdefault(piso_bloco(tempo_do_arquivo(k)), []).append(k)
    print(f"Arquivos GLM: {len(chaves)}")
    if not chaves:
        print("Nenhum arquivo ainda (a NOAA publica com poucos minutos de atraso).")
        return 0

    # 3) baixa e conta
    with ThreadPoolExecutor(THREADS) as ex:
        lidos = list(ex.map(baixar, chaves))
    flashes = {}
    for chave, lat, lon in lidos:
        flashes.setdefault(piso_bloco(tempo_do_arquivo(chave)), []).append(
            (lat, lon))

    enviar = []
    for b in blocos:
        n = len(por_bloco.get(b, []))
        if n < MIN_ARQUIVOS_BLOCO:
            print(f"  {b:%H:%M} incompleto ({n}/{ARQUIVOS_POR_BLOCO} arquivos), pulado")
            continue
        lats = np.concatenate([x[0] for x in flashes[b]]) if flashes.get(b) else np.array([])
        lons = np.concatenate([x[1] for x in flashes[b]]) if flashes.get(b) else np.array([])
        if lats.size:
            d = km(lat0, lon0, lats, lons)
            # flashes_20km guarda a contagem ate 25 km (nome historico).
            f20, f50, f100 = (int((d <= x).sum()) for x in (25, 50, 100))
            perto = float(d[d <= 100].min()) if f100 else None
        else:
            f20 = f50 = f100 = 0
            perto = None
        enviar.append({
            "block_start_utc": iso(b),
            "flashes_20km": f20, "flashes_50km": f50, "flashes_100km": f100,
            "nearest_km": None if perto is None else round(perto, 1),
        })

    # 4) envia ao Worker
    total = 0
    for i in range(0, len(enviar), MAX_BLOCOS_POR_ENVIO):
        parte = enviar[i:i + MAX_BLOCOS_POR_ENVIO]
        r = pedir("POST", f"{url}/api/satellite/lightning",
                  headers=cab, json={"blocks": parte})
        if r.status_code != 200:
            print(f"Worker recusou os blocos (HTTP {r.status_code}).")
            return 1
        total += r.json().get("saved", 0)
    com_raio = sum(1 for e in enviar if e["flashes_100km"] > 0)
    print(f"Enviados {total} blocos ({com_raio} com raios ate 100 km).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
