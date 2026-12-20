"""
Nuvens do satelite GOES-19 (ABI) -> Worker.

Para cada hora sinotica (00, 12 e 18 UTC) le a mascara de nuvens e a
temperatura do topo das nuvens (produtos publicos da NOAA, sem conta) e
envia ao Worker so numeros: cobertura em 25 e 50 km e fracao de topo
muito frio. A latitude e a longitude vem do Worker e nunca vao para o log.

Variaveis de ambiente (Secrets do GitHub):
  WORKER_URL       endereco do Worker (sem barra no fim)
  SATELLITE_TOKEN  senha exclusiva dos scripts de satelite
"""
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

BUCKET = "https://noaa-goes19.s3.amazonaws.com"
HORAS_SINOTICAS = (0, 12, 18)
ESPERA_MIN = 12              # a NOAA publica a varredura poucos minutos depois
JANELA_H = 7                 # reprocessa horas sinoticas das ultimas 7 h
SEMIJANELA_PIX = 45          # 45 pixels de ~2 km = 90 km de lado para cada lado
TOPO_FRIO_C = -40.0          # topo mais frio que isso = nuvem muito alta
BAIXA_M = 2000.0             # topo < 2 km acima do solo = nuvem baixa
ALTA_M = 6000.0              # topo >= 6 km acima do solo = nuvem alta
E2 = 0.00669438


def pedir(metodo, url, tentativas=3, **kw):
    ultimo = None
    for i in range(tentativas):
        try:
            r = requests.request(metodo, url, timeout=300, **kw)
            if r.status_code < 500:
                return r
            ultimo = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            ultimo = type(e).__name__
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"falha de rede ({ultimo})")


# ---------- geometria (pura, testavel sem rede) ----------

def pixel_da_estacao(lat, lon, H, req, rpol, lon0, xs, ys):
    """Indices (ix, iy) do pixel que contem a estacao."""
    phi, lam = math.radians(lat), math.radians(lon)
    phic = math.atan((rpol ** 2 / req ** 2) * math.tan(phi))
    rc = rpol / math.sqrt(1 - E2 * math.cos(phic) ** 2)
    sx = H - rc * math.cos(phic) * math.cos(lam - lon0)
    sy = -rc * math.cos(phic) * math.sin(lam - lon0)
    sz = rc * math.sin(phic)
    y = math.atan(sz / sx)
    x = math.asin(-sy / math.sqrt(sx * sx + sy * sy + sz * sz))
    return int(np.argmin(np.abs(xs - x))), int(np.argmin(np.abs(ys - y)))


def latlon_janela(ix, iy, n, H, req, rpol, lon0, xs, ys):
    sx_ = slice(max(ix - n, 0), ix + n + 1)
    sy_ = slice(max(iy - n, 0), iy + n + 1)
    X, Y = np.meshgrid(np.asarray(xs[sx_], dtype=float),
                       np.asarray(ys[sy_], dtype=float))
    a = np.sin(X) ** 2 + np.cos(X) ** 2 * (
        np.cos(Y) ** 2 + (req ** 2 / rpol ** 2) * np.sin(Y) ** 2)
    b = -2 * H * np.cos(X) * np.cos(Y)
    c = H ** 2 - req ** 2
    rs = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    sx = rs * np.cos(X) * np.cos(Y)
    sy = -rs * np.sin(X)
    sz = rs * np.cos(X) * np.sin(Y)
    la = np.degrees(np.arctan((req ** 2 / rpol ** 2) * sz
                              / np.sqrt((H - sx) ** 2 + sy ** 2)))
    lo = np.degrees(lon0 - np.arctan(sy / (H - sx)))
    return sx_, sy_, la, lo


def indices_na_grade(la, lo, H, req, rpol, lon0, xs, ys):
    """Para cada ponto (la, lo) devolve o indice do pixel mais proximo numa
    grade (xs, ys) qualquer. Serve para produtos com resolucao diferente."""
    phi, lam = np.radians(la), np.radians(lo)
    phic = np.arctan((rpol ** 2 / req ** 2) * np.tan(phi))
    rc = rpol / np.sqrt(1 - E2 * np.cos(phic) ** 2)
    sx = H - rc * np.cos(phic) * np.cos(lam - lon0)
    sy = -rc * np.cos(phic) * np.sin(lam - lon0)
    sz = rc * np.sin(phic)
    y = np.arctan(sz / sx)
    x = np.arcsin(-sy / np.sqrt(sx * sx + sy * sy + sz * sz))

    def mais_proximo(v, grade):
        g = np.asarray(grade, dtype=float)
        ordem = np.argsort(g)
        gs = g[ordem]
        i = np.clip(np.searchsorted(gs, v), 1, len(gs) - 1)
        esq = np.abs(v - gs[i - 1]) <= np.abs(gs[i] - v)
        return ordem[np.where(esq, i - 1, i)]

    return mais_proximo(y, ys), mais_proximo(x, xs)


def dist_km(lat0, lon0, la, lo):
    p1, p2 = np.radians(lat0), np.radians(la)
    dphi = p2 - p1
    dl = np.radians(lo - lon0)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def estatisticas(d, bcm, bcm_valido, temp_c, dqf):
    """Todos os arrays tem o mesmo formato do recorte.
    bcm: 1 = nublado; temp_c: topo em Celsius; dqf: 0 = qualidade boa."""
    res = {}
    for raio in (25, 50):
        sel = (d <= raio) & bcm_valido
        res[f"cloud_frac_{raio}km"] = (
            round(float(np.mean(bcm[sel] == 1)), 3) if sel.any() else None)
        res[f"_n{raio}"] = int(sel.sum())

    sel50 = (d <= 50) & bcm_valido
    cold = None
    min_top = None
    boas = None
    if temp_c is not None and sel50.any():
        bons = (d <= 50) & np.isfinite(temp_c) & (dqf == 0)
        boas = int(bons.sum())
        # fracao em relacao a TODOS os pixels validos do recorte, so com
        # pixels de qualidade boa (qualidade ruim inventa topo de -90 C).
        cold = round(float(np.sum(bons & (temp_c < TOPO_FRIO_C))
                           / sel50.sum()), 3)
        if boas:
            min_top = round(float(temp_c[bons].min()), 1)
    res["cold_top_frac_50km"] = cold
    res["min_top_temp_c"] = min_top
    res["_boas"] = boas
    return res


def camadas(d, bcm, bcm_valido, ht_m, dqf_ht, altitude_m, cloud_frac_25):
    """Fracao do ceu (0..1) com nuvem baixa/media/alta em 25 km.
    ht_m: altura do topo (m acima do mar). Usa pixels nublados com altura
    valida (qualidade boa ou degradada). Retorna None se nao houver."""
    sel = ((d <= 25) & bcm_valido & (bcm == 1) & np.isfinite(ht_m)
           & (dqf_ht <= 1))
    n = int(sel.sum())
    if n < 5 or cloud_frac_25 is None:
        return None
    agl = ht_m[sel] - altitude_m
    baixa = agl < BAIXA_M
    alta = agl >= ALTA_M
    media = ~baixa & ~alta
    topo_baixas = float(np.median(agl[baixa])) if baixa.any() else None
    return {
        "low": round(cloud_frac_25 * float(baixa.mean()), 3),
        "mid": round(cloud_frac_25 * float(media.mean()), 3),
        "high": round(cloud_frac_25 * float(alta.mean()), 3),
        "low_top_m": None if topo_baixas is None else round(topo_baixas),
        "n_h": n,
    }


# ---------- NOAA ----------

def listar(produto, t):
    prefixo = f"{produto}/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
    r = pedir("GET", f"{BUCKET}/?list-type=2&prefix={prefixo}")
    r.raise_for_status()
    raiz = ET.fromstring(r.content)
    ns = {"s": raiz.tag.split("}")[0].strip("{")}
    return [k.text for k in raiz.findall("s:Contents/s:Key", ns)]


def tempo_do_arquivo(chave):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", chave)
    a, d, h, mi, s = map(int, m.groups())
    return datetime(a, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=d - 1, hours=h, minutes=mi, seconds=s)


def arquivo_da_hora(produto, hora):
    """Arquivo cuja varredura comeca na hora cheia (ate 5 min depois)."""
    melhor = None
    for k in listar(produto, hora):
        dt = abs((tempo_do_arquivo(k) - hora).total_seconds())
        if dt <= 300 and (melhor is None or dt < melhor[0]):
            melhor = (dt, k)
    return melhor[1] if melhor else None


def abrir(chave):
    import netCDF4
    r = pedir("GET", f"{BUCKET}/{chave}")
    r.raise_for_status()
    return netCDF4.Dataset("mem.nc", memory=r.content)


def processar_hora(hora, lat0, lon0, altitude_m=0.0):
    k_mask = arquivo_da_hora("ABI-L2-ACMF", hora)
    if not k_mask:
        print(f"  {hora:%d/%m %H}Z: mascara de nuvens ainda nao publicada")
        return None

    ds = abrir(k_mask)
    p = ds.variables["goes_imager_projection"]
    H = p.perspective_point_height + p.semi_major_axis
    req, rpol = p.semi_major_axis, p.semi_minor_axis
    lon0_sat = math.radians(p.longitude_of_projection_origin)
    xs = np.asarray(ds.variables["x"][:], dtype=float)
    ys = np.asarray(ds.variables["y"][:], dtype=float)
    ix, iy = pixel_da_estacao(lat0, lon0, H, req, rpol, lon0_sat, xs, ys)
    sx, sy, la, lo = latlon_janela(
        ix, iy, SEMIJANELA_PIX, H, req, rpol, lon0_sat, xs, ys)
    d = dist_km(lat0, lon0, la, lo)

    bcm_m = np.ma.array(ds.variables["BCM"][sy, sx])
    bcm_valido = ~np.ma.getmaskarray(bcm_m)
    bcm = np.ma.filled(bcm_m, 0).astype(float)
    # O Worker exige segundos = 0; a NOAA grava o inicio com segundos (ex.: 12:00:20).
    inicio = tempo_do_arquivo(k_mask).replace(second=0, microsecond=0)
    ds.close()

    temp_c = dqf = None
    k_temp = arquivo_da_hora("ABI-L2-ACHTF", hora)
    if k_temp:
        ds2 = abrir(k_temp)
        t_m = np.ma.array(ds2.variables["TEMP"][sy, sx])
        temp_c = np.ma.filled(t_m.astype(float), np.nan) - 273.15
        dqf = np.ma.filled(np.ma.array(ds2.variables["DQF"][sy, sx]), 3)
        ds2.close()
    else:
        print(f"  {hora:%d/%m %H}Z: temperatura do topo ainda nao publicada "
              "(envia so a cobertura; a proxima rodada completa)")

    # altura do topo (para separar nuvens baixas, medias e altas)
    ht_m = dqf_ht = None
    k_ht = arquivo_da_hora("ABI-L2-ACHAF", hora)
    if k_ht:
        ds3 = abrir(k_ht)
        if "HT" in ds3.variables:
            # este produto pode ter resolucao diferente da mascara:
            # usa a grade dele, ponto a ponto
            p3 = ds3.variables["goes_imager_projection"]
            H3 = p3.perspective_point_height + p3.semi_major_axis
            xs3 = np.asarray(ds3.variables["x"][:], dtype=float)
            ys3 = np.asarray(ds3.variables["y"][:], dtype=float)
            iy3, ix3 = indices_na_grade(
                la, lo, H3, p3.semi_major_axis, p3.semi_minor_axis,
                math.radians(p3.longitude_of_projection_origin), xs3, ys3)
            y0, y1 = int(iy3.min()), int(iy3.max()) + 1
            x0, x1 = int(ix3.min()), int(ix3.max()) + 1
            h_bloco = np.ma.array(ds3.variables["HT"][y0:y1, x0:x1])
            q_bloco = np.ma.array(ds3.variables["DQF"][y0:y1, x0:x1])
            h_m = h_bloco[iy3 - y0, ix3 - x0]
            ht_m = np.ma.filled(h_m.astype(float), np.nan)
            dqf_ht = np.ma.filled(q_bloco[iy3 - y0, ix3 - x0], 3)
        else:
            print("  produto de altura sem a variavel HT: "
                  + ", ".join(sorted(ds3.variables.keys())[:12]))
        ds3.close()
    else:
        print(f"  {hora:%d/%m %H}Z: altura do topo ainda nao publicada "
              "(a proxima rodada completa)")

    est = estatisticas(d, bcm, bcm_valido, temp_c, dqf)
    if est["cloud_frac_25km"] is None:
        print(f"  {hora:%d/%m %H}Z: sem pixels validos")
        return None

    det = {"pix25": est["_n25"], "pix50": est["_n50"],
           "pix_topo_bom": est["_boas"]}
    if ht_m is not None:
        cam = camadas(d, bcm, bcm_valido, ht_m, dqf_ht, altitude_m,
                      est["cloud_frac_25km"])
        if cam:
            det.update(cam)

    return {
        "scan_start_utc": inicio.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        "cloud_frac_25km": est["cloud_frac_25km"],
        "cloud_frac_50km": est["cloud_frac_50km"],
        "cold_top_frac_50km": est["cold_top_frac_50km"],
        "min_top_temp_c": est["min_top_temp_c"],
        "details": det,
    }


def horas_alvo(agora):
    alvo = []
    h = (agora - timedelta(minutes=ESPERA_MIN)).replace(
        minute=0, second=0, microsecond=0)
    limite = agora - timedelta(hours=JANELA_H)
    while h >= limite - timedelta(hours=1):
        if h.hour in HORAS_SINOTICAS and h >= limite - timedelta(hours=1):
            alvo.append(h)
        h -= timedelta(hours=1)
    return alvo


def main():
    url = os.environ.get("WORKER_URL", "").rstrip("/")
    token = os.environ.get("SATELLITE_TOKEN", "")
    if not url or not token:
        print("Faltam os Secrets WORKER_URL e SATELLITE_TOKEN.")
        return 1
    cab = {"Authorization": f"Bearer {token}"}

    r = pedir("GET", f"{url}/api/satellite/status", headers=cab)
    if r.status_code != 200:
        print(f"Worker recusou o status (HTTP {r.status_code}).")
        return 1
    st = r.json()
    lat0, lon0 = st.get("latitude"), st.get("longitude")
    if lat0 is None or lon0 is None:
        print("O Worker nao informou as coordenadas da estacao.")
        return 1
    print(f"::add-mask::{lat0}")
    print(f"::add-mask::{lon0}")
    altitude = float(st.get("altitude_m") or 0.0)

    agora = datetime.now(timezone.utc)
    horas = horas_alvo(agora)
    if not horas:
        print("Nenhuma hora sinotica (00/12/18 UTC) recente para processar.")
        return 0

    enviados = 0
    for hora in sorted(horas):
        corpo = processar_hora(hora, float(lat0), float(lon0), altitude)
        if corpo is None:
            continue
        r = pedir("POST", f"{url}/api/satellite/cloud", headers=cab, json=corpo)
        if r.status_code != 200:
            print(f"Worker recusou a varredura (HTTP {r.status_code}).")
            return 1
        enviados += 1
        print(f"  {hora:%d/%m %H}Z enviado: cobertura 25 km "
              f"{corpo['cloud_frac_25km']}, topo frio {corpo['cold_top_frac_50km']}")
    print(f"Varreduras enviadas: {enviados}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
