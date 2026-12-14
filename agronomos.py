"""
AquaVita · agrônomos perto do produtor (09/12/2026).

buscar("Mongaguá, SP") -> lista de até 5 contatos PROFISSIONAIS: nome, endereço, telefone, link do WhatsApp, site.
O relatório em PDF usa essa lista (relatorio.py). Se nada for encontrado, devolve [] e o PDF mostra orientação geral.

Duas fontes, nesta ordem:
  1. Google Places API (oficial, precisa do Segredo GOOGLE_MAPS_API_KEY). Mais completa e confiável.
  2. Raspagem de páginas públicas (sem chave): busca no DuckDuckGo e lê as páginas de empresas/consultorias
     (links tel:, wa.me, api.whatsapp.com e telefones escritos no texto). Respeita o robots.txt de cada site.

WhatsApp: "confirmado" quando o site/ficha tem um link de WhatsApp; "provável" quando o número é de celular
(9 dígitos, começa com 9), porque quase todo celular brasileiro tem WhatsApp, mas isso não é garantido.

Só entram contatos comerciais públicos (consultorias, agropecuárias, escritórios). Nada é salvo em disco:
o resultado fica em memória por 24 h para não repetir a busca. Dados do Google: © Google Maps.
"""
import os, re, time, threading, urllib.parse, urllib.robotparser
from concurrent.futures import ThreadPoolExecutor

import requests

UA = "AquaVitaBot/1.0 (projeto academico; triagem de folhas; contato: grupo AquaVita)"
TEMPO_PAGINA = 6
MAX_CONTATOS = 5
_CACHE, _TRAVA, _ROBOTS, _BUSCA = {}, threading.Lock(), {}, threading.Lock()
VALIDADE = 24 * 3600

# sites que não servem como "contato de agrônomo": redes sociais, buscadores, notícias, governo, lojas, vagas
BLOQUEADOS = ("google.", "facebook.", "instagram.", "youtube.", "wikipedia.", "linkedin.", "twitter.", "x.com", "tiktok.",
              "mercadolivre.", "olx.", "indeed.", "catho.", "infojobs.", "glassdoor.", "pinterest.", "reddit.", "gov.br",
              "jusbrasil.", "reclameaqui.", "tripadvisor.", "duckduckgo.", "bing.", "yahoo.", "cnpj.", "casadosdados.",
              "econodata.", "telelistas.", "apontador.", "guiamais.", "solutudo.", "g1.globo", "uol.com", "terra.com")

RE_TEL = re.compile(r"(?<![\d.])(?:\+?55[\s.-]?)?\(?([1-9][1-9])\)?[\s.-]?(9\d{4}|[2-5]\d{3})[\s.-]?(\d{4})(?![\d])")
RE_WA = re.compile(r"(?:wa\.me/|api\.whatsapp\.com/send/?\?(?:[^\"'>\s]*?&(?:amp;)?)?phone=|web\.whatsapp\.com/send/?\?(?:[^\"'>\s]*?&(?:amp;)?)?phone=|whatsapp://send\?phone=)\+?(\d{10,13})")


# ----------------------------------------------------------------------------- telefones
def _normalizar(ddd, resto1, resto2):
    return f"{ddd}{resto1}{resto2}"


def formatar_telefone(digitos):
    """'13991234567' -> '(13) 99123-4567'. Aceita com ou sem 55."""
    d = re.sub(r"\D", "", str(digitos or ""))
    if len(d) in (12, 13) and d.startswith("55"):
        d = d[2:]
    if len(d) == 11:
        return f"({d[:2]}) {d[2:7]}-{d[7:]}"
    if len(d) == 10:
        return f"({d[:2]}) {d[2:6]}-{d[6:]}"
    return ""


def digitos_nacionais(texto):
    """Só os dígitos com DDD (10 ou 11), sem o 55. '' se não for um telefone brasileiro plausível."""
    d = re.sub(r"\D", "", str(texto or ""))
    if len(d) in (12, 13) and d.startswith("55"):
        d = d[2:]
    if len(d) not in (10, 11) or d[0] == "0" or d[1] == "0":
        return ""
    if len(d) == 11 and d[2] != "9":
        return ""
    if len(d) == 10 and d[2] not in "2345":
        return ""
    return d


def eh_celular(d):
    return len(d) == 11 and d[2] == "9"


def link_whatsapp(d):
    return f"https://wa.me/55{d}"


def achar_telefones(html):
    """Devolve (telefones_na_ordem, whatsapps_confirmados) com dígitos nacionais, sem repetir."""
    tels, zaps = [], []
    for m in RE_WA.finditer(html):
        d = digitos_nacionais(m.group(1))
        if d and d not in zaps:
            zaps.append(d)
    for m in re.finditer(r"href=[\"']tel:([^\"']+)", html, re.I):
        d = digitos_nacionais(urllib.parse.unquote(m.group(1)))
        if d and d not in tels:
            tels.append(d)
    texto = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    texto = re.sub(r"<[^>]+>", " ", texto)
    for m in RE_TEL.finditer(texto):
        d = digitos_nacionais(m.group(1) + m.group(2) + m.group(3))
        if d and d not in tels:
            tels.append(d)
    return tels, zaps


# ----------------------------------------------------------------------------- fonte 1: Google Places
def _google(cidade_uf, chave):
    campos = "places.displayName,places.formattedAddress,places.nationalPhoneNumber,places.internationalPhoneNumber,places.websiteUri,places.businessStatus"
    achados = []
    for consulta in (f"engenheiro agrônomo em {cidade_uf}", f"consultoria agronômica em {cidade_uf}",
                     f"assistência técnica agrícola em {cidade_uf}"):
        try:
            r = requests.post("https://places.googleapis.com/v1/places:searchText",
                              headers={"X-Goog-Api-Key": chave, "X-Goog-FieldMask": campos, "Content-Type": "application/json"},
                              json={"textQuery": consulta, "languageCode": "pt-BR", "regionCode": "BR", "pageSize": 10}, timeout=10)
            r.raise_for_status()
        except Exception:
            continue
        for p in r.json().get("places", []):
            if p.get("businessStatus") not in (None, "OPERATIONAL"):
                continue
            d = digitos_nacionais(p.get("nationalPhoneNumber") or p.get("internationalPhoneNumber"))
            nome = (p.get("displayName") or {}).get("text")
            if nome and d:
                achados.append({"nome": nome, "endereco": p.get("formattedAddress", ""), "telefone": d,
                                "whatsapp": d if eh_celular(d) else "", "whatsapp_confirmado": False,
                                "site": p.get("websiteUri", ""), "fonte": "Google Maps"})
    return achados


# ----------------------------------------------------------------------------- fonte 2: raspagem
def _pode(url):
    """Respeita o robots.txt do site. Se não conseguir ler, considera permitido só para a página inicial."""
    p = urllib.parse.urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    rp = _ROBOTS.get(base)
    if rp is None:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": UA}, timeout=4)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except Exception:
            rp.parse([])
        _ROBOTS[base] = rp
    return rp.can_fetch(UA, url)


def _baixar(url):
    if not _pode(url):
        return ""
    try:
        r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "pt-BR,pt;q=0.9"}, timeout=TEMPO_PAGINA)
        if r.status_code == 200 and "html" in r.headers.get("content-type", "html"):
            r.encoding = r.apparent_encoding if r.encoding in (None, "ISO-8859-1") else r.encoding
            return r.text[:600_000]
    except Exception:
        pass
    return ""


def _resultados_ddg(consulta):
    """URLs dos resultados da busca (DuckDuckGo, versão só HTML)."""
    try:
        r = requests.post("https://html.duckduckgo.com/html/", data={"q": consulta, "kl": "br-pt"},
                          headers={"User-Agent": "Mozilla/5.0 (compatible; AquaVitaBot/1.0)"}, timeout=10)
        r.raise_for_status()
    except Exception:
        return []
    urls = []
    for href in re.findall(r'class="result__a"[^>]*href="([^"]+)"', r.text):
        if "uddg=" in href:
            href = urllib.parse.unquote(href.split("uddg=", 1)[1].split("&", 1)[0])
        if href.startswith("//"):
            href = "https:" + href
        host = urllib.parse.urlparse(href).netloc.lower()
        if href.startswith("http") and host and not any(b in host for b in BLOQUEADOS) and href not in urls:
            urls.append(href)
    return urls


def _titulo(html, url):
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else ""
    t = re.split(r"\s[|\-–—·»]\s", t)[0].strip() if t else ""
    t = re.sub(r"&amp;", "&", t)
    return (t[:70] or urllib.parse.urlparse(url).netloc.replace("www.", ""))


def _ler_site(url):
    """Lê a página inicial e, se faltar telefone, a página de contato."""
    html = _baixar(url)
    if not html:
        return None
    tels, zaps = achar_telefones(html)
    if not tels and not zaps:
        for achado in re.findall(r"href=[\"']([^\"'#]*contat[^\"'#]*)", html, re.I)[:1]:
            html2 = _baixar(urllib.parse.urljoin(url, achado))
            t2, z2 = achar_telefones(html2)
            tels, zaps = tels + t2, zaps + z2
    if not tels and not zaps:
        return None
    principal = tels[0] if tels else zaps[0]
    zap = zaps[0] if zaps else (principal if eh_celular(principal) else "")
    return {"nome": _titulo(html, url), "endereco": "", "telefone": principal, "whatsapp": zap,
            "whatsapp_confirmado": bool(zaps), "site": url, "fonte": "site público"}


def _raspar(cidade_uf):
    cidade = cidade_uf.split(",")[0]
    urls = []
    for consulta in (f"engenheiro agrônomo {cidade_uf} contato telefone whatsapp",
                     f"consultoria agronômica {cidade_uf} contato", f"agrônomo {cidade} assistência técnica morango hortaliças"):
        for u in _resultados_ddg(consulta):
            if u not in urls:
                urls.append(u)
        time.sleep(1.0)                               # educado com o buscador
    with ThreadPoolExecutor(max_workers=4) as ex:
        lidos = list(ex.map(_ler_site, urls[:12]))
    return [x for x in lidos if x]


# ----------------------------------------------------------------------------- função principal
def _juntar(achados):
    """Tira repetidos (mesmo telefone ou mesmo site), prefere quem tem WhatsApp confirmado, corta em MAX_CONTATOS."""
    vistos, saida = set(), []
    for a in sorted(achados, key=lambda x: (not x["whatsapp_confirmado"], not x["whatsapp"], x["fonte"] != "Google Maps")):
        host = urllib.parse.urlparse(a["site"]).netloc.replace("www.", "") if a["site"] else ""
        if a["telefone"] in vistos or (host and host in vistos):
            continue
        vistos.add(a["telefone"])
        if host:
            vistos.add(host)
        saida.append({**a, "telefone_fmt": formatar_telefone(a["telefone"]),
                      "whatsapp_link": link_whatsapp(a["whatsapp"]) if a["whatsapp"] else ""})
        if len(saida) >= MAX_CONTATOS:
            break
    return saida


def buscar(cidade_uf, chave_google=None):
    """cidade_uf = 'Cidade, UF'. Devolve lista de dicts (pode ser vazia). Nunca levanta erro."""
    if not cidade_uf:
        return []
    chave_google = chave_google or os.environ.get("GOOGLE_MAPS_API_KEY", "")
    def _no_cache():
        with _TRAVA:
            hit = _CACHE.get(cidade_uf)
            return hit[1] if hit and time.time() - hit[0] < VALIDADE else None

    if _no_cache() is not None:
        return _no_cache()
    with _BUSCA:                                      # uma busca por vez; quem chega depois pega do cache
        if _no_cache() is not None:
            return _no_cache()
        achados = []
        try:
            if chave_google:
                achados = _google(cidade_uf, chave_google)
            if len(achados) < 3:
                achados += _raspar(cidade_uf)
        except Exception:
            pass
        resultado = _juntar(achados)
        with _TRAVA:
            _CACHE[cidade_uf] = (time.time(), resultado)
        return resultado
