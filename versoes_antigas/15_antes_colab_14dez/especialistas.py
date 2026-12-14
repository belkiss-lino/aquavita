"""
AquaVita · especialistas perto do produtor (web scraping), usado só no relatório da folha doente.

1) Local: a cidade do app ('Cidade, UF'). Se o produtor usou o GPS, a posição aproximada vira cidade
   pelo Nominatim (OpenStreetMap).
2) Busca na web (biblioteca ddgs) por agrônomos e consultorias na cidade e, se faltar, no estado.
3) Abre cada página e só aceita contato publicado nela: link de WhatsApp ou celular escrito perto da
   palavra WhatsApp. Nenhum número é inventado: se achar menos de 5, mostra menos.
"""
import functools, html, logging, re, time, unicodedata, urllib.parse, urllib.robotparser
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as TempoEsgotado

import requests

import clima

QUANTOS = 5
AGENTE_WEB = "AquaVita-app/1.0 (projeto academico)"
TEMPO_TOTAL = 40            # segundos para a busca inteira
TEMPO_PAGINA = 6
TAM_MAXIMO = 1_500_000      # bytes lidos de cada página
LOG = logging.getLogger("especialistas")

# redes sociais, lojas e portais de notícia: o WhatsApp dali não é de um especialista
SITES_IGNORADOS = ("facebook.com", "instagram.com", "youtube.com", "linkedin.com", "tiktok.com", "olx.com.br",
                   "mercadolivre.com.br", "shopee.com.br", "wikipedia.org", "globo.com", "uol.com.br",
                   "canalrural.com.br")
# o título, o resumo ou o endereço precisa indicar serviço de agronomia
TERMOS_SERVICO = ("agronom", "consultoria agric", "consultoria agro", "consultoria rural", "assistencia tecnica rural",
                  "assistencia tecnica e extensao", "fitossanit", "fitopatolog", "emater")
TERMOS_FORA = ("curso", "faculdade", "graduacao", "vestibular", "vagas", "emprego", "salario")

LINK_ZAP = re.compile(r"(?:wa\.me/|(?:(?:api|web)\.)?whatsapp\.com/send/?\?[^\"'<>\s]*?phone=|"
                      r"whatsapp://send/?\?[^\"'<>\s]*?phone=)(?:\+|%2B|%20)*(\d{10,13})(?!\d)", re.I)
CELULAR = re.compile(r"(?<!\d)(?:\+?\s*55[\s.-]*)?\(?([1-9][1-9])\)?[\s.-]*(9[\s.-]?\d{4})[\s.-]?(\d{4})(?!\d)")
PALAVRA_ZAP = re.compile(r"whats|\bwpp\b|\bzap\b", re.I)


def _simples(texto):
    """minúsculas e sem acento"""
    return "".join(c for c in unicodedata.normalize("NFD", str(texto or "").lower()) if not unicodedata.combining(c))


# ----------------------------------------------------------------------
# Telefone e link do WhatsApp
# ----------------------------------------------------------------------
def normalizar_telefone(numero):
    """-> '55DDNÚMERO' ou None se não parecer um telefone brasileiro."""
    d = re.sub(r"\D", "", str(numero or ""))
    if len(d) in (12, 13) and d.startswith("55"):
        d = d[2:]
    if len(d) not in (10, 11) or "0" in d[:2]:
        return None
    if (len(d) == 11 and d[2] != "9") or len(set(d[2:])) == 1:       # número de exemplo (99999-9999)
        return None
    return "55" + d


def telefone_bonito(n):
    return f"+55 ({n[2:4]}) {n[4:-4]}-{n[-4:]}"


def link_whatsapp(numero, mensagem):
    return f"https://wa.me/{numero}?text={urllib.parse.quote(mensagem)}"


def _texto_visivel(pagina):
    sem_codigo = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1\s*>", " ", pagina)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", sem_codigo)))


def extrair_whatsapp(pagina):
    """Primeiro WhatsApp publicado na página: link direto ou celular escrito perto de 'WhatsApp'."""
    bruto = html.unescape(pagina).replace("\\/", "/")
    for m in LINK_ZAP.finditer(bruto):
        n = normalizar_telefone(m.group(1))
        if n:
            return n
    texto = _texto_visivel(pagina)
    for m in CELULAR.finditer(texto):
        if PALAVRA_ZAP.search(texto[max(0, m.start() - 60):m.end() + 30]):
            n = normalizar_telefone("".join(m.groups()))
            if n:
                return n
    return None


# ----------------------------------------------------------------------
# Local do produtor
# ----------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _cidade_pela_posicao(lat, lon):
    """Posição aproximada -> (cidade, UF), pelo Nominatim (© colaboradores do OpenStreetMap)."""
    r = requests.get("https://nominatim.openstreetmap.org/reverse",
                     params={"format": "jsonv2", "lat": lat, "lon": lon, "zoom": 10, "accept-language": "pt-BR"},
                     headers={"User-Agent": AGENTE_WEB}, timeout=8)
    r.raise_for_status()
    a = r.json().get("address") or {}
    cidade = a.get("city") or a.get("town") or a.get("village") or a.get("municipality")
    uf = str(a.get("ISO3166-2-lvl4") or "")
    uf = uf[3:] if uf.startswith("BR-") else clima.SIGLA.get(a.get("state", ""), "")
    return (cidade, uf) if cidade and uf in clima.UF else None


def _local_do_produtor(local, posicao):
    """-> (cidade, UF, usou_openstreetmap) ou None."""
    if "," in (local or ""):
        cidade, uf = [x.strip() for x in local.rsplit(",", 1)]
        if cidade and uf.upper() in clima.UF:
            return cidade, uf.upper(), False
    if posicao:
        achou = _cidade_pela_posicao(*clima.arredondar(*posicao))
        if achou:
            return achou[0], achou[1], True
    return None


# ----------------------------------------------------------------------
# Busca e leitura das páginas
# ----------------------------------------------------------------------
def _buscar(consulta):
    from ddgs import DDGS                    # importado aqui: sem a biblioteca, o resto do app continua igual
    return DDGS(timeout=8).text(consulta, region="br-pt", max_results=10) or []


def _resultado_serve(r):
    url = urllib.parse.urlsplit(r.get("href") or "")
    site = (url.hostname or "").lower()
    if url.scheme not in ("http", "https") or url.path.lower().endswith(".pdf"):
        return False
    if any(site == s or site.endswith("." + s) for s in SITES_IGNORADOS):
        return False
    titulo = _simples(r.get("title"))
    resumo = _simples(f"{r.get('title')} {r.get('body')} {site}")
    return any(t in resumo for t in TERMOS_SERVICO) and not any(re.search(rf"\b{t}\b", titulo) for t in TERMOS_FORA)


def _pode_abrir(url):
    """Respeita o robots.txt do site."""
    p = urllib.parse.urlsplit(url)
    try:
        r = requests.get(f"{p.scheme}://{p.netloc}/robots.txt", headers={"User-Agent": AGENTE_WEB}, timeout=3)
    except requests.RequestException:
        return True
    if r.status_code in (401, 403):
        return False
    if r.status_code != 200:
        return True
    regras = urllib.robotparser.RobotFileParser()
    regras.parse(r.text.splitlines())
    return regras.can_fetch(AGENTE_WEB, url)


def _baixar(url):
    if not _pode_abrir(url):
        return ""
    with requests.get(url, headers={"User-Agent": AGENTE_WEB}, timeout=TEMPO_PAGINA, stream=True) as r:
        if r.status_code != 200 or "html" not in r.headers.get("Content-Type", ""):
            return ""
        dados = r.raw.read(TAM_MAXIMO, decode_content=True)
    texto = dados.decode("utf-8", "replace")
    return dados.decode("latin-1") if texto.count("�") > 5 else texto


def _nome(titulo, site):
    for parte in re.split(r"\s+[|\-–—·]\s+|\s*\|\s*", str(titulo or "")):
        if len(parte) > 2 and _simples(parte) not in ("home", "inicio", "contato", "fale conosco", "pagina inicial"):
            return parte.strip()[:70]
    return site


def _analisar_pagina(r, cidade, uf):
    """Um resultado da busca -> contato, ou None se não tiver WhatsApp ou não citar a região."""
    url = r["href"]
    pagina = _baixar(url)
    if not pagina:
        return None
    numero = extrair_whatsapp(pagina)
    if not numero:
        return None
    texto = f"{r.get('title')} {r.get('body')} {_texto_visivel(pagina)}"
    simples = _simples(texto)
    # estado com acento (para 'Pará' não casar com 'para') ou a sigla depois de - / , (
    no_estado = bool(re.search(rf"\b{re.escape(clima.UF[uf].lower())}\b", texto.lower())
                     or re.search(rf"[-–/,(|]\s*{uf}\b", texto))
    if not no_estado:
        return None
    na_cidade = bool(re.search(rf"\b{re.escape(_simples(cidade))}\b", simples))
    site = (urllib.parse.urlsplit(url).hostname or "").lower().removeprefix("www.")
    return {"nome": _nome(r.get("title"), site), "telefone": numero, "pagina": url, "site": site,
            "na_cidade": na_cidade, "cita_morango": "morang" in simples}


def _sem_repetidos(achados):
    """Primeiro quem é da cidade e cita morango. Um contato por telefone e por site."""
    lista, telefones, sites = [], set(), set()
    for x in sorted(achados, key=lambda x: (not x["na_cidade"], not x["cita_morango"], x["site"])):
        if x["telefone"] not in telefones and x["site"] not in sites:
            lista.append(x)
            telefones.add(x["telefone"])
            sites.add(x["site"])
    return lista


def buscar_especialistas(local="", posicao=None, quantos=QUANTOS):
    """-> {"status": "ok" | "sem_local" | "erro", "cidade", "uf", "usou_osm", "lista": [até `quantos` contatos]}"""
    achou = _local_do_produtor(local, posicao)
    if not achou:
        return {"status": "sem_local", "lista": []}
    cidade, uf, usou_osm = achou
    estado = clima.UF[uf]
    consultas = [f"engenheiro agrônomo especialista em morango {cidade} {uf} whatsapp",
                 f"consultoria agronômica doenças do morangueiro {cidade} {uf} contato",
                 f"engenheiro agrônomo consultoria {cidade} {uf} whatsapp",
                 f"consultoria em morango agrônomo {estado} whatsapp",
                 f"assistência técnica rural fitossanidade {estado} whatsapp contato"]
    fim = time.monotonic() + TEMPO_TOTAL
    achados, vistos, buscas_ok = [], set(), 0
    for consulta in consultas:
        if len(_sem_repetidos(achados)) >= quantos or time.monotonic() >= fim:
            break
        try:
            resultados = _buscar(consulta)
            buscas_ok += 1
        except Exception as erro:
            LOG.warning("busca falhou: %s: %s", type(erro).__name__, erro)
            continue
        novos = [r for r in resultados if _resultado_serve(r) and r["href"] not in vistos]
        vistos.update(r["href"] for r in novos)
        grupo = ThreadPoolExecutor(max_workers=6)
        tarefas = [grupo.submit(_analisar_pagina, r, cidade, uf) for r in novos]
        try:
            for t in as_completed(tarefas, timeout=max(1, fim - time.monotonic())):
                try:
                    if t.result():
                        achados.append(t.result())
                except Exception as erro:             # um site com problema não derruba os outros
                    LOG.info("página ignorada: %s", type(erro).__name__)
        except TempoEsgotado:
            LOG.warning("tempo da busca esgotado")
        finally:
            grupo.shutdown(wait=False, cancel_futures=True)
    lista = _sem_repetidos(achados)[:quantos]
    return {"status": "ok" if lista or buscas_ok else "erro", "cidade": cidade, "uf": uf,
            "usou_osm": usou_osm, "lista": lista}
