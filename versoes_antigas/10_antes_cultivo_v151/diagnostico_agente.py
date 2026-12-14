"""
AquaVita · agente de Diagnóstico (25/11/2026).

26/11 (pedido do Matheus): a REDE DE DOENÇAS SAIU do agente. As hipóteses vêm só do MAPA DE CALOR: top 3 das
15 folhas mais parecidas na base base_mapa_calor/ (mapa_doencas.py), com a ficha de cada uma da base de doenças em
texto (base_doencas/). O Gemini entra quando o mapa fica em dúvida (1º lugar abaixo de 50%). O código da rede ficou
aqui (USAR_REDE_DOENCAS = False) e a versão com ela está em versoes_antigas/top3_com_rede/.

Cascata original (25/11):
  1. triagem: a v4.3 (rede v4.1 + regra v4.3, a mesma do app) diz se a folha é boa, ruim ou incerta. Só segue se for "folha_ruim";
  1b. rede de doenças (AquaVita_Doencas_Folha_v1, MobileNetV3, 4 doenças: oídio, mancha de Mycosphaerella, mancha angular,
      leaf scorch) olha a foto inteira e os quadrados onde a v4.3 viu doença. Certeza >= 60% = palpite da rede;
  2. clima: busca na Open-Meteo os 7 dias ANTERIORES (temperatura, chuva, umidade, molhamento da folha)
     e aponta quais doenças esse clima favorece (regras gerais da literatura, não é diagnóstico);
  3. Gemini (só quando precisa): se a rede de doenças ficou abaixo de 60%, ou se os sintomas apontam uma das
     outras 5 doenças que a rede não conhece, o Gemini olha a foto e escolhe entre as 9 doenças de folha
     (ou praga / queima de borda / frio) e sugere perguntas de sintomas;
  4. sintomas: o produtor responde às perguntas (sim / não / não sei);
  5. base (RAG): busca na base de publicações (Embrapa/Epagri) o que ela diz sobre a doença provável;
  6. conclusão: o Gemini junta foto + clima + sintomas + base e escreve a conclusão com as fontes;
  7. relatório: gera um PDF para o produtor mandar a um especialista (agrônomo).

Sem chave do Gemini ou sem internet, o agente continua: o palpite sai das respostas de sintomas + clima
(regras simples) e a base é consultada por palavras. O relatório diz o que ficou de fora.

Licenças: Open-Meteo = dados CC BY 4.0 (citar "Open-Meteo.com"); a API grátis é só para uso NÃO comercial.
ReportLab (PDF) = BSD. Gemini = termos da API do Google. Publicações da base: ver a lista de fontes do RAG.
Privacidade: a posição vai arredondada para 0,1 grau (uns 10 km) e nada é salvo fora do relatório.
"""
import io, os, re, sys, json, math, time, base64, datetime, unicodedata, urllib.parse, urllib.request
import numpy as np
from pathlib import Path

PASTA = Path(__file__).resolve().parent
# analise_folha.py, clima.py, base_rag/: dentro do app (este arquivo na pasta app_fotos) ou ao lado (pasta agente_diagnostico)
PASTA_APP = Path(os.environ.get("AQUAVITA_APP") or (PASTA if (PASTA / "analise_folha.py").exists() else PASTA.parent / "app_fotos"))
if str(PASTA_APP) not in sys.path:
    sys.path.insert(0, str(PASTA_APP))

URL_CLIMA = "https://api.open-meteo.com/v1/forecast"
FONTE_CLIMA = "Open-Meteo.com (CC BY 4.0)"
MODELOS_GEMINI = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash")
# rede de doenças (caderno AquaVita_Doencas_Folha_v1): pesos guardados em float16 (5,6 MB) em modelo/
CLASSES_REDE = ["oidio", "mancha_folha", "mancha_angular", "leaf_scorch"]
REDE_PARA_ID = {"oidio": "oidio", "mancha_folha": "mancha_mycosphaerella", "mancha_angular": "mancha_angular", "leaf_scorch": "leaf_scorch"}
LIMIAR_REDE = 0.60
ARQ_PESOS_REDE = PASTA / "modelo" / "rede_doencas_v1_pesos16.npz"
USAR_REDE_DOENCAS = False      # 26/11: desligada a pedido do Matheus (hipóteses só pelo mapa de calor)
AVISO = ("Triagem automática por imagem e clima. NÃO é laudo. Leve este relatório a um engenheiro agrônomo; "
         "use apenas produtos registrados para morango (AGROFIT) e com receituário agronômico.")

# ---------------------------------------------------------------------------------------------
# As 9 doenças de folha do morangueiro (mesmas da publicação da base: Epagri/Incaper 2023, cap. 13)
# "sinais" vai para o Gemini; "clima" é o texto do relatório; a regra de clima está em causas_do_clima().
# ---------------------------------------------------------------------------------------------
DOENCAS = {
    "oidio": dict(nome="Oídio", agente="Podosphaera aphanis (Oidium sp.)",
        sinais="pó branco/acinzentado, sobretudo na face de baixo; bordas da folha se curvam para cima (folha em 'colher'); "
               "manchas arroxeadas na face de cima",
        clima="tempo ameno (15 a 27 °C), ar úmido SEM chuva forte; comum em estufa e túnel"),
    "mancha_mycosphaerella": dict(nome="Mancha de Mycosphaerella", agente="Mycosphaerella fragariae (Ramularia)",
        sinais="manchas pequenas e redondas (2 a 5 mm), roxas, depois com centro claro/cinza-esbranquiçado e borda roxa",
        clima="chuva ou irrigação por aspersão, folha molhada por muitas horas, 18 a 25 °C"),
    "leaf_scorch": dict(nome="Queima das folhas (Diplocarpon)", agente="Diplocarpon earlianum",
        sinais="muitas manchinhas roxas a marrons, irregulares, SEM centro claro, que se juntam; a folha fica avermelhada e seca como queimada",
        clima="chuva e folha molhada por longos períodos, 20 a 27 °C"),
    "dendrofoma": dict(nome="Mancha de Dendrofoma (Phomopsis)", agente="Dendrophoma obscurans (Phomopsis obscurans)",
        sinais="manchas grandes em V ou elípticas a partir da borda ou da nervura, com anéis (zonas) marrons e borda roxa",
        clima="calor com umidade, folhas mais velhas, fim do ciclo"),
    "gnomonia": dict(nome="Mancha de Gnomonia", agente="Gnomonia comari (Gnomoniopsis)",
        sinais="manchas marrons irregulares na borda e na ponta dos folíolos, com halo amarelado; pode atingir cálice e fruto",
        clima="tempo ameno e úmido, folha molhada"),
    "pestalotiopsis": dict(nome="Mancha de Pestalotiopsis", agente="Pestalotiopsis / Neopestalotiopsis",
        sinais="manchas marrons grandes e irregulares, com pontinhos pretos (frutificações) no meio; pode haver podridão de coroa e fruto",
        clima="calor (25 a 30 °C) com chuva; espalha por respingo"),
    "antracnose": dict(nome="Antracnose", agente="Colletotrichum spp.",
        sinais="manchas escuras e afundadas em pecíolo, estolho e coroa; na folha, manchas pretas irregulares; podridão escura no fruto",
        clima="calor (25 a 30 °C) com chuva e respingo"),
    "mofo_cinzento": dict(nome="Mofo-cinzento", agente="Botrytis cinerea",
        sinais="mofo cinza 'aveludado' em folhas velhas, flores e frutos; manchas marrons em V na borda",
        clima="ar muito úmido (acima de 90%) por dias, 15 a 25 °C, pouca ventilação"),
    "mancha_angular": dict(nome="Mancha angular (bacteriana)", agente="Xanthomonas fragariae",
        sinais="manchas pequenas, encharcadas e angulares (limitadas pelas nervuras), translúcidas contra a luz; "
               "gotinha pegajosa na face de baixo; depois ficam marrom-avermelhadas",
        clima="dias amenos, noites frias (abaixo de 10 °C), umidade alta, aspersão ou geada"),
}
OUTROS = {
    "queima_borda": dict(nome="Queima de borda / falta de cálcio (tipburn) ou estresse", agente="não é doença",
        sinais="ponta e borda das folhas NOVAS secas e escuras", clima="calor forte, ar seco, falta ou excesso de água"),
    "praga": dict(nome="Praga (ácaro, tripes, pulgão, lagarta)", agente="inseto ou ácaro",
        sinais="pontinhos amarelos, folha bronzeada, teia fina, furos ou bichos na face de baixo", clima="calor seco favorece ácaro"),
    "dano_frio": dict(nome="Dano de frio / geada", agente="não é doença", sinais="folhas queimadas e escuras de uma vez, após noite fria",
        clima="mínima perto de 0 °C"),
}
TODAS = {**DOENCAS, **OUTROS}

# Perguntas de sintomas que o agente sempre faz. Cada resposta "sim" soma pontos para algumas doenças
# (usado sem Gemini e como mais uma pista com Gemini).
PERGUNTAS_BASE = [
    ("po_branco", "Tem pó branco ou acinzentado nas folhas, principalmente embaixo?", {"oidio": 3}),
    ("colher", "As bordas das folhas estão se curvando para cima (folha em forma de colher)?", {"oidio": 2}),
    ("manchas_redondas_centro_claro", "As manchas são pequenas e redondas, roxas, com o centro claro ou cinza?", {"mancha_mycosphaerella": 3}),
    ("muitas_manchas_roxas", "São muitas manchinhas roxas/marrons sem centro claro, que se juntam e deixam a folha avermelhada?", {"leaf_scorch": 3}),
    ("encharcadas_contra_luz", "Olhando a folha contra a luz, as manchas parecem encharcadas/translúcidas e angulares?", {"mancha_angular": 3}),
    ("mancha_em_v", "Há manchas grandes em V a partir da borda, ou com anéis marrons?", {"dendrofoma": 2, "gnomonia": 1, "mofo_cinzento": 1}),
    ("pontinhos_pretos", "No meio das manchas há pontinhos pretos?", {"pestalotiopsis": 2, "antracnose": 1}),
    ("fruto_flor", "Flores ou frutos também estão com podridão ou mofo?", {"mofo_cinzento": 2, "antracnose": 2, "pestalotiopsis": 1, "gnomonia": 1}),
    ("coroa_peciolo", "Pecíolos, estolhos ou a coroa (centro da planta) têm manchas escuras ou podridão?", {"antracnose": 3, "pestalotiopsis": 1}),
    ("bordas_secas_folhas_novas", "As pontas e bordas das folhas NOVAS estão secas/queimadas?", {"queima_borda": 3}),
    ("bichos_teia", "Embaixo das folhas há bichinhos, teia fina ou pontinhos amarelos/bronzeados?", {"praga": 4}),
    ("aspersao", "A rega molha as folhas (aspersão ou mangueira por cima)?", {"mancha_mycosphaerella": 1, "leaf_scorch": 1, "mancha_angular": 1,
                                                                          "antracnose": 1, "pestalotiopsis": 1}),
    ("folhas_velhas", "As manchas estão mais nas folhas velhas (de baixo)?", {"mancha_mycosphaerella": 1, "leaf_scorch": 1, "dendrofoma": 1, "mofo_cinzento": 1}),
]
INFO_EXTRA = [("quanto_tempo", "Há quanto tempo apareceu? (ex.: 3 dias, 2 semanas)"),
              ("quantas_plantas", "Quantas plantas estão assim? (poucas / metade / quase todas)"),
              ("sistema", "Como é o cultivo? (vaso, canteiro no solo, semi-hidropônico, estufa)"),
              ("produtos", "Aplicou algum produto nas últimas semanas? Qual?")]


def _sem_acento(t):
    return unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()


def _get(url, params, timeout=15):
    q = url + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(q, headers={"User-Agent": "AquaVita-app"}), timeout=timeout) as r:
        return json.loads(r.read().decode())


# ---------------------------------------------------------------- 2. clima dos 7 dias anteriores
def buscar_clima_passado(lat, lon, dias=7, dados_prontos=None):
    """Open-Meteo, endpoint de previsão com past_days (sem chave). Devolve o resumo por dia dos `dias` dias ANTES de hoje.
    dados_prontos: um JSON já baixado (para testar sem internet)."""
    lat, lon = round(float(lat), 1), round(float(lon), 1)
    d = dados_prontos or _get(URL_CLIMA, {
        "latitude": lat, "longitude": lon, "timezone": "auto", "past_days": dias, "forecast_days": 1,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,leaf_wetness_probability"})
    h = d["hourly"]
    por_dia = {}
    for i, t in enumerate(h["time"]):
        por_dia.setdefault(t[:10], []).append(i)
    datas = sorted(por_dia)[:dias]          # o último dia da resposta é hoje (incompleto): fica de fora
    def v(nome, i):
        x = h.get(nome, [None] * len(h["time"]))[i]
        return x if x is not None else float("nan")
    linhas = []
    for dt in datas:
        idx = por_dia[dt]
        T = [v("temperature_2m", i) for i in idx]; U = [v("relative_humidity_2m", i) for i in idx]
        P = [v("precipitation", i) for i in idx]; L = [v("leaf_wetness_probability", i) for i in idx]
        ok = lambda xs: [x for x in xs if not math.isnan(x)]
        linhas.append({
            "data": dt, "t_max": round(max(ok(T)), 1), "t_min": round(min(ok(T)), 1), "t_media": round(sum(ok(T)) / len(ok(T)), 1),
            "chuva_mm": round(sum(ok(P)), 1), "umidade_media": round(sum(ok(U)) / len(ok(U))),
            "horas_umidade_90": sum(1 for u in U if u >= 90),
            "horas_folha_molhada": sum(1 for l in L if l >= 50),
            # hora "de oídio": 15 a 27 °C, umidade 60 a 90% e sem chuva naquela hora
            "horas_oidio": sum(1 for t, u, p in zip(T, U, P) if 15 <= t <= 27 and 60 <= u < 90 and p < 0.1),
            "horas_calor_30": sum(1 for t in T if t >= 30),
        })
    tot = {
        "dias": len(linhas), "de": datas[0], "ate": datas[-1],
        "chuva_mm": round(sum(x["chuva_mm"] for x in linhas), 1),
        "dias_com_chuva": sum(1 for x in linhas if x["chuva_mm"] >= 1),
        "t_max": max(x["t_max"] for x in linhas), "t_min": min(x["t_min"] for x in linhas),
        "t_media": round(sum(x["t_media"] for x in linhas) / len(linhas), 1),
        "umidade_media": round(sum(x["umidade_media"] for x in linhas) / len(linhas)),
        "horas_umidade_90": sum(x["horas_umidade_90"] for x in linhas),
        "horas_folha_molhada": sum(x["horas_folha_molhada"] for x in linhas),
        "horas_oidio": sum(x["horas_oidio"] for x in linhas),
        "horas_calor_30": sum(x["horas_calor_30"] for x in linhas),
        "noites_frias_10": sum(1 for x in linhas if x["t_min"] <= 10),
        "noites_geada_2": sum(1 for x in linhas if x["t_min"] <= 2),
    }
    return {"lat": lat, "lon": lon, "dias": linhas, "total": tot, "fonte": FONTE_CLIMA}


def causas_do_clima(clima):
    """Quanto o clima dos últimos 7 dias FAVORECE cada problema: 'alto', 'medio' ou 'baixo', com o motivo.
    Regras gerais (literatura de fitopatologia do morangueiro); servem de pista, não de prova."""
    t = clima["total"]
    m, chuva, um90, oid, calor = t["horas_folha_molhada"], t["chuva_mm"], t["horas_umidade_90"], t["horas_oidio"], t["horas_calor_30"]
    tm = t["t_media"]
    r = {}
    def nivel(cond_alto, cond_medio):
        return "alto" if cond_alto else "medio" if cond_medio else "baixo"
    r["oidio"] = (nivel(oid >= 30 and chuva < 40, oid >= 12),
                  f"{oid} h com 15 a 27 °C, ar úmido (60 a 90%) e sem chuva; chuva total {chuva:.0f} mm (chuva forte lava os esporos)")
    r["mancha_mycosphaerella"] = (nivel(m >= 60 and 15 <= tm <= 27, m >= 30),
                  f"{m} h de folha molhada, {t['dias_com_chuva']} dias com chuva, média {tm:.0f} °C")
    r["leaf_scorch"] = (nivel(m >= 60 and 18 <= tm <= 28, m >= 36),
                  f"{m} h de folha molhada, média {tm:.0f} °C")
    r["mancha_angular"] = (nivel(t["noites_frias_10"] >= 2 and m >= 36, t["noites_frias_10"] >= 1 or t["noites_geada_2"] >= 1),
                  f"{t['noites_frias_10']} noite(s) com mínima até 10 °C, {m} h de folha molhada")
    r["antracnose"] = (nivel(tm >= 24 and m >= 40 and t["dias_com_chuva"] >= 2, tm >= 22 and m >= 24),
                  f"média {tm:.0f} °C, {m} h de folha molhada, {t['dias_com_chuva']} dias com chuva")
    r["pestalotiopsis"] = (nivel(tm >= 24 and m >= 40 and t["dias_com_chuva"] >= 2, tm >= 22 and m >= 24),
                  f"média {tm:.0f} °C com {chuva:.0f} mm de chuva")
    r["mofo_cinzento"] = (nivel(um90 >= 60 and 14 <= tm <= 25, um90 >= 30),
                  f"{um90} h com umidade acima de 90%, média {tm:.0f} °C")
    r["dendrofoma"] = (nivel(t["t_max"] >= 28 and m >= 48, t["t_max"] >= 26 and m >= 24),
                  f"máxima {t['t_max']:.0f} °C, {m} h de folha molhada")
    r["gnomonia"] = (nivel(15 <= tm <= 23 and m >= 48, m >= 24),
                  f"média {tm:.0f} °C, {m} h de folha molhada")
    r["queima_borda"] = (nivel(calor >= 20, calor >= 6),
                  f"{calor} h com 30 °C ou mais (calor aumenta a perda de água e a falta de cálcio nas folhas novas)")
    r["praga"] = (nivel(calor >= 20 and chuva < 10, calor >= 10 and chuva < 20),
                  f"{calor} h de calor e {chuva:.0f} mm de chuva (ácaro gosta de calor seco)")
    r["dano_frio"] = (nivel(t["noites_geada_2"] >= 1, t["t_min"] <= 5), f"mínima de {t['t_min']:.0f} °C")
    return {k: {"nivel": n, "motivo": mot} for k, (n, mot) in r.items()}


def resumo_clima_texto(clima, causas):
    t = clima["total"]
    favorece = [TODAS[k]["nome"] for k, c in causas.items() if c["nivel"] == "alto"]
    return (f"Últimos {t['dias']} dias ({t['de']} a {t['ate']}): temperatura de {t['t_min']:.0f} a {t['t_max']:.0f} °C (média {t['t_media']:.0f} °C), "
            f"chuva {t['chuva_mm']:.0f} mm em {t['dias_com_chuva']} dias, umidade média {t['umidade_media']}%, "
            f"{t['horas_folha_molhada']} h de folha molhada, {t['horas_umidade_90']} h com umidade acima de 90%. "
            + (f"Esse clima favorece: {', '.join(favorece)}." if favorece else "Nenhuma doença com clima muito favorável."))


# ---------------------------------------------------------------- Gemini
class Gemini:
    def __init__(self, chave=None):
        self.cliente = self.tipos = None
        self.motivo = None
        chave = chave or os.environ.get("GEMINI_API_KEY", "").strip()
        arq = PASTA_APP / "chave_gemini.txt"
        if not chave and arq.exists():
            chave = arq.read_text(encoding="utf-8").strip()
        if not chave:
            self.motivo = "sem chave do Gemini"; return
        try:
            from google import genai
            from google.genai import types
            self.cliente, self.tipos = genai.Client(api_key=chave), types
        except Exception as e:
            self.motivo = f"biblioteca google-genai indisponível ({type(e).__name__})"

    @property
    def ligado(self):
        return self.cliente is not None

    def json(self, partes, temperatura=0.2):
        cfg = self.tipos.GenerateContentConfig(response_mime_type="application/json", temperature=temperatura)
        ultimo = None
        for modelo in MODELOS_GEMINI:
            try:
                r = self.cliente.models.generate_content(model=modelo, contents=partes, config=cfg)
                j = json.loads(r.text); j["_modelo"] = modelo
                return j
            except Exception as e:
                ultimo = f"{modelo}: {type(e).__name__}: {str(e)[:120]}"
                print("⚠️  Gemini falhou:", ultimo)
        self.motivo = ultimo
        return None

    def foto(self, im):
        b = io.BytesIO(); x = im.copy(); x.thumbnail((1024, 1024)); x.save(b, "JPEG", quality=90)
        return self.tipos.Part.from_bytes(data=b.getvalue(), mime_type="image/jpeg")


def _lista_doencas_para_prompt():
    return "\n".join(f"- {k}: {d['nome']} ({d['agente']}). Sinais: {d['sinais']}." for k, d in TODAS.items())


PROMPT_PALPITE = """Você é um fitopatologista ajudando um produtor de MORANGO. A foto já foi triada por uma rede neural como FOLHA DOENTE.
Escolha as hipóteses SOMENTE desta lista de ids (use "outro" se nada se encaixar):
{lista}

Clima dos 7 dias antes da foto (Open-Meteo): {clima}
Regra: deixar passar uma doença é pior do que um alarme falso, mas não invente sinais que não estão na foto.
Devolva só JSON:
{{"sinais_na_foto": "o que você vê, em uma frase",
  "hipoteses": [{{"id": "<id da lista>", "chance": 0-100, "por_que": "frase curta"}}],   (até 3, da mais provável para a menos)
  "perguntas": ["até 3 perguntas curtas de sintomas, de sim ou não, que ajudam a separar as hipóteses"],
  "qualidade_foto": "boa" | "ruim", "pedir_outra_foto": "texto curto ou vazio"}}"""

PROMPT_CONCLUSAO = """Você é um fitopatologista. Junte as pistas e escreva a conclusão para um RELATÓRIO que o produtor de morango vai enviar a um agrônomo.
Hipóteses vistas na foto (top 3 do mapa de calor: voto das 15 folhas mais parecidas numa base com rótulo, só 4 doenças; e Gemini, quando chamado): {hipoteses}
Respostas do produtor sobre os sintomas: {sintomas}
Clima dos 7 dias anteriores e o que ele favorece: {clima}
Pontuação simples por sintomas (regras do app): {pontos}
Trechos da base de publicações (cite como [FONTE: id] só o que está neles):
{trechos}

Regras: use só os ids desta lista para a doença: {ids}. Não receite dose de produto; diga para o agrônomo confirmar.
Devolva só JSON:
{{"doenca_provavel": "<id>", "confianca": "alta" | "media" | "baixa",
  "outras_possibilidades": ["<id>", ...],
  "justificativa": "3 a 5 frases ligando foto, sintomas e clima",
  "causas_provaveis": ["frases curtas: o que no clima/manejo pode ter favorecido"],
  "cuidados_iniciais": ["medidas gerais de manejo com [FONTE: id]"],
  "para_o_especialista": ["o que o agrônomo deve conferir/coletar para confirmar"]}}"""


# ---------------------------------------------------------------- 5. base de publicações (RAG)
def _carregar_chunks():
    arq = PASTA_APP / "base_rag" / "chunks.jsonl"
    return [json.loads(l) for l in arq.open(encoding="utf-8") if l.strip()] if arq.exists() else []


PALAVRAS = {"oidio": "oidio oidium podosphaera", "mancha_mycosphaerella": "mycosphaerella manchas foliares mancha",
            "leaf_scorch": "diplocarpon manchas foliares queima", "dendrofoma": "dendrophoma manchas foliares",
            "gnomonia": "gnomonia manchas foliares", "pestalotiopsis": "pestalotiopsis manchas foliares",
            "antracnose": "antracnose colletotrichum", "mofo_cinzento": "mofo cinzento botrytis",
            "mancha_angular": "xanthomonas bacteriana angular", "queima_borda": "calcio tipburn queima bordas",
            "praga": "acaro tripes pulgao praga", "dano_frio": "geada frio"}


def buscar_na_base(doenca, gemini=None, top_k=4):
    """Com o Gemini: busca por significado (embeddings da base). Sem: por palavras. Devolve trechos com fonte."""
    chunks = _carregar_chunks()
    if not chunks:
        return [], "base_rag/ não encontrada"
    nome = TODAS.get(doenca, {}).get("nome", doenca)
    if gemini and gemini.ligado:
        try:
            import cultivo_agente
            rag = cultivo_agente.AquaVitaRAG(PASTA_APP / "base_rag", gemini.cliente, gemini.tipos)
            achados = rag.buscar(f"Sintomas, condições favoráveis e manejo da doença {nome} ({TODAS.get(doenca, {}).get('agente', '')}) no morangueiro",
                                 top_k=top_k)
            return achados, "busca por significado (embeddings)"
        except Exception as e:
            print("⚠️  busca por embeddings falhou, usando palavras:", type(e).__name__)
    termos = [t for t in _sem_acento(PALAVRAS.get(doenca, nome)).split() if len(t) >= 4]
    def pontos(c):
        txt = _sem_acento(c["texto"])
        achou = sum(len(re.findall(r"\b" + t, txt)) for t in termos)
        return achou * (2 if "doenc" in _sem_acento(c["titulo"]) else 1)
    achados = sorted(chunks, key=pontos, reverse=True)[:top_k]
    return [c for c in achados if pontos(c) > 2], "busca por palavras (sem Gemini)"


# ---------------------------------------------------------------- 1. triagem v4.3
_MODELO_V43 = None


def triagem_v43(caminho_foto):
    global _MODELO_V43
    import analise_folha as af
    if _MODELO_V43 is None:
        _MODELO_V43 = af.carregar_modelo()
    return af.analisar(_MODELO_V43, caminho_foto, com_imagens=True)


# ---------------------------------------------------------------- 1b. rede de doenças
_REDE = None


def carregar_rede_doencas(caminho=None):
    """Monta a MobileNetV3 + cabeça de 4 doenças no código e lê os pesos (npz float16 ou o .keras do caderno)."""
    global _REDE
    import keras
    caminho = Path(caminho or os.environ.get("AQUAVITA_REDE_DOENCAS", ARQ_PESOS_REDE))
    if str(caminho).endswith(".keras"):
        _REDE = keras.models.load_model(caminho, compile=False)
        return _REDE
    base = keras.applications.MobileNetV3Large(input_shape=(224, 224, 3), include_top=False, weights=None,
                                               include_preprocessing=True, pooling="avg")
    e = keras.Input((224, 224, 3)); x = keras.layers.Dropout(0.3)(base(e))
    _REDE = keras.Model(e, keras.layers.Dense(4, activation="softmax", name="doenca")(x), name="doencas_folha_morango")
    z = np.load(caminho)
    _REDE.set_weights([z[f"arr_{i}"].astype(np.float32) for i in range(len(z.files))])
    return _REDE


def rede_doencas_na_foto(caminho_foto, quadrados=None):
    """Foto inteira (peso 0,5) + quadrados onde a v4.3 viu doença (peso = chance de doença da v4.3).
    quadrados = [[caixa, chance], ...] que a v4.3 já devolveu ("quadrados_doentes"): aí a v4.3 NÃO roda de novo."""
    import analise_folha as af, tensorflow as tf
    if _REDE is None:
        carregar_rede_doencas()
    im = af.abrir_foto(caminho_foto)
    if quadrados is None:                      # resultado antigo, sem os quadrados: calcula
        global _MODELO_V43
        if _MODELO_V43 is None:
            _MODELO_V43 = af.carregar_modelo()
        caixas, _ = af.quadrados_de_folha(im)
        lote = np.stack([af.preparar(im)] + [af.preparar(im.crop(c)) for c in caixas])
        q = _MODELO_V43["modelo"].predict(lote, verbose=0)[1:, af.RUIM]
        quadrados = [[caixas[i], float(q[i])] for i in range(len(q)) if q[i] >= 0.5]
    imgs = [im] + [im.crop(tuple(c)) for c, _ in quadrados]
    pesos = np.array([0.5] + [float(v) for _, v in quadrados])
    x = np.stack([tf.image.resize(np.asarray(a, dtype=np.float32), (224, 224), antialias=True).numpy() for a in imgs])
    p = _REDE.predict(x, verbose=0)
    media = (p * pesos[:, None]).sum(0) / pesos.sum()
    k = int(media.argmax())
    return {"probabilidades": {REDE_PARA_ID[c]: round(float(v), 3) for c, v in zip(CLASSES_REDE, media)},
            "doenca": REDE_PARA_ID[CLASSES_REDE[k]], "certeza": round(float(media[k]), 3),
            "confiavel": bool(media[k] >= LIMIAR_REDE), "quadrados_usados": len(quadrados)}


# ---------------------------------------------------------------- 1c. mapa de calor + base de doenças em texto (26/11)
_MAPA_DOENCAS = None


def mapa_doencas():
    """Carrega uma vez as duas bases (base_mapa_calor/ e base_doencas/). Devolve None se faltarem arquivos."""
    global _MAPA_DOENCAS
    if _MAPA_DOENCAS is None:
        import mapa_doencas as md
        _MAPA_DOENCAS = md.MapaDoencas()
    return _MAPA_DOENCAS


def _modelo_v43():
    global _MODELO_V43
    if _MODELO_V43 is None:
        import analise_folha as af
        _MODELO_V43 = af.carregar_modelo()
    return _MODELO_V43


def _candidatas_mapa(rede, mapa):
    """26/11: o diagnóstico provável é o TOP 3 do mapa de calor (norte para o agrônomo). Sem mapa: a doença da rede."""
    if mapa and mapa.get("top3"):
        return [k for k, _ in mapa["top3"]]
    return [rede["doenca"]] if rede else []


# ---------------------------------------------------------------- o agente
def pontuar_sintomas(respostas):
    pontos = {k: 0 for k in TODAS}
    for chave, _, soma in PERGUNTAS_BASE:
        if str(respostas.get(chave, "")).strip().lower() in ("sim", "s", "yes", "true", "1"):
            for k, v in soma.items():
                pontos[k] += v
    return pontos


def _palpite_gemini(estado, gemini):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(estado["foto"])).convert("RGB")
    return gemini.json([gemini.foto(im), PROMPT_PALPITE.format(lista=_lista_doencas_para_prompt(), clima=estado["clima_texto"])])


def iniciar(caminho_foto, local, gemini=None, clima_pronto=None, triagem=None):
    """Etapas 1 a 3. local = {"lat":..,"lon":..,"nome":..} ou {"cidade": "Atibaia, SP"} ou {"cep": ".."} (ou None: sem clima).
    triagem = resultado da v4.3 que o app já calculou (analise_folha.analisar): aí a v4.3 não roda de novo.
    Devolve o 'estado' com a triagem, o clima e as perguntas para o produtor."""
    from PIL import Image, ImageOps
    gemini = gemini or Gemini()
    estado = {"foto": str(caminho_foto), "criado_em": datetime.datetime.now().isoformat(timespec="minutes"), "avisos": []}
    estado["triagem"] = triagem if triagem is not None else triagem_v43(caminho_foto)
    if estado["triagem"]["classe"] != "folha_ruim":
        estado["parar"] = ("A triagem v4.3 não marcou a folha como doente "
                           f"({estado['triagem']['classe']}). O diagnóstico só roda para folha_ruim.")
        return estado
    # local -> coordenadas (cidade/CEP usam o clima.py do app)
    local = local or {}
    nome_local = local.get("nome", "")
    try:
        if not (local.get("lat") is not None or local.get("cep") or local.get("cidade")):
            raise LookupError("sem local")
        if local.get("lat") is None:
            import clima as clima_app
            achou = clima_app.buscar_cep(local["cep"]) if local.get("cep") else clima_app.buscar_cidade(local.get("cidade", ""))
            if not achou:
                raise ValueError("não achei esse local")
            local = {"lat": achou[0], "lon": achou[1]}; nome_local = achou[2]
        estado["clima"] = buscar_clima_passado(local["lat"], local["lon"], dados_prontos=clima_pronto)
        estado["clima"]["local"] = nome_local
        estado["causas_clima"] = causas_do_clima(estado["clima"])
        estado["clima_texto"] = resumo_clima_texto(estado["clima"], estado["causas_clima"])
    except Exception as e:
        estado["clima"] = None; estado["causas_clima"] = {}; estado["clima_texto"] = "clima indisponível"
        estado["avisos"].append("Sem clima: informe a cidade ou o CEP." if isinstance(e, LookupError) else f"Clima indisponível ({type(e).__name__}).")
    # rede de doenças (1b): desligada desde 26/11 (USAR_REDE_DOENCAS)
    estado["rede_doencas"] = None
    if USAR_REDE_DOENCAS:
        try:
            estado["rede_doencas"] = rede_doencas_na_foto(caminho_foto, estado["triagem"].get("quadrados_doentes"))
        except Exception as e:
            estado["avisos"].append(f"Rede de doenças indisponível ({type(e).__name__}: {str(e)[:80]}).")
    rede = estado["rede_doencas"]
    # mapa de calor -> vizinhos na base do mapa; doença(s) provável(is) -> fichas da base de doenças em texto (1c)
    estado["mapa_calor"], estado["base_doencas"] = None, []
    try:
        md = mapa_doencas()
        estado["mapa_calor"] = md.mapa_da_foto(_modelo_v43(), caminho_foto)
        estado["base_doencas"] = md.fichas(_candidatas_mapa(rede, estado["mapa_calor"]), n_parecidas=2)
    except Exception as e:
        estado["avisos"].append(f"Mapa de calor / base de doenças indisponível ({type(e).__name__}: {str(e)[:80]}).")
    # palpite do Gemini pela foto: só se o mapa de calor ficou em dúvida (1º lugar abaixo de 50%) ou não rodou
    mapa = estado["mapa_calor"]
    duvida = (mapa is None or not mapa["confiavel"]) if not rede else not rede["confiavel"]
    estado["palpite"] = None
    estado["gemini_chamado_por"] = None
    if gemini.ligado and duvida:
        estado["gemini_chamado_por"] = ("mapa de calor em dúvida (1º lugar abaixo de 50%)" if mapa else "mapa de calor indisponível")
        estado["palpite"] = _palpite_gemini(estado, gemini)
    if estado["gemini_chamado_por"] and not estado["palpite"]:
        estado["avisos"].append(f"Sem palpite do Gemini pela foto ({gemini.motivo}). As hipóteses saem do mapa de calor + sintomas + clima.")
    elif not gemini.ligado and duvida:
        estado["avisos"].append(f"O mapa de calor ficou em dúvida e o Gemini está desligado ({gemini.motivo}). Use as 3 hipóteses do mapa + sintomas + clima.")
    extras = [p for p in (estado["palpite"] or {}).get("perguntas", []) if isinstance(p, str)][:3]
    estado["perguntas"] = ([{"chave": k, "texto": t, "tipo": "sim_nao"} for k, t, _ in PERGUNTAS_BASE] +
                           [{"chave": f"gemini_{i+1}", "texto": t, "tipo": "sim_nao"} for i, t in enumerate(extras)] +
                           [{"chave": k, "texto": t, "tipo": "texto"} for k, t in INFO_EXTRA])
    return estado


def concluir(estado, respostas, gemini=None):
    """Etapas 4 a 6: junta sintomas + clima + palpite + base e chega na conclusão."""
    gemini = gemini or Gemini()
    estado["respostas"] = respostas
    pontos = pontuar_sintomas(respostas)
    rede = estado.get("rede_doencas")
    fora_da_rede = [k for k in TODAS if k not in REDE_PARA_ID.values() and pontos[k] >= 2]
    if gemini.ligado and not estado.get("palpite") and fora_da_rede:
        estado["gemini_chamado_por"] = "os sintomas apontam doença que o mapa de calor não conhece: " + ", ".join(TODAS[k]["nome"] for k in fora_da_rede)
        estado["palpite"] = _palpite_gemini(estado, gemini)
    peso_clima = {"alto": 2, "medio": 1, "baixo": 0}
    total = {k: pontos[k] + peso_clima[estado["causas_clima"].get(k, {}).get("nivel", "baixo")] for k in TODAS}
    if rede:
        for k, v in rede["probabilidades"].items():
            total[k] += v * 5                                              # 100% na rede = +5
    for k, v in ((estado.get("mapa_calor") or {}).get("votos") or {}).items():
        total[k] += v * 5                                                  # 26/11: mapa de calor = diagnóstico provável, pesa igual à rede (100% = +5)
    for h in (estado.get("palpite") or {}).get("hipoteses", []):
        if h.get("id") in total:
            total[h["id"]] += float(h.get("chance", 0)) / 20               # 100% na foto = +5
    ranking = sorted(total, key=total.get, reverse=True)
    estado["pontuacao"] = {k: round(total[k], 2) for k in ranking}
    candidata = ranking[0]
    trechos, como = buscar_na_base(candidata, gemini)
    if len(ranking) > 1 and total[ranking[1]] >= total[candidata] - 1:     # empate: busca a 2ª também
        mais, _ = buscar_na_base(ranking[1], gemini, top_k=2)
        trechos += [t for t in mais if t["id"] not in {x["id"] for x in trechos}]
    try:          # base de doenças em texto: fichas do top 3 do mapa (+ a doença da conclusão, se ficou fora) + parecidas
        import mapa_doencas as _md
        alvo = _candidatas_mapa(rede, estado.get("mapa_calor"))
        if candidata not in alvo and candidata in _md.ID_PARA_TEXTO:
            alvo = alvo + [candidata]
        fichas = mapa_doencas().fichas([k for k in alvo if k in _md.ID_PARA_TEXTO], n_parecidas=2)
        if fichas:
            estado["base_doencas"] = fichas
    except Exception:
        pass
    for f in estado.get("base_doencas") or []:
        if f["papel"] == "provável" and f["id"] not in {t["id"] for t in trechos}:
            trechos.append({"id": f["id"], "titulo": f["titulo"], "instituicao": f["instituicao"], "ano": None, "pagina": None,
                            "pagina_oficial": f["pagina_oficial"], "texto": f["texto"]})
    estado["base"] = {"como": como, "trechos": [{k: t.get(k) for k in ("id", "titulo", "instituicao", "ano", "pagina", "pagina_oficial", "texto")}
                                                for t in trechos]}
    conclusao = None
    if gemini.ligado:
        perguntas = {p["chave"]: p["texto"] for p in estado["perguntas"]}
        sintomas = "; ".join(f"{perguntas.get(k, k)} -> {v}" for k, v in respostas.items() if str(v).strip())
        txt_trechos = "\n".join(f"[{t['id']}] {re.sub(r'\s+', ' ', t['texto'])[:900]}" for t in trechos)
        causas = "; ".join(f"{TODAS[k]['nome']}: {c['nivel']} ({c['motivo']})" for k, c in estado["causas_clima"].items())
        hip = {**({"rede_de_doencas_4_classes": rede["probabilidades"]} if rede else {}),
               "vizinhos_no_mapa_de_calor_4_classes": (estado.get("mapa_calor") or {}).get("votos"),
               "gemini_pela_foto": (estado.get("palpite") or {}).get("hipoteses", [])}
        conclusao = gemini.json([PROMPT_CONCLUSAO.format(
            hipoteses=json.dumps(hip, ensure_ascii=False),
            sintomas=sintomas or "não respondeu", clima=estado["clima_texto"] + " | " + causas,
            pontos=json.dumps(estado["pontuacao"]), trechos=txt_trechos or "nenhum", ids=", ".join(TODAS))])
        if conclusao and conclusao.get("doenca_provavel") not in TODAS:
            conclusao["doenca_provavel"] = candidata
    if not conclusao:      # sem Gemini: conclusão pelas regras
        favor = [k for k in ranking[:3] if estado["causas_clima"].get(k, {}).get("nivel") in ("alto", "medio")]
        diferenca = total[ranking[0]] - total[ranking[1]]
        mapa = estado.get("mapa_calor")
        forte = (pontos[candidata] >= 3) or (rede and rede["confiavel"] and rede["doenca"] == candidata) or \
                bool(mapa and mapa["confiavel"] and mapa["doenca"] == candidata)
        conclusao = {
            "doenca_provavel": candidata, "confianca": "media" if diferenca >= 3 and forte else "baixa",
            "outras_possibilidades": ranking[1:3],
            "justificativa": ((f"A rede de doenças deu {TODAS[rede['doenca']]['nome']} com {rede['certeza']*100:.0f}% de certeza. " if rede else "") +
                              ("Pelo mapa de calor, as hipóteses são " + ", ".join(f"{TODAS[k]['nome']} ({v*100:.0f}%)" for k, v in mapa["top3"]) + ". "
                               if mapa and mapa.get("top3") else "") +
                              f"Pelas respostas de sintomas, {TODAS[candidata]['nome']} somou {pontos[candidata]} ponto(s); " +
                              (f"o clima dos últimos 7 dias favorece {({'alto': 'muito', 'medio': 'um pouco', 'baixo': 'pouco'})[estado['causas_clima'][candidata]['nivel']]} essa doença. "
                                 if candidata in estado["causas_clima"] else "sem dados de clima. ") +
                              "Conclusão feita sem o Gemini (só regras): confirme com o especialista."),
            "causas_provaveis": [f"{TODAS[k]['nome']}: {estado['causas_clima'][k]['motivo']}" for k in favor] or ["o clima não explica bem: ver manejo e muda"],
            "cuidados_iniciais": ["Retire e descarte (fora da área) as folhas mais atacadas.", "Evite molhar as folhas na rega; prefira gotejamento.",
                                  "Melhore a ventilação entre as plantas.", "Use só produtos registrados para morango, com receita de agrônomo."],
            "para_o_especialista": ["Conferir a folha com lupa (face de baixo)", "Se precisar, mandar amostra para laboratório de fitopatologia"],
            "_modelo": "regras (sem Gemini)"}
    estado["conclusao"] = conclusao
    return estado


# ---------------------------------------------------------------- 7. relatório PDF
def _grafico_clima(clima):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = clima["dias"]; x = [v["data"][8:10] + "/" + v["data"][5:7] for v in d]
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=150)
    ax.bar(x, [v["chuva_mm"] for v in d], color="#7fb3d5", label="chuva (mm)")
    ax.bar(x, [v["horas_folha_molhada"] for v in d], color="#1f77b4", alpha=0.0)
    ax.set_ylabel("chuva (mm)")
    ax2 = ax.twinx()
    ax2.plot(x, [v["t_max"] for v in d], "-o", color="#d62728", ms=3, label="máx °C")
    ax2.plot(x, [v["t_min"] for v in d], "-o", color="#ff9896", ms=3, label="mín °C")
    ax2.set_ylabel("°C")
    for i, v in enumerate(d):
        ax.text(i, 0, f"{v['horas_folha_molhada']}h", ha="center", va="bottom", fontsize=7, color="#1f3b57")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1[:1] + h2, l1[:1] + l2, fontsize=7, loc="upper left", ncol=3, frameon=False)
    ax.set_title("Últimos 7 dias (números na base = horas de folha molhada)", fontsize=8)
    for a in (ax, ax2): a.tick_params(labelsize=7)
    fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig); b.seek(0)
    return b


def _img_de_base64(data_uri):
    return io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1]))


def gerar_relatorio_pdf(estado, destino, nome_produtor=""):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
    from xml.sax.saxutils import escape as esc

    st = getSampleStyleSheet()
    N = ParagraphStyle("n", parent=st["Normal"], fontSize=9, leading=12)
    P = ParagraphStyle("p", parent=N, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
    H = ParagraphStyle("h", parent=st["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1b5e20"))
    T = ParagraphStyle("t", parent=st["Title"], fontSize=16, textColor=colors.HexColor("#1b5e20"))
    VERDE = colors.HexColor("#e8f5e9")
    def tabela(linhas, larguras, cab=True):
        t = Table([[Paragraph(str(c), N if not (cab and i == 0) else ParagraphStyle("b", parent=N, fontName="Helvetica-Bold")) for c in l]
                   for i, l in enumerate(linhas)], colWidths=larguras)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP")] +
                              ([("BACKGROUND", (0, 0), (-1, 0), VERDE)] if cab else [])))
        return t

    c = estado["conclusao"]; tri = estado["triagem"]; clima = estado.get("clima")
    nome = lambda k: TODAS.get(k, {}).get("nome", k)
    citados = {}
    def cita(texto):      # [FONTE: id] -> [n]
        def troca(m):
            out = []
            for i in re.split(r"\s*[,;]\s*", m.group(1)):
                i = i.strip()
                if any(t["id"] == i for t in estado["base"]["trechos"]):
                    citados.setdefault(i, len(citados) + 1); out.append(f"[{citados[i]}]")
            return " " + "".join(out) if out else ""
        return re.sub(r"\s*\[\s*FONTE\s*:\s*([^\]]+)\]", troca, esc(str(texto)))

    el = [Paragraph("AquaVita · Relatório de diagnóstico de folha de morango", T),
          Paragraph(f"Gerado em {estado['criado_em'].replace('T', ' ')}" + (f" · Produtor: {esc(nome_produtor)}" if nome_produtor else "")
                    + (f" · Local: {esc(clima.get('local') or '')} (lat {clima['lat']}, lon {clima['lon']}, arredondado ~10 km)" if clima else ""), P),
          Spacer(1, 6)]
    conf = {"alta": "alta", "media": "média", "baixa": "baixa"}.get(c.get("confianca"), c.get("confianca"))
    resumo = [["Triagem da foto (rede v4.1 + regra v4.3)", f"Folha com sinal de doença ({tri['confianca']*100:.0f}% de certeza)"],
              *([["Rede de doenças (4 doenças)", f"{esc(nome(estado['rede_doencas']['doenca']))}: {estado['rede_doencas']['certeza']*100:.0f}%"]]
                if estado.get("rede_doencas") else []),
              ["Hipóteses pelo mapa de calor (top 3)",
               (" · ".join(f"{i}. <b>{esc(nome(k))}</b> {v*100:.0f}%" for i, (k, v) in enumerate(estado["mapa_calor"]["top3"], 1))
                + "<br/><i>norte para o agrônomo confirmar</i>") if (estado.get("mapa_calor") or {}).get("top3") else "indisponível"],
              ["Conclusão (mapa + sintomas + clima)", f"<b>{esc(nome(c['doenca_provavel']))}</b> (<i>{esc(TODAS.get(c['doenca_provavel'], {}).get('agente', ''))}</i>) · confiança {conf}"],
              ["Outras possibilidades", esc(", ".join(nome(k) for k in c.get("outras_possibilidades", []) if k in TODAS) or "—")],
              ["Quem concluiu", esc(c.get("_modelo", "")) + " + regras de sintomas e clima do AquaVita"]]
    el += [tabela(resumo, [5 * cm, 12 * cm], cab=False), Spacer(1, 6)]

    imgs = tri.get("imagens") or {}
    fotos = []
    for chave, leg in (("foto_com_quadrados", "Foto enviada (quadrados avaliados pela rede)"), ("foto_com_mapa", "Onde a rede viu doença (mapa de calor)")):
        if imgs.get(chave):
            fotos.append([RLImage(_img_de_base64(imgs[chave]), width=8.2 * cm, height=6.2 * cm, kind="proportional"), Paragraph(leg, P)])
    if fotos:
        t = Table([[f[0] for f in fotos], [f[1] for f in fotos]], colWidths=[8.6 * cm] * len(fotos))
        el += [t, Spacer(1, 4)]

    mapa = estado.get("mapa_calor")
    if mapa and mapa.get("top3"):
        conferir = {f["id"]: f for f in (estado.get("base_doencas") or [])}
        import mapa_doencas as _md
        linhas_top = [["#", "Hipótese", "Voto", "O que conferir (base de doenças)"]]
        for i, (k, v) in enumerate(mapa["top3"], 1):
            f = conferir.get(_md.ID_PARA_TEXTO.get(k, ""), {})
            linhas_top.append([str(i), f"<b>{esc(nome(k))}</b>", f"{v*100:.0f}%", esc(f.get("conferir") or "—")])
        el += [Paragraph("Hipóteses pelo mapa de calor (top 3)", H),
               tabela(linhas_top, [0.7 * cm, 4.6 * cm, 1.5 * cm, 10.2 * cm]), Spacer(1, 3),
               Paragraph(esc(mapa["descricao"]), P),
               Paragraph(f"Como sai: as {mapa['vizinhos']} folhas mais parecidas pelo mapa de calor, numa base de 2.135 folhas doentes com a doença "
                         "conhecida (Strawberry Disease, PlantVillage, SmartBerry, iNaturalist). O mapa mostra onde a rede olhou, não o que ela viu: "
                         "é um norte para o agrônomo, não um laudo.", P), Spacer(1, 4)]
    el += [Paragraph("Por que essa conclusão", H), Paragraph(cita(c.get("justificativa", "")), N)]
    rede = estado.get("rede_doencas")
    if rede:
        el += [Spacer(1, 3), tabela([["Rede de doenças", "Chance"]] + [[esc(nome(k)), f"{v*100:.0f}%"] for k, v in
                                    sorted(rede["probabilidades"].items(), key=lambda x: -x[1])], [12 * cm, 5 * cm])]
    if estado.get("gemini_chamado_por"):
        el += [Paragraph("<b>Gemini chamado porque:</b> " + esc(estado["gemini_chamado_por"]), P)]
    pal = estado.get("palpite") or {}
    if pal.get("sinais_na_foto"):
        el += [Spacer(1, 3), Paragraph("<b>O que se vê na foto (Gemini):</b> " + esc(pal["sinais_na_foto"]), N)]
    if pal.get("hipoteses"):
        el += [Spacer(1, 3), tabela([["Hipótese pela foto", "Chance", "Por quê"]] +
               [[esc(nome(h.get("id"))), f"{h.get('chance', '')}%", esc(h.get("por_que", ""))] for h in pal["hipoteses"]], [5 * cm, 1.8 * cm, 10.2 * cm])]

    fichas = estado.get("base_doencas") or []
    if fichas:
        el += [Paragraph("Base de doenças: o que conferir", H)]
        for f in fichas:
            if f["papel"] == "provável":
                el += [Paragraph(f"<b>{esc(f['titulo'])}</b> ({esc(f.get('agente') or '')}). {esc(f['texto'])}", N),
                       Paragraph(f"Fonte: {esc(f.get('instituicao') or '')} · {esc(f.get('pagina_oficial') or '')}", P), Spacer(1, 3)]
        parecidas = [f["titulo"] for f in fichas if f["papel"] == "parecida"]
        if parecidas:
            el += [Paragraph("<b>Parecidas, para o agrônomo descartar:</b> " + esc(", ".join(parecidas)), N)]
        el += [Paragraph("Resumos com redação própria a partir das páginas citadas; revisão agronômica independente pendente.", P)]

    el += [Paragraph("Sintomas informados pelo produtor", H)]
    perg = {p["chave"]: p["texto"] for p in estado["perguntas"]}
    respondidas = {k: v for k, v in estado["respostas"].items() if str(v).strip() and str(v).strip().lower() not in ("não sei", "nao sei")}
    linhas = [["Pergunta", "Resposta"]] + [[esc(perg.get(k, k)), esc(v)] for k, v in respondidas.items()]
    el += [tabela(linhas, [13 * cm, 4 * cm]) if len(linhas) > 1 else Paragraph("Não respondeu.", N)]
    nao_sei = len(estado["respostas"]) - len(respondidas)
    if nao_sei:
        el += [Paragraph(f"{nao_sei} pergunta(s) ficaram como \"não sei\".", P)]

    el += [Paragraph("Clima dos 7 dias antes da foto", H)]
    if clima:
        el += [Paragraph(esc(estado["clima_texto"]), N), Spacer(1, 3), RLImage(_grafico_clima(clima), width=17 * cm, height=6.1 * cm)]
        el += [tabela([["Dia", "Mín/máx °C", "Chuva mm", "Umidade %", "h folha molhada", "h umidade >90%"]] +
                      [[v["data"][8:10] + "/" + v["data"][5:7], f"{v['t_min']:.0f} / {v['t_max']:.0f}", f"{v['chuva_mm']:.1f}", v["umidade_media"],
                        v["horas_folha_molhada"], v["horas_umidade_90"]] for v in clima["dias"]], [2 * cm, 3 * cm, 2.4 * cm, 2.6 * cm, 3.4 * cm, 3.6 * cm])]
        el += [Spacer(1, 4), Paragraph("<b>O que esse clima favorece</b> (regras gerais, não é prova):", N)]
        ordem = sorted(estado["causas_clima"], key=lambda k: {"alto": 0, "medio": 1, "baixo": 2}[estado["causas_clima"][k]["nivel"]])
        el += [tabela([["Problema", "Clima favorece?", "Por quê"]] +
                      [[esc(nome(k)), {"alto": "muito", "medio": "médio", "baixo": "pouco"}[estado["causas_clima"][k]["nivel"]],
                        esc(estado["causas_clima"][k]["motivo"])] for k in ordem if estado["causas_clima"][k]["nivel"] != "baixo"]
                      or [["Problema", "Clima favorece?", "Por quê"], ["—", "pouco", "nenhum problema com clima favorável"]], [5 * cm, 2.6 * cm, 9.4 * cm])]
    else:
        el += [Paragraph("Clima indisponível.", N)]

    if c.get("causas_provaveis"):
        el += [Paragraph("Causas prováveis", H)] + [Paragraph("• " + cita(x), N) for x in c["causas_provaveis"]]
    if c.get("cuidados_iniciais"):
        el += [Paragraph("Cuidados iniciais (até o agrônomo confirmar)", H)] + [Paragraph("• " + cita(x), N) for x in c["cuidados_iniciais"]]
    if c.get("para_o_especialista"):
        el += [Paragraph("Para o especialista conferir", H)] + [Paragraph("• " + cita(x), N) for x in c["para_o_especialista"]]

    trechos = {t["id"]: t for t in estado["base"]["trechos"]}
    if not citados:        # sem citações (ex.: sem Gemini): mostra os 2 primeiros trechos achados
        for t in list(trechos)[:2]: citados.setdefault(t, len(citados) + 1)
    el += [Paragraph(f"O que diz a base de publicações ({esc(estado['base']['como'])})", H)]
    for i, n in sorted(citados.items(), key=lambda x: x[1]):
        t = trechos[i]
        txt = re.sub(r"\s+", " ", t["texto"]).strip()
        el += [Paragraph(f"[{n}] <b>{esc(t['titulo'])}</b>, {esc(t.get('instituicao', ''))}, {t.get('ano') or 's.d.'}{', p. ' + str(t['pagina']) if t.get('pagina') else ''}. "
                         f"{esc(t.get('pagina_oficial', ''))}", P), Paragraph("“" + esc(txt[:600]) + ("…”" if len(txt) > 600 else "”"), P), Spacer(1, 3)]

    if estado.get("avisos"):
        el += [Paragraph("Limitações desta análise", H)] + [Paragraph("• " + esc(a), P) for a in estado["avisos"]]
    el += [Spacer(1, 8), Paragraph("<b>Aviso:</b> " + esc(AVISO), P),
           Paragraph("Fontes: triagem pela rede v4.1 do grupo AquaVita (treinada do zero; dados PlantVillage CC0, PlantDoc, SmartBerry e "
                     "Strawberry Disease CC BY 4.0, Tipburn CC BY-NC 3.0). Base do mapa de calor: "
                     "Strawberry Disease, SmartBerry (CC BY 4.0), PlantVillage (CC0) e fotos do iNaturalist (CC0/CC BY/CC BY-NC). "
                     "Base de doenças: resumos próprios de Embrapa/Uzum, NC State e Embrapa 2006 (sem licença aberta). "
                     "Clima: Open-Meteo.com, dados CC BY 4.0. "
                     "Palpite e conclusão: Google Gemini (quando disponível). Publicações: ver referências acima.", P)]
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="AquaVita - relatório de diagnóstico", author="AquaVita")
    doc.build(el)
    return str(destino)


def salvar_json(estado, destino):
    e = json.loads(json.dumps(estado, default=str))
    if e.get("triagem", {}).get("imagens"):
        e["triagem"]["imagens"] = {k: "(imagem no PDF)" for k in e["triagem"]["imagens"]}
    Path(destino).write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(destino)


def perguntar_no_terminal(estado):
    """Faz as perguntas no terminal / Colab (input). Enter = não sei."""
    respostas = {}
    print("\nResponda sobre a planta (s = sim, n = não, Enter = não sei):")
    for p in estado["perguntas"]:
        r = input(f"  {p['texto']} ").strip()
        if p["tipo"] == "sim_nao":
            r = {"s": "sim", "sim": "sim", "n": "não", "nao": "não", "não": "não"}.get(r.lower(), "não sei")
        respostas[p["chave"]] = r
    return respostas


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="AquaVita: agente de Diagnóstico de folha de morango")
    ap.add_argument("foto"); ap.add_argument("--cidade", default=""); ap.add_argument("--lat", type=float); ap.add_argument("--lon", type=float)
    ap.add_argument("--saida", default="relatorio_diagnostico.pdf"); ap.add_argument("--produtor", default="")
    a = ap.parse_args()
    local = {"lat": a.lat, "lon": a.lon} if a.lat is not None else {"cidade": a.cidade}
    g = Gemini()
    print("Gemini:", "ligado" if g.ligado else f"desligado ({g.motivo})")
    est = iniciar(a.foto, local, g)
    if est.get("parar"):
        print(est["parar"]); sys.exit(0)
    print(est["clima_texto"])
    if est.get("rede_doencas"):
        print("Rede de doenças:", TODAS[est["rede_doencas"]["doenca"]]["nome"], f"{est['rede_doencas']['certeza']*100:.0f}%")
    est = concluir(est, perguntar_no_terminal(est), g)
    print("Conclusão:", TODAS[est["conclusao"]["doenca_provavel"]]["nome"], "| confiança", est["conclusao"]["confianca"])
    print("PDF:", gerar_relatorio_pdf(est, a.saida, a.produtor))
    salvar_json(est, os.path.splitext(a.saida)[0] + ".json")
