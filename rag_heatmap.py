"""
rag_heatmap.py — do mapa de calor (Grad-CAM) a um ranking de 3 hipóteses no RAG de doenças.

Fluxo
    cam + recorte  ->  vetor de características  ->  descrição de sintomas (pt-BR)
                   ->  busca no índice dados/doencas  ->  top-3 hipóteses

Por que não comparar o mapa de calor direto com o RAG?
    Os vetores do RAG são embeddings de TEXTO (Gemini, 768 dimensões). Uma matriz de
    pixels do Grad-CAM não vive nesse espaço: a similaridade seria ruído. O Grad-CAM diz
    ONDE a rede olhou; o que a doença É vem da cor, forma e distribuição das lesões
    nessa região. Por isso convertemos em números interpretáveis -> frase -> busca.

Não altera nada da base: só LÊ dados/doencas/chunks.jsonl e embeddings.npy.
Depende apenas de numpy e opencv (cv2). Resultado = hipóteses para investigar, não diagnóstico.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------------------
# 1) CARACTERÍSTICAS DO MAPA DE CALOR
# --------------------------------------------------------------------------------------

CORES = ["escuro", "branco", "purpura", "avermelhado", "pardo", "amarelo", "verde"]


def _lab(img_rgb):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def _categoria_cor(img_rgb):
    """Rótulo de cor por pixel (regras HSV simples; ajuste os limiares com as suas fotos)."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.float32) * 2.0  # graus 0-360
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    cond = [
        v < 0.28,                                        # escuro / necrose
        (s < 0.20) & (v > 0.70),                         # esbranquiçado
        (h >= 255) & (h < 345) & (s >= 0.20),            # púrpura
        ((h < 12) | (h >= 345)) & (s >= 0.35),           # avermelhado
        (h >= 12) & (h < 45) & (s >= 0.25),              # pardo / castanho
        (h >= 45) & (h < 75) & (s >= 0.35),              # amarelo
        (h >= 75) & (h < 170),                           # verde
    ]
    return np.select(cond, np.arange(len(CORES)), default=len(CORES))


def extrair_caracteristicas(recorte_rgb, cam, mascara_folha=None,
                            limiar_cam=0.5, area_min_zona=0.002):
    """
    recorte_rgb   : imagem (H, W, 3) uint8 RGB — o 'quadrado que decidiu'.
    cam           : mapa Grad-CAM 2D (qualquer tamanho/escala); é reescalado para o recorte.
    mascara_folha : opcional, (H, W) bool/0-1 — onde há folha. Habilita 'lesão na borda'.
    Devolve um dict com números simples (a "vetorização" do mapa de calor).
    """
    img = np.ascontiguousarray(recorte_rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("recorte_rgb deve ter formato (H, W, 3) em RGB")
    H, W = img.shape[:2]
    N = H * W

    cam = cv2.resize(np.asarray(cam, np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    cam = (cam - cam.min()) / (float(np.ptp(cam)) + 1e-8)

    if mascara_folha is None:
        folha = np.ones((H, W), bool)
    else:
        folha = cv2.resize(np.asarray(mascara_folha, np.uint8), (W, H),
                           interpolation=cv2.INTER_NEAREST).astype(bool)

    # --- (a) forma do mapa de calor: onde e quão espalhado ----------------------------
    bruto = (cam >= limiar_cam).astype(np.uint8)
    n, rot, st, _ = cv2.connectedComponentsWithStats(bruto, connectivity=8)
    zonas = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= area_min_zona * N]
    quente = np.isin(rot, zonas) if zonas else bruto.astype(bool)
    n_zonas = len(zonas) if zonas else max(n - 1, 0)

    ys, xs = np.mgrid[0:H, 0:W]
    w = cam * quente
    ws = float(w.sum()) + 1e-8
    cx = float((w * xs).sum() / ws / W)
    cy = float((w * ys).sum() / ws / H)
    dispersao = math.sqrt(float((w * ((xs / W - cx) ** 2 + (ys / H - cy) ** 2)).sum() / ws))

    # --- (b) o que há de diferente da folha sadia DENTRO da zona quente ---------------
    lab = _lab(img)
    frio = (cam < 0.2) & folha
    if frio.sum() < 0.02 * N:
        frio = (~quente) & folha
    if frio.sum() < 50:
        frio = np.ones((H, W), bool)
    base = np.median(lab[frio], axis=0)
    dE = np.linalg.norm(lab - base, axis=2)
    lim = max(15.0, float(np.percentile(dE[frio], 95)))   # acima da variação normal da folha
    lesao0 = quente & (dE > lim) & folha

    fechada = cv2.morphologyEx(lesao0.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    nl, rl, sl, _ = cv2.connectedComponentsWithStats(fechada, connectivity=8)
    min_px = max(6, int(1e-4 * N))
    ids = [i for i in range(1, nl) if sl[i, cv2.CC_STAT_AREA] >= min_px]
    lesao = np.isin(rl, ids) & lesao0
    areas = [int(sl[i, cv2.CC_STAT_AREA]) for i in ids]

    circ, elong, d_centro = [], [], []
    for i, a in zip(ids, areas):
        if a < 30:
            continue
        m = (rl == i).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        per = cv2.arcLength(cnts[0], True)
        circ.append(min(1.0, 4 * math.pi * a / (per ** 2 + 1e-8)))
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnts[0])
        elong.append(max(rw, rh) / (min(rw, rh) + 1e-8))
        if a >= 50:   # centro vs anel: precisa de lesão grande o bastante
            r = math.sqrt(a / math.pi)
            k = max(1, int(0.4 * r))
            nucleo = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))).astype(bool)
            anel = m.astype(bool) & ~nucleo
            if nucleo.sum() >= 5 and anel.sum() >= 5:
                d_centro.append(float(lab[..., 0][nucleo].mean() - lab[..., 0][anel].mean()))

    # --- (c) cor ---------------------------------------------------------------------
    cat = _categoria_cor(img)
    n_les_px = max(int(lesao.sum()), 1)
    cor_lesao = {nome: float(((cat == i) & lesao).sum() / n_les_px) for i, nome in enumerate(CORES)}
    g = {nome: float((cat == i)[folha].mean()) for i, nome in enumerate(CORES)}

    # --- (d) posição na folha (só com máscara) ----------------------------------------
    frac_borda = None
    if mascara_folha is not None and lesao.any():
        dist = cv2.distanceTransform(folha.astype(np.uint8), cv2.DIST_L2, 5)
        if dist.max() > 0:
            frac_borda = float((dist[lesao] < 0.25 * dist.max()).mean())

    return {
        # forma do calor
        "area_quente": float(quente.mean()),
        "n_zonas_quentes": int(n_zonas),
        "centro_x": cx, "centro_y": cy,
        "dispersao": float(dispersao),
        # lesões dentro da zona quente
        "n_lesoes": len(ids),
        "prop_afetada": float(lesao.sum() / max(int(folha.sum()), 1)),
        "area_media_lesao": float(np.mean(areas) / N) if areas else 0.0,
        "circularidade": float(np.median(circ)) if circ else None,
        "elongacao": float(np.median(elong)) if elong else None,
        "centro_menos_anel_L": float(np.median(d_centro)) if d_centro else None,
        "delta_E_lesao": float(np.median(dE[lesao])) if lesao.any() else 0.0,
        "frac_lesao_na_borda": frac_borda,
        # cor das lesões e cor geral
        "cor_lesao": cor_lesao,
        "global_amarelo": g["amarelo"],
        "global_avermelhado_purpura": g["avermelhado"] + g["purpura"],
        "global_verde": g["verde"],
    }


NOMES_VETOR = [
    "area_quente", "n_zonas_quentes", "centro_x", "centro_y", "dispersao",
    "n_lesoes", "prop_afetada", "area_media_lesao", "circularidade", "elongacao",
    "centro_menos_anel_L", "delta_E_lesao", "frac_lesao_na_borda",
    *[f"cor_lesao_{c}" for c in CORES],
    "global_amarelo", "global_avermelhado_purpura", "global_verde",
]


def para_vetor(c):
    """Vetor numérico de tamanho fixo (NaN onde a medida não se aplica). Útil se, no futuro,
    você tiver imagens rotuladas por doença e quiser treinar um classificador em cima."""
    v = []
    for nome in NOMES_VETOR:
        if nome.startswith("cor_lesao_"):
            v.append(c["cor_lesao"][nome[len("cor_lesao_"):]])
        else:
            x = c[nome]
            v.append(np.nan if x is None else float(x))
    return np.array(v, np.float32)


# --------------------------------------------------------------------------------------
# 2) CARACTERÍSTICAS -> FRASE DE SINTOMAS (vocabulário do campo 'sinais' da base)
# --------------------------------------------------------------------------------------

_ROTULO_COR = {
    "escuro": "castanho-escuras, quase necróticas",
    "branco": "esbranquiçadas",
    "purpura": "púrpuras",
    "avermelhado": "avermelhadas",
    "pardo": "pardas",
    "amarelo": "amareladas",
}


def tem_sinal_visual(c):
    return (c["n_lesoes"] > 0 and c["prop_afetada"] >= 0.002) \
        or c["global_amarelo"] >= 0.30 or c["global_avermelhado_purpura"] >= 0.30


def descrever_sintomas(c, contexto_extra=""):
    f = []
    if c["n_lesoes"] > 0 and c["prop_afetada"] >= 0.002:
        qtd = "poucas" if c["n_lesoes"] <= 3 else ("várias" if c["n_lesoes"] <= 15 else "numerosas")
        a = c["area_media_lesao"]
        tam = "pontuações pequenas" if a < 0.0015 else ("manchas pequenas" if a < 0.01 else "manchas grandes")
        cores = [_ROTULO_COR[n] for n, fr in sorted(c["cor_lesao"].items(), key=lambda x: -x[1])
                 if fr >= 0.25 and n in _ROTULO_COR][:2]
        frase = f"{qtd.capitalize()} {tam}"
        if cores:
            frase += " " + " e ".join(cores)
        if c["circularidade"] is not None:
            if c["circularidade"] >= 0.75:
                frase += ", arredondadas"
            elif c["circularidade"] <= 0.5:
                frase += ", de contorno irregular"
        if c["centro_menos_anel_L"] is not None:
            if c["centro_menos_anel_L"] >= 8:
                frase += ", com centro mais claro e borda escura"
            elif c["centro_menos_anel_L"] <= -8:
                frase += ", com centro mais escuro"
        f.append(frase)
        if c["frac_lesao_na_borda"] is not None:
            if c["frac_lesao_na_borda"] >= 0.6:
                f.append("Lesões concentradas nas bordas da folha, com aspecto queimado (necrose marginal)")
            elif c["frac_lesao_na_borda"] <= 0.2:
                f.append("Lesões no interior do limbo, longe da borda")
        if c["dispersao"] < 0.12 and c["n_lesoes"] > 1:
            f.append("Lesões concentradas em uma região da folha")
        elif c["dispersao"] >= 0.25:
            f.append("Lesões espalhadas por toda a folha")
        if c["prop_afetada"] >= 0.30:
            f.append("Atinge grande parte da área da folha")
    if c["global_amarelo"] >= 0.30:
        f.append("Amarelecimento (clorose) generalizado da folha")
    if c["global_avermelhado_purpura"] >= 0.30:
        f.append("Avermelhamento ou arroxeamento generalizado da folha")
    texto = "Folha de morangueiro. " + ". ".join(f) + "." if f else ""
    if texto and contexto_extra:
        texto += " " + contexto_extra.strip()
    return texto


# --------------------------------------------------------------------------------------
# 3) BUSCA NO ÍNDICE dados/doencas (somente leitura)
# --------------------------------------------------------------------------------------

_STOP = set("de da do das dos em com sem para por que uma um uns umas nas nos na no as os ao aos ou "
            "se mais muito como entre sobre pode podem ser sao tem ha folha folhas".split())


def _tokens(txt):
    txt = unicodedata.normalize("NFKD", txt.lower())
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    return [t[:4] for t in re.findall(r"[a-z]{3,}", txt) if t not in _STOP]


class BaseDoencas:
    def __init__(self, pasta_base):
        p = Path(pasta_base)
        if (p / "dados" / "doencas").is_dir():
            p = p / "dados" / "doencas"
        with open(p / "chunks.jsonl", encoding="utf-8") as fh:
            self.chunks = [json.loads(l) for l in fh if l.strip()]
        self.emb = np.load(p / "embeddings.npy")
        if self.emb.shape[0] != len(self.chunks):
            raise ValueError("embeddings.npy e chunks.jsonl com tamanhos diferentes")
        docs = []
        for ch in self.chunks:  # 'sinais' pesa 3x: é o resumo visual de cada doença
            docs.append(Counter(_tokens(" ".join(ch.get("sinais", [])) * 3 + " " + ch["titulo"] + " "
                                        + str(ch.get("agente_ou_fator", "")) + " " + ch["texto"])))
        df = Counter(t for d in docs for t in d)
        n = len(docs)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self._dvec = [self._tfidf(d) for d in docs]

    def _tfidf(self, cont):
        v = {t: c * self._idf[t] for t, c in cont.items() if t in self._idf}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / nrm for t, x in v.items()}

    def sim_lexical(self, texto):
        q = self._tfidf(Counter(_tokens(texto)))
        return np.array([sum(x * d.get(t, 0.0) for t, x in q.items()) for d in self._dvec], np.float32)

    def sim_semantica(self, vetor_consulta):
        q = np.asarray(vetor_consulta, np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)
        return self.emb @ q   # embeddings já são L2: produto interno = cosseno


def embutir_consulta(texto, chave_api, modelo="gemini-embedding-001", dim=768, timeout=60):
    """Mesma chamada usada para gerar a base (RETRIEVAL_QUERY, 768 dim, L2)."""
    corpo = json.dumps({"requests": [{
        "model": "models/" + modelo, "content": {"parts": [{"text": texto}]},
        "taskType": "RETRIEVAL_QUERY", "outputDimensionality": dim}]}).encode("utf-8")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:batchEmbedContents"
    req = urllib.request.Request(url, data=corpo, method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": chave_api})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read())
    v = np.asarray(obj["embeddings"][0]["values"], np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def _ordem(sim):
    r = np.empty(len(sim), int)
    r[np.argsort(-sim, kind="stable")] = np.arange(len(sim))
    return r


def ranquear(base, texto, k=3, chave_api=None, vetor_consulta=None, k_rrf=10):
    """Top-k hipóteses. Combina busca semântica (se houver chave/vetor) com lexical via RRF."""
    sims = {"lexical": base.sim_lexical(texto)}
    metodo = "lexical"
    aviso_busca = None
    if vetor_consulta is None and (chave_api or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        try:
            vetor_consulta = embutir_consulta(
                texto, chave_api or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            aviso_busca = f"embedding indisponível ({type(e).__name__}); usei só a busca lexical"
    if vetor_consulta is not None:
        sims["semantica"] = base.sim_semantica(vetor_consulta)
        metodo = "semantica+lexical"

    score = sum(1.0 / (k_rrf + _ordem(s) + 1) for s in sims.values())
    maximo = len(sims) / (k_rrf + 1)
    toks_q = set(_tokens(texto))
    top = []
    for pos, i in enumerate(np.argsort(-score, kind="stable")[:k], 1):
        ch = base.chunks[i]
        bateu = [s for s in ch.get("sinais", []) if (t := set(_tokens(s))) and len(t & toks_q) / len(t) >= 0.5]
        top.append({
            "posicao": pos,
            "id": ch["id"],
            "doenca_ou_fator": ch["titulo"],
            "tipo_causa": ch.get("tipo_causa"),
            "agente_ou_fator": ch.get("agente_ou_fator"),
            "pontuacao_relativa": round(float(score[i] / maximo), 3),   # 0-1, NÃO é probabilidade
            "sim_semantica": round(float(sims["semantica"][i]), 3) if "semantica" in sims else None,
            "sim_lexical": round(float(sims["lexical"][i]), 3),
            "sinais_que_batem": bateu,
            "como_confirmar": ch.get("verificacoes_complementares"),
            "limite": ch.get("limites"),
            "fonte": ch.get("pagina_oficial"),
        })
    return top, metodo, aviso_busca


# --------------------------------------------------------------------------------------
# 4) PONTO DE ENTRADA PARA O AGENTE
# --------------------------------------------------------------------------------------

AVISO = ("Hipóteses para investigar, não diagnóstico: a aparência da folha não confirma o agente causal. "
         "Revisão agronômica independente da base ainda pendente.")


def analisar_folha_ruim(recorte_rgb, cam, pasta_base, mascara_folha=None,
                        chave_api=None, contexto_extra="", base=None, k=3):
    """
    Chame depois que a CNN classificar a folha como ruim. Retorna um dict serializável em JSON:
    características do mapa de calor, a frase de sintomas usada na busca e as k hipóteses.
    Se a zona quente não mostra alteração visual clara, NÃO ranqueia (devolve top3 vazio).
    """
    c = extrair_caracteristicas(recorte_rgb, cam, mascara_folha)
    saida = {"caracteristicas": c, "aviso": AVISO}
    if not tem_sinal_visual(c):
        saida.update(ha_sinal_visual=False, descricao_consulta="", top3=[], metodo_busca=None,
                     mensagem="A zona destacada não mostra alteração visual clara. Tire outra foto, "
                              "mais de perto, com uma ou duas folhas e boa luz.")
        return saida
    base = base or BaseDoencas(pasta_base)
    texto = descrever_sintomas(c, contexto_extra)
    top, metodo, aviso_busca = ranquear(base, texto, k=k, chave_api=chave_api)
    saida.update(ha_sinal_visual=True, descricao_consulta=texto, top3=top, metodo_busca=metodo)
    if aviso_busca:
        saida["aviso_busca"] = aviso_busca
    return saida


# --- se o seu agente (LLM) chama ferramentas por texto, ele não passa arrays: salve em disco ---

def salvar_evidencia(caminho_npz, recorte_rgb, cam, mascara_folha=None):
    """A ferramenta da CNN chama isto; o LLM só repassa o caminho para a ferramenta do ranking."""
    m = np.zeros((1, 1), np.uint8) if mascara_folha is None else np.asarray(mascara_folha, np.uint8)
    np.savez_compressed(caminho_npz, recorte=recorte_rgb, cam=cam, mascara=m,
                        tem_mascara=np.array(mascara_folha is not None))


def analisar_de_arquivo(caminho_npz, pasta_base, **kw):
    z = np.load(caminho_npz)
    return analisar_folha_ruim(z["recorte"], z["cam"], pasta_base,
                               mascara_folha=z["mascara"] if bool(z["tem_mascara"]) else None, **kw)
