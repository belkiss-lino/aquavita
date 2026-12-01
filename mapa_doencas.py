"""
AquaVita · mapa de calor + base de doenças em texto (26/11/2026), usado pelo agente de Diagnóstico.

Duas etapas, com dois índices separados (não se misturam):
  (26/11, pedido do Matheus) o TOP 3 do mapa de calor é o DIAGNÓSTICO PROVÁVEL do agente 2, um norte para o agrônomo.
  1. MAPA DE CALOR: Grad-CAM da v4.3 nos quadrados com doença -> medidas da área quente (% da folha, borda/centro,
     manchas, cor) -> 15 fotos mais parecidas na base base_mapa_calor/ (2.135 folhas doentes com rótulo).
     O voto dos vizinhos é corrigido pelo tamanho de cada doença na base.
  2. BASE DE DOENÇAS (base_doencas/: 21 resumos de Embrapa/Uzum, NC State, Embrapa 2006, vetores gemini-embedding-001):
     ficha da doença provável (sinais, o que conferir, limites) + 3 problemas parecidos para descartar,
     achados pelos vetores já salvos (não chama a API).

O mapa mostra ONDE a rede olhou, não O QUE ela viu. É pista para o agrônomo, não diagnóstico.
Licença: só uso não comercial (rede v4.1 com Tipburn CC BY-NC; fotos iNaturalist CC BY-NC; base de doenças sem licença aberta).
"""
import csv, json
from pathlib import Path
import numpy as np

import analise_folha as af
import mapa_calor_base as mc

PASTA_APP = Path(__file__).resolve().parent
PASTA_MAPA = PASTA_APP / "base_mapa_calor"
PASTA_DOENCAS = PASTA_APP / "base_doencas"

MEDIDAS = ["pct_folha_quente", "n_manchas_quentes", "maior_mancha_pct_folha", "pct_borda", "pct_meio", "pct_centro",
           "cor_verde", "cor_amarelo_laranja", "cor_marrom", "cor_vermelho_roxo", "cor_branco_acinzentado", "cor_escuro",
           "brilho_quente_menos_resto", "saturacao_quente_menos_resto", "textura_quente", "pontos_brancos"]
K_VIZINHOS = 15
LIMIAR_MAPA = 0.50
# classe da base do mapa -> id do agente de Diagnóstico
MAPA_PARA_ID = {"oidio": "oidio", "mancha_folha": "mancha_mycosphaerella", "mancha_angular": "mancha_angular",
                "leaf_scorch": "leaf_scorch"}
# id do agente de Diagnóstico -> resumo na base de doenças em texto
ID_PARA_TEXTO = {"oidio": "avd_oidio_s01", "mancha_mycosphaerella": "avd_micosferela_s01", "mancha_angular": "avd_angular_s01",
                 "leaf_scorch": "avd_diplocarpon_s01", "dendrofoma": "avd_dendrofoma_s01", "gnomonia": "avd_gnomonia_s01",
                 "pestalotiopsis": "avd_pestalotiopsis_s01", "praga": "avd_acaro_s01"}


class MapaDoencas:
    def __init__(self, pasta_mapa=PASTA_MAPA, pasta_doencas=PASTA_DOENCAS):
        with open(Path(pasta_mapa) / "caracteristicas_mapa_calor.csv", encoding="utf-8") as f:
            linhas = [l for l in csv.DictReader(f) if l["v43_classe"] == "folha_ruim"]
        if not linhas:
            raise ValueError("base do mapa de calor vazia")
        num = lambda v: float(v) if v not in ("", None) else 0.0
        X = np.array([[num(l[c]) for c in MEDIDAS] for l in linhas], np.float32)
        self.media, self.desvio = X.mean(0), X.std(0) + 1e-9
        self.X = (X - self.media) / self.desvio
        self.doenca = np.array([l["doenca"] for l in linhas])
        self.fonte = np.array([l["fonte"] for l in linhas])
        self.prior = {d: float((self.doenca == d).mean()) for d in set(self.doenca)}
        p = Path(pasta_doencas)
        self.chunks = [json.loads(l) for l in open(p / "chunks.jsonl", encoding="utf-8") if l.strip()]
        self.E = np.load(p / "embeddings.npy").astype(np.float32)
        self.cfg = json.load(open(p / "configuracao.json", encoding="utf-8"))
        if len(self.chunks) != len(self.E):
            raise ValueError("chunks e vetores da base de doenças não batem")
        self.pos = {c["id"]: i for i, c in enumerate(self.chunks)}
        self.n_fotos = len(linhas)

    # ---------- etapa 1: mapa de calor -> vizinhos
    def mapa_da_foto(self, modelo_v43, caminho_foto):
        im = af.abrir_foto(caminho_foto)
        res, mapa, folha, _, esc = mc.mapa_da_foto(modelo_v43, im)
        d = mc.medir(im, mapa, folha, esc)
        x = (np.array([float(d.get(c) or 0) for c in MEDIDAS], np.float32) - self.media) / self.desvio
        viz = np.argsort(((self.X - x) ** 2).sum(1))[:K_VIZINHOS]
        bruto = {k: float((self.doenca[viz] == k).mean()) / self.prior[k] for k in set(self.doenca[viz])}
        soma = sum(bruto.values())
        votos = sorted(((MAPA_PARA_ID[k], round(v / soma, 3)) for k, v in bruto.items()), key=lambda kv: -kv[1])
        descricao = mc.descricao({**res, **d})
        return {"descricao": descricao[descricao.find("No mapa"):] if "No mapa" in descricao else descricao,
                "votos": dict(votos), "top3": [[k, v] for k, v in votos[:3]], "doenca": votos[0][0], "certeza": votos[0][1],
                "confiavel": votos[0][1] >= LIMIAR_MAPA, "vizinhos": K_VIZINHOS,
                "fontes_vizinhos": sorted(set(self.fonte[viz])), "medidas": {c: d.get(c) for c in MEDIDAS}}

    # ---------- etapa 2: base de doenças em texto
    def fichas(self, ids_doenca, n_parecidas=3):
        alvo_idx = [self.pos[ID_PARA_TEXTO[k]] for k in ids_doenca if k in ID_PARA_TEXTO]
        if not alvo_idx:
            return []
        saida = [self._ficha(i, "provável") for i in alvo_idx]
        alvo = self.E[alvo_idx].mean(0)
        for j in np.argsort(-(self.E @ alvo)):
            if len(saida) >= len(alvo_idx) + n_parecidas:
                break
            if j not in alvo_idx:
                saida.append(self._ficha(int(j), "parecida", float(self.E[j] @ alvo)))
        return saida

    def _ficha(self, i, papel, sim=None):
        c = self.chunks[i]
        return {"papel": papel, "id": c["id"], "titulo": c["titulo"], "tipo_causa": c.get("tipo_causa"),
                "agente": c.get("agente_ou_fator"), "sinais": c.get("sinais") or [], "texto": c["texto"],
                "conferir": c.get("verificacoes_complementares"), "limite": c.get("limites"),
                "instituicao": c.get("instituicao"), "pagina_oficial": c.get("pagina_oficial"),
                "similaridade": None if sim is None else round(sim, 3)}
