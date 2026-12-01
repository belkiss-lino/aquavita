"""
AquaVita · MLOps parte 4: lê o log anônimo do app (logs/monitor_aquavita.csv) e diz se as fotos mudaram.

Uso:
    python mlops/relatorio_monitor.py logs/monitor_aquavita.csv --saida relatorio_monitor

Compara cada semana com a referência da v4.3 nas fotos de teste (mlops/referencia_v4_3.json) e com as
primeiras semanas de uso. Acende um alerta quando, numa semana com pelo menos 20 fotos:
  - a taxa de "incerto" da rede sobe mais de 15 pontos acima da referência;
  - a confiança média cai mais de 0,10;
  - a rede não acha folha em mais de 20% das fotos;
  - o brilho médio ou a fração verde das fotos muda mais de 0,10 em relação às primeiras semanas;
  - o PSI da confiança (mede o quanto a distribuição mudou) passa de 0,25.
Alerta não troca nada sozinho: é o sinal para juntar as fotos incertas, confirmar e retreinar (parte 5).
"""
import os, sys, json, argparse

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
MIN_FOTOS_SEMANA = 20


def psi(base, atual, faixas=5):
    """Population Stability Index: < 0,1 estável; 0,1 a 0,25 mudou um pouco; > 0,25 mudou muito."""
    base, atual = np.asarray(base, float), np.asarray(atual, float)
    if len(base) < 30 or len(atual) < 30:          # com poucas fotos o PSI dá alarme à toa
        return float("nan")
    cortes = np.unique(np.quantile(base, np.linspace(0, 1, faixas + 1)))
    if len(cortes) < 3:
        return float("nan")
    cortes[0], cortes[-1] = -np.inf, np.inf
    b = np.histogram(base, cortes)[0] / len(base) + 1e-4
    a = np.histogram(atual, cortes)[0] / len(atual) + 1e-4
    return float(np.sum((a - b) * np.log(a / b)))


def ler_log(caminhos):
    df = pd.concat([pd.read_csv(c) for c in caminhos], ignore_index=True)
    df["dia"] = pd.to_datetime(df["dia"])
    for c in ("confianca", "maior_chance_doenca", "fracao_borrada", "brilho", "fracao_verde", "quadrados"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["semana"] = df["dia"].dt.to_period("W-SUN").dt.start_time.dt.date
    return df


def resumo_semanal(df):
    g = df.groupby("semana")
    return pd.DataFrame({
        "fotos": g.size(),
        "incerto_rede": g["classe_rede"].apply(lambda s: (s == "incerto").mean()),
        "incerto_final": g["classe_final"].apply(lambda s: (s == "incerto").mean()),
        "folha_ruim": g["classe_final"].apply(lambda s: (s == "folha_ruim").mean()),
        "decidiu_gemini": g["decidiu"].apply(lambda s: s.astype(str).str.contains("Gemini").mean()),
        "sem_folha": g["achou_folha"].apply(lambda s: 1 - s.mean()),
        "confianca_media": g["confianca"].mean(),
        "borrada_media": g["fracao_borrada"].mean(),
        "brilho_medio": g["brilho"].mean(),
        "verde_medio": g["fracao_verde"].mean(),
        "modelo": g["modelo_versao"].agg(lambda s: ", ".join(sorted(set(map(str, s))))),
    }).round(3)


def alertas(df, sem, ref):
    avisos = []
    semanas = list(sem.index)
    inicio = df[df["semana"].isin(semanas[:2])]               # primeiras 2 semanas = como as fotos eram no começo
    for s in semanas:
        linha = sem.loc[s]
        if linha["fotos"] < MIN_FOTOS_SEMANA:
            continue
        if linha["incerto_rede"] > ref["taxa_incerto"] + 0.15:
            avisos.append(f"{s}: rede em dúvida em {linha['incerto_rede']:.0%} das fotos (teste: {ref['taxa_incerto']:.0%})")
        if linha["confianca_media"] < ref["confianca_media"] - 0.10:
            avisos.append(f"{s}: confiança média {linha['confianca_media']:.2f} (teste: {ref['confianca_media']:.2f})")
        if linha["sem_folha"] > 0.20:
            avisos.append(f"{s}: a rede não achou folha em {linha['sem_folha']:.0%} das fotos")
        if s not in semanas[:2] and len(inicio) >= MIN_FOTOS_SEMANA:
            for col, nome in (("brilho", "brilho"), ("fracao_verde", "fração verde")):
                d = linha[f"{'brilho_medio' if col == 'brilho' else 'verde_medio'}"] - inicio[col].mean()
                if abs(d) > 0.10:
                    avisos.append(f"{s}: {nome} das fotos mudou {d:+.2f} em relação ao começo")
            p = psi(inicio["confianca"].dropna(), df[df["semana"] == s]["confianca"].dropna())
            if p == p and p > 0.25:
                avisos.append(f"{s}: a distribuição da confiança mudou muito (PSI {p:.2f})")
    return avisos


def grafico(sem, ref, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = [str(s) for s in sem.index]
    ax[0].plot(x, sem["incerto_rede"], marker="o", label="rede em dúvida")
    ax[0].plot(x, sem["incerto_final"], marker="o", label="incerto no fim (depois do Gemini)")
    ax[0].axhline(ref["taxa_incerto"], ls="--", c="gray", label="teste v4.3")
    ax[0].axhline(ref["taxa_incerto"] + 0.15, ls=":", c="red", label="alerta")
    ax[0].set_title("Fotos em dúvida por semana"); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=8)
    ax[1].plot(x, sem["confianca_media"], marker="o", label="confiança média")
    ax[1].axhline(ref["confianca_media"], ls="--", c="gray", label="teste v4.3")
    ax[1].axhline(ref["confianca_media"] - 0.10, ls=":", c="red", label="alerta")
    ax[1].set_title("Confiança da rede por semana"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=8)
    for a in ax:
        a.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout(); fig.savefig(caminho, dpi=120); plt.close(fig)


def _tabela_md(df):
    try:
        return df.to_markdown()            # precisa do pacote tabulate (o Colab já tem)
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def main():
    p = argparse.ArgumentParser(description="AquaVita: relatório do monitor (data drift)")
    p.add_argument("logs", nargs="+", help="um ou mais monitor_aquavita.csv")
    p.add_argument("--referencia", default=os.path.join(AQUI, "referencia_v4_3.json"))
    p.add_argument("--saida", default="relatorio_monitor")
    a = p.parse_args()
    with open(a.referencia, encoding="utf-8") as f:
        ref = json.load(f)["metricas"]
    df = ler_log(a.logs)
    sem = resumo_semanal(df)
    avisos = alertas(df, sem, ref)
    os.makedirs(a.saida, exist_ok=True)
    sem.to_csv(os.path.join(a.saida, "resumo_semanal.csv"))
    grafico(sem, ref, os.path.join(a.saida, "monitor.png"))
    texto = [f"# Monitor AquaVita: {len(df)} fotos de {df['dia'].min().date()} a {df['dia'].max().date()}", "",
             _tabela_md(sem), ""]
    texto += (["## ⚠️ Alertas"] + [f"- {x}" for x in avisos] +
              ["", "Próximo passo: confirmar as fotos incertas com o agrônomo e retreinar (parte 5)."]) if avisos \
        else ["## ✅ Sem alertas: as fotos continuam parecidas com as do teste."]
    with open(os.path.join(a.saida, "relatorio.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(texto) + "\n")
    print("\n".join(texto))
    return 0


if __name__ == "__main__":
    sys.exit(main())
