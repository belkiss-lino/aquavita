"""
AquaVita · MLOps · avaliar um modelo nas fotos de teste (usado pelo GitHub Actions e pelos notebooks do Colab).

Uso:
    python mlops/avaliar_fotos.py --fotos pasta_das_fotos --modelo modelo/folha_boa_ruim_v4.1.keras

O que faz:
  1. roda a mesma análise do app (analise_folha.py do app: recorte + rede + regra v4.3) em cada foto;
  2. compara com o rótulo de mlops/rotulos_fotos.csv (folha_boa / folha_ruim);
  3. conta certas, incertas e erradas, e separa os dois tipos de erro:
       - DOENÇA PASSOU: era folha_ruim e a rede disse folha_boa  -> o teste FALHA (pior erro);
       - alarme falso: era folha_boa e a rede disse folha_ruim  -> só avisa;
  4. salva resultado_teste.json, resultado_por_foto.csv e resumo.md na pasta --saida.

"incerto" não é erro: o app pede outra foto (ou manda para o Gemini).
"""
import os, sys, csv, json, time, argparse

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
CLASSES_PREVISTAS = ["folha_boa", "folha_ruim", "incerto"]


def ler_rotulos(caminho):
    with open(caminho, encoding="utf-8") as f:
        return {l["arquivo"]: l["esperado"] for l in csv.DictReader(f)}


def achar_fotos(pasta, rotulos):
    """Procura cada foto do rótulo dentro da pasta (inclusive em subpastas, ex.: fotomorangos/)."""
    achadas = {}
    for raiz, _, arquivos in os.walk(pasta):
        for a in arquivos:
            if a in rotulos and a not in achadas:
                achadas[a] = os.path.join(raiz, a)
    return achadas


def avaliar(modelo, pasta_fotos, rotulos, pasta_src=None):
    """modelo = caminho do .keras ou o dicionário já carregado por analise_folha.carregar_modelo."""
    # analise_folha.py pode estar na raiz do repositório (como hoje) ou em src/
    for p in ([pasta_src] if pasta_src else [os.path.join(RAIZ, "src"), RAIZ]):
        if p not in sys.path:
            sys.path.insert(0, p)
    import analise_folha
    m = analise_folha.carregar_modelo(modelo) if isinstance(modelo, str) else modelo
    fotos = achar_fotos(pasta_fotos, rotulos)
    faltando = sorted(set(rotulos) - set(fotos))
    linhas = []
    for nome in sorted(fotos, key=lambda n: (rotulos[n], n)):
        inicio = time.time()
        r = analise_folha.analisar(m, fotos[nome], com_imagens=False)
        esperado, previsto = rotulos[nome], r["classe"]
        if previsto == "incerto":
            situacao = "incerta"
        elif previsto == esperado:
            situacao = "certa"
        elif esperado == "folha_ruim":
            situacao = "DOENÇA PASSOU"
        else:
            situacao = "alarme falso"
        linhas.append({"arquivo": nome, "esperado": esperado, "previsto": previsto, "situacao": situacao,
                       "confianca": r["confianca"], "maior_chance_doenca": r["recorte"]["maior_chance_doenca"],
                       "quadrados": r["recorte"]["quadrados"], "observacao": r["observacao"],
                       "segundos": round(time.time() - inicio, 2)})
    return m, linhas, faltando


def metricas(linhas):
    n = len(linhas)
    conta = lambda s: sum(1 for l in linhas if l["situacao"] == s)
    certas, incertas = conta("certa"), conta("incerta")
    passou, falso = conta("DOENÇA PASSOU"), conta("alarme falso")
    ruins = [l for l in linhas if l["esperado"] == "folha_ruim"]
    boas = [l for l in linhas if l["esperado"] == "folha_boa"]
    decididas = certas + passou + falso
    matriz = {e: {p: sum(1 for l in linhas if l["esperado"] == e and l["previsto"] == p) for p in CLASSES_PREVISTAS}
              for e in ("folha_boa", "folha_ruim")}
    return {
        "fotos": n, "certas": certas, "incertas": incertas, "erradas": passou + falso,
        "doencas_passaram": passou, "alarmes_falsos": falso,
        "taxa_incerto": round(incertas / n, 4) if n else 0.0,
        "acuracia_decididas": round(certas / decididas, 4) if decididas else 0.0,
        "ruins_pegas": round(sum(l["previsto"] == "folha_ruim" for l in ruins) / len(ruins), 4) if ruins else 0.0,
        "boas_aprovadas": round(sum(l["previsto"] == "folha_boa" for l in boas) / len(boas), 4) if boas else 0.0,
        "confianca_media": round(sum(l["confianca"] for l in linhas) / n, 4) if n else 0.0,
        "matriz_confusao": matriz,
    }


def resumo_md(met, linhas, faltando, versao, regra, referencia=None):
    ok = met["doencas_passaram"] == 0 and not faltando
    t = [f"## {'✅ Passou' if ok else '❌ Falhou'}: modelo {versao} (regra {regra}) nas {met['fotos']} fotos de teste", "",
         f"**{met['certas']} certas · {met['incertas']} incertas · {met['erradas']} erradas** "
         f"(doença que passou como boa: **{met['doencas_passaram']}**, alarme falso: {met['alarmes_falsos']})", ""]
    if referencia:
        t.append(f"Referência v4.3: {referencia['certas']} certas · {referencia['incertas']} incertas · "
                 f"{referencia['erradas']} erradas (doença passou: {referencia['doencas_passaram']}).")
        if met["certas"] < referencia["certas"]:
            t.append("⚠️ Acertou menos que a v4.3. Não troque o modelo do app por este.")
        t.append("")
    if faltando:
        t += [f"❌ Fotos que estão no rótulo mas não foram achadas: {', '.join(faltando)}", ""]
    m = met["matriz_confusao"]
    t += ["| esperado \\ rede disse | folha_boa | folha_ruim | incerto |", "|---|---|---|---|"]
    for e in ("folha_boa", "folha_ruim"):
        t.append(f"| {e} | {m[e]['folha_boa']} | {m[e]['folha_ruim']} | {m[e]['incerto']} |")
    t += ["", "| foto | esperado | rede disse | situação | confiança |", "|---|---|---|---|---|"]
    for l in linhas:
        marca = "❌ " if l["situacao"] == "DOENÇA PASSOU" else ""
        t.append(f"| {l['arquivo']} | {l['esperado']} | {l['previsto']} | {marca}{l['situacao']} | {l['confianca']:.2f} |")
    return "\n".join(t) + "\n", ok


def salvar(pasta, met, linhas, md, extra):
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "resultado_teste.json"), "w", encoding="utf-8") as f:
        json.dump({**extra, "metricas": met}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(pasta, "resultado_por_foto.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()) if linhas else ["arquivo"])
        w.writeheader()
        w.writerows(linhas)
    with open(os.path.join(pasta, "resumo.md"), "w", encoding="utf-8") as f:
        f.write(md)


def main():
    p = argparse.ArgumentParser(description="AquaVita: testar o modelo nas fotos de teste")
    p.add_argument("--fotos", required=True, help="pasta com as fotos (pode ter subpastas)")
    p.add_argument("--modelo", default=None, help="arquivo .keras (padrão: o mais novo de modelo/)")
    p.add_argument("--rotulos", default=os.path.join(AQUI, "rotulos_fotos.csv"))
    p.add_argument("--referencia", default=os.path.join(AQUI, "referencia_v4_3.json"))
    p.add_argument("--saida", default="resultado_teste")
    a = p.parse_args()

    if a.modelo:
        modelos = [a.modelo]
    else:                                   # testa TODOS os .keras de modelo/ (deixe só o modelo do app lá)
        import glob
        modelos = sorted(glob.glob(os.path.join(RAIZ, "modelo", "*.keras")))
        if not modelos:
            sys.exit("❌ Nenhum .keras na pasta modelo/.")

    rotulos = ler_rotulos(a.rotulos)
    referencia = None
    if a.referencia and os.path.exists(a.referencia):
        with open(a.referencia, encoding="utf-8") as f:
            referencia = json.load(f)["metricas"]
    todos_ok = True
    for modelo in modelos:
        m, linhas, faltando = avaliar(modelo, a.fotos, rotulos)
        met = metricas(linhas)
        import analise_folha
        md, ok = resumo_md(met, linhas, faltando, m["versao"], analise_folha.REGRA, referencia)
        saida = a.saida if len(modelos) == 1 else os.path.join(a.saida, m["versao"])
        salvar(saida, met, linhas, md, {"modelo": os.path.basename(modelo), "versao": m["versao"],
                                        "regra": analise_folha.REGRA, "faltando": faltando})
        print(md)
        if os.environ.get("GITHUB_STEP_SUMMARY"):             # aparece bonito na página do Actions
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(md + "\n")
        todos_ok = todos_ok and ok
    if not todos_ok:
        print("❌ TESTE FALHOU: alguma doença passou como folha boa (ou faltou foto). Não use este modelo no app.")
        sys.exit(1)
    print("✅ TESTE PASSOU: nenhuma doença passou como folha boa.")

if __name__ == "__main__":
    main()
