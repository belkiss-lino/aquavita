"""
AquaVita · MLOps parte 2: registrar experimentos no MLflow (funciona no Colab, sem servidor).

Onde fica tudo: numa pasta do Google Drive (padrão: MyDrive/AquaVita_mlops/):
  mlflow.db          -> o "caderno" com parâmetros e métricas de cada treino (banco SQLite)
  mlflow_artefatos/  -> arquivos de cada treino (modelo .keras, matriz de confusão, CSVs)
O banco é copiado para /content enquanto o notebook roda e volta para o Drive em salvar() (SQLite direto
no Drive pode travar). Sem Drive, fica em /content e o notebook baixa um .zip no fim.

Uso no notebook:
    import mlflow_aquavita as mfa
    mfa.conectar()                         # monta o Drive e liga o MLflow
    with mfa.novo_treino("v4.6 ajuste fino", tags={"tipo": "retreino"}):
        mfa.registrar_parametros({...})
        mfa.registrar_historico(hist.history)          # curvas época a época
        mfa.registrar_teste_fotos(met, linhas)         # 21 fotos: certas/incertas/erradas + matriz
        mfa.registrar_arquivo("folha_boa_ruim_v4.6.keras", "modelo")
    mfa.salvar()                           # devolve o banco para o Drive
    mfa.tabela()                           # todos os treinos lado a lado
    mfa.abrir_painel()                     # tela do MLflow dentro do Colab
"""
import os, shutil, json, subprocess, time

import mlflow

EXPERIMENTO = "AquaVita folha boa ou ruim"
PASTA_DRIVE_PADRAO = "/content/drive/MyDrive/AquaVita_mlops"
_ESTADO = {"pasta": None, "db_local": None}


def conectar(pasta=None, usar_drive=True):
    """Liga o MLflow. Devolve a pasta onde os registros ficam guardados."""
    if usar_drive and pasta is None:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            pasta = PASTA_DRIVE_PADRAO
        except Exception as erro:
            print(f"ℹ️  Sem Google Drive ({type(erro).__name__}): os registros ficam só nesta sessão; baixe o .zip no fim.")
    pasta = os.path.abspath(pasta or "/content/AquaVita_mlops" if os.path.isdir("/content") else pasta or "AquaVita_mlops")
    os.makedirs(os.path.join(pasta, "mlflow_artefatos"), exist_ok=True)
    db_drive = os.path.join(pasta, "mlflow.db")
    db_local = "/content/mlflow_local.db" if os.path.isdir("/content") else os.path.abspath("mlflow_local.db")
    if os.path.abspath(db_drive) != db_local:
        if os.path.exists(db_drive):
            shutil.copy2(db_drive, db_local)
        elif os.path.exists(db_local):
            os.remove(db_local)
    _ESTADO.update(pasta=pasta, db_local=db_local, db_drive=db_drive)
    mlflow.set_tracking_uri(f"sqlite:///{db_local}")
    if mlflow.get_experiment_by_name(EXPERIMENTO) is None:
        mlflow.create_experiment(EXPERIMENTO, artifact_location="file://" + os.path.join(pasta, "mlflow_artefatos"))
    mlflow.set_experiment(EXPERIMENTO)
    print(f"✅ MLflow ligado. Registros em: {pasta}")
    return pasta


def _contar_fotos_rotuladas(pasta):
    """Quantas das 21 fotos do rotulos_fotos.csv estão dentro da pasta (procura em subpastas também)."""
    import csv
    rotulos_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rotulos_fotos.csv")
    with open(rotulos_csv, encoding="utf-8") as f:
        nomes = {l["arquivo"] for l in csv.DictReader(f)}
    achadas = set()
    for _, _, arquivos in os.walk(pasta):
        achadas |= nomes & set(arquivos)
    return len(achadas), len(nomes)


def fotos_de_teste(destino="/content/fotos_teste"):
    """As 21 fotos de teste. Procura nesta ordem: pasta já aberta nesta sessão, fotomorangos.zip na pasta
    AquaVita_mlops do Drive, qualquer zip com 'morango' no nome no Drive ou no /content; se não achar, pede o upload
    (qualquer nome de .zip serve) e guarda a cópia no Drive. Devolve a pasta, ou None com o motivo na tela.
    As fotos ficam só no SEU Drive (privado); nunca vão para o MLflow nem para o GitHub abertas."""
    import glob, zipfile
    if os.path.isdir(destino) and _contar_fotos_rotuladas(destino)[0]:
        n, total = _contar_fotos_rotuladas(destino)
        print(f"✅ Fotos de teste já abertas em {destino} ({n} de {total})")
        return destino
    pasta = _ESTADO.get("pasta") or "."
    zip_drive = os.path.join(pasta, "fotomorangos.zip")
    candidatos = [zip_drive] + sorted(set(
        glob.glob("/content/drive/MyDrive/*morango*.zip") + glob.glob("/content/drive/MyDrive/*/*morango*.zip") +
        glob.glob("/content/*morango*.zip")))
    origem = next((c for c in candidatos if os.path.exists(c)), None)
    if origem is None:
        try:
            from google.colab import files
        except Exception:
            print(f"❌ Não achei as fotos de teste. Coloque o fotomorangos.zip em {zip_drive}")
            return None
        print("📤 Clique em 'Escolher arquivos' e escolha o fotomorangos.zip (as 21 fotos de teste).")
        print("   Só precisa fazer isso uma vez: a cópia fica no seu Drive, em AquaVita_mlops/.")
        enviados = files.upload()
        zips = {n: c for n, c in (enviados or {}).items() if n.lower().endswith(".zip")}
        if not zips:
            print("❌ Nenhum .zip enviado. Rode esta célula de novo e escolha o fotomorangos.zip.")
            return None
        with open(zip_drive, "wb") as f:
            f.write(next(iter(zips.values())))
        origem = zip_drive
    elif origem != zip_drive and os.path.isdir(pasta):
        import shutil
        shutil.copy2(origem, zip_drive)                    # da próxima vez já acha no lugar certo
    os.makedirs(destino, exist_ok=True)
    try:
        with zipfile.ZipFile(origem) as z:
            z.extractall(destino)
    except zipfile.BadZipFile:
        print(f"❌ {os.path.basename(origem)} não é um .zip válido. Apague-o do Drive e envie o fotomorangos.zip de novo.")
        return None
    n, total = _contar_fotos_rotuladas(destino)
    if n == 0:
        print(f"❌ O zip abriu, mas não tem nenhuma das {total} fotos de teste (morango1.jpg ... oidio.jpg). "
              f"Confira se é o fotomorangos.zip certo.")
        return None
    aviso = "" if n == total else f" ⚠️ faltam {total - n} (o teste vai apontar quais)"
    print(f"✅ Fotos de teste prontas em {destino}: {n} de {total}{aviso}")
    return destino


def novo_treino(nome, tags=None):
    """Abre um 'run' (um treino ou um teste). Use com 'with'."""
    return mlflow.start_run(run_name=nome, tags=tags or {})


def registrar_parametros(params):
    plano = {}
    for k, v in params.items():
        plano[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
    mlflow.log_params(plano)


def registrar_historico(history):
    """history = hist.history do Keras: perda e acurácia de treino e validação a cada época."""
    for nome, valores in history.items():
        for epoca, v in enumerate(valores):
            mlflow.log_metric(nome, float(v), step=epoca)
    mlflow.log_metric("epocas_treinadas", len(next(iter(history.values()), [])))


def _figura_matriz(matriz, titulo):
    import matplotlib
    import matplotlib.pyplot as plt
    linhas = ["folha_boa", "folha_ruim"]
    colunas = ["folha_boa", "folha_ruim", "incerto"]
    dados = [[matriz[e][p] for p in colunas] for e in linhas]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.imshow(dados, cmap="Greens")
    for i in range(2):
        for j in range(3):
            cor = "red" if (i == 1 and j == 0 and dados[i][j]) else "black"
            ax.text(j, i, dados[i][j], ha="center", va="center", fontsize=14, color=cor, weight="bold")
    ax.set_xticks(range(3), colunas); ax.set_yticks(range(2), linhas)
    ax.set_xlabel("a rede disse"); ax.set_ylabel("esperado"); ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    return fig


def registrar_teste_fotos(met, linhas, prefixo="fotos21"):
    """Métricas do teste nas fotos do grupo (vem de avaliar_fotos.metricas) + matriz de confusão + CSV por foto."""
    import matplotlib.pyplot as plt
    for k, v in met.items():
        if isinstance(v, (int, float)):
            mlflow.log_metric(f"{prefixo}_{k}", float(v))
    fig = _figura_matriz(met["matriz_confusao"], f"{met['fotos']} fotos: {met['certas']} certas, {met['incertas']} incertas, {met['erradas']} erradas")
    mlflow.log_figure(fig, f"{prefixo}_matriz_confusao.png")
    plt.close(fig)
    mlflow.log_dict({"metricas": met, "por_foto": linhas}, f"{prefixo}_resultado.json")
    mlflow.set_tag("doenca_passou", "SIM" if met["doencas_passaram"] else "não")


def registrar_arquivo(caminho, pasta=None):
    mlflow.log_artifact(caminho, artifact_path=pasta)


def salvar():
    """Devolve o banco para o Drive (rode no fim). Sem Drive, baixa um .zip com tudo."""
    db_local, db_drive = _ESTADO.get("db_local"), _ESTADO.get("db_drive")
    if not db_local:
        print("Rode conectar() antes.")
        return
    if os.path.abspath(db_drive) != db_local:
        shutil.copy2(db_local, db_drive)
    pasta = _ESTADO["pasta"]
    if not pasta.startswith("/content/drive"):
        arq = shutil.make_archive("/content/AquaVita_mlops" if os.path.isdir("/content") else "AquaVita_mlops", "zip", pasta)
        try:
            from google.colab import files
            files.download(arq)
        except Exception:
            pass
        print(f"💾 Sem Drive: baixe {arq} (registros do MLflow).")
    else:
        print(f"💾 Registros salvos no Drive: {pasta}")


def tabela(colunas=None):
    """Todos os treinos lado a lado, do mais novo para o mais velho."""
    import pandas as pd
    df = mlflow.search_runs(experiment_names=[EXPERIMENTO], order_by=["attributes.start_time DESC"])
    if df.empty:
        print("Nenhum treino registrado ainda.")
        return df
    colunas = colunas or ["tags.mlflow.runName", "start_time", "tags.status", "tags.doenca_passou",
                          "metrics.fotos21_certas", "metrics.fotos21_incertas", "metrics.fotos21_erradas",
                          "metrics.fotos21_doencas_passaram", "metrics.fotos21_alarmes_falsos",
                          "metrics.teste_acuracia", "metrics.teste_recall_ruim", "params.versao"]
    colunas = [c for c in colunas if c in df.columns]
    t = df[colunas].copy()
    t.columns = [c.split(".", 1)[-1].replace("mlflow.runName", "treino") for c in colunas]
    return t


def abrir_painel(porta=5000):
    """Abre a tela do MLflow numa janela do Colab (gráficos, comparação, arquivos)."""
    subprocess.Popen(["mlflow", "ui", "--backend-store-uri", f"sqlite:///{_ESTADO['db_local']}",
                      "--port", str(porta), "--host", "127.0.0.1",
                      # o Colab abre o painel por um endereço próprio (*.googleusercontent.com / *.colab.dev);
                      # o servidor só escuta dentro da máquina do Colab, então liberar o "Host" aqui é seguro
                      "--allowed-hosts", "*", "--cors-allowed-origins", "*"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(8)
    try:
        from google.colab import output
        output.serve_kernel_port_as_window(porta, anchor_text="👉 Abrir o painel do MLflow")
    except Exception:
        print(f"Abra http://127.0.0.1:{porta} no navegador.")
