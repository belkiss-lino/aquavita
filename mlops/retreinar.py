"""
AquaVita · MLOps parte 5: retreinar com fotos confirmadas e só trocar o modelo se ganhar da v4.3.

Fotos confirmadas = fotos que o app marcou "incerto" (ou errou) e que o grupo/agrônomo conferiu e separou em
    fotos_confirmadas/folha_boa/   e   fotos_confirmadas/folha_ruim/

Como vira treino (mesmo recorte do app, analise_folha.py):
  - folha_boa: a foto inteira e TODOS os quadrados de folha entram como boa (folha sadia = todo pedaço sadio);
  - folha_ruim: a foto inteira e só os quadrados em que a rede atual já viu algum sinal (>= 50%) entram como ruim
    (numa folha doente, nem todo pedaço tem mancha; marcar todos como ruim ensinaria errado).
Treino = AJUSTE FINO rápido: parte da rede atual (v4.1), congela as camadas de convolução (o que ela já sabe
de bordas, cores e manchas) e treina só o fim, com taxa de aprendizado baixa. Assim ela não esquece o que sabia.
Para um retreino completo (do zero, com todos os datasets), use o notebook de treino com MLflow e ponha as
fotos confirmadas em fotos_grupo/treinar/.

Regra de troca (mesma ideia do GitHub Actions):
  o novo modelo só é APROVADO se, nas fotos de teste,
    1. nenhuma doença passar como boa;
    2. acertar pelo menos tanto quanto a v4.3 e não errar mais;
    3. e for melhor em alguma coisa (mais certas ou menos incertas).
As fotos de teste NUNCA podem entrar no treino: o código confere pelo conteúdo (md5) e tira as repetidas.
"""
import os, sys, glob, hashlib, json

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
EXTENSOES = (".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".heic")


def md5(caminho):
    with open(caminho, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def listar(pasta):
    return sorted(p for p in glob.glob(os.path.join(pasta, "**", "*"), recursive=True) if p.lower().endswith(EXTENSOES))


def montar_dados(m, pasta_confirmadas, pasta_fotos_teste=None, limiar_quadrado_ruim=0.5):
    """Devolve (x, y, grupo, relatorio). grupo = índice da foto de origem (para separar validação por foto)."""
    import analise_folha as af
    proibidas = {md5(p) for p in listar(pasta_fotos_teste)} if pasta_fotos_teste else set()
    x, y, grupo, rel = [], [], [], {"folha_boa": 0, "folha_ruim": 0, "tiradas_por_serem_do_teste": [], "sem_quadrado_ruim": []}
    n_foto = 0
    for classe, rotulo in (("folha_boa", af.BOA), ("folha_ruim", af.RUIM)):
        for caminho in listar(os.path.join(pasta_confirmadas, classe)):
            if md5(caminho) in proibidas:
                rel["tiradas_por_serem_do_teste"].append(os.path.basename(caminho))
                continue
            im = af.abrir_foto(caminho)
            caixas, _ = af.quadrados_de_folha(im)
            recortes = [af.preparar(im.crop(c)) for c in caixas]
            if rotulo == af.RUIM and recortes:
                q = m["modelo"].predict(np.stack(recortes), verbose=0)[:, af.RUIM]
                recortes = [r for r, qq in zip(recortes, q) if qq >= limiar_quadrado_ruim]
                if not recortes:
                    rel["sem_quadrado_ruim"].append(os.path.basename(caminho))
            for arr in [af.preparar(im)] + recortes:
                x.append(arr); y.append(rotulo); grupo.append(n_foto)
            rel[classe] += 1
            n_foto += 1
    rel["exemplos"] = len(y)
    rel["exemplos_boa"] = int(sum(1 for v in y if v == af.BOA))
    rel["exemplos_ruim"] = int(sum(1 for v in y if v == af.RUIM))
    if not y:
        return None, None, None, rel
    return np.stack(x).astype(np.float32), np.array(y), np.array(grupo), rel


def ajuste_fino(caminho_modelo_atual, x, y, grupo, epocas=8, taxa=1e-4, lote=16, semente=42):
    """Treina a cópia da rede atual. Devolve (modelo_novo, history, params)."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(semente)
    import analise_folha as af
    modelo = af.carregar_modelo(caminho_modelo_atual)["modelo"]      # tem plano B se a versão do Keras for outra
    congeladas = 0
    for camada in modelo.layers:
        if isinstance(camada, tf.keras.layers.Conv2D):
            camada.trainable = False
            congeladas += 1
    rng = np.random.default_rng(semente)
    fotos = np.unique(grupo)
    rng.shuffle(fotos)
    n_val = max(1, len(fotos) // 5) if len(fotos) >= 5 else 0          # 20% das FOTOS para validação
    val = np.isin(grupo, fotos[:n_val])
    contagem = np.bincount(y, minlength=2).astype(float)
    pesos = {k: (len(y) / (2 * contagem[k]) if contagem[k] else 1.0) for k in (0, 1)}    # classes equilibradas
    modelo.compile(optimizer=tf.keras.optimizers.Adam(taxa), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = modelo.fit(x[~val], y[~val], validation_data=(x[val], y[val]) if val.any() else None,
                      epochs=epocas, batch_size=lote, class_weight=pesos, verbose=2,
                      callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss" if val.any() else "loss",
                                                                  patience=3, restore_best_weights=True)])
    params = {"tipo": "ajuste fino", "base": os.path.basename(caminho_modelo_atual), "epocas_max": epocas,
              "taxa_aprendizado": taxa, "lote": lote, "camadas_conv_congeladas": congeladas,
              "exemplos_treino": int((~val).sum()), "exemplos_validacao": int(val.sum()),
              "fotos_validacao": int(n_val), "peso_boa": round(float(pesos[0]), 3), "peso_ruim": round(float(pesos[1]), 3)}
    return modelo, hist.history, params


def ganhou(novo, ref):
    """Regra de troca. Devolve (aprovado, motivo)."""
    if novo["doencas_passaram"] > 0:
        return False, f"{novo['doencas_passaram']} doença(s) passaram como folha boa"
    if novo["certas"] < ref["certas"]:
        return False, f"acertou menos ({novo['certas']} contra {ref['certas']} da v4.3)"
    if novo["erradas"] > ref["erradas"]:
        return False, f"errou mais ({novo['erradas']} contra {ref['erradas']} da v4.3)"
    if novo["certas"] == ref["certas"] and novo["incertas"] >= ref["incertas"]:
        return False, "empatou com a v4.3 (não vale a troca)"
    return True, f"{novo['certas']} certas e {novo['incertas']} incertas, contra {ref['certas']} e {ref['incertas']} da v4.3"
