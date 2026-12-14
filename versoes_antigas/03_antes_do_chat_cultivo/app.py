"""
AquaVita · app de fotos (servidor).

Rodar:   python app.py            -> abre http://localhost:8000
Opções:  python app.py --modelo outra_rede.keras --porta 8000 --sem-navegador

Rotas:
  GET  /             a tela (pasta web/)
  GET  /saude        diz se o modelo está carregado e qual versão
  POST /analisar     recebe a foto (campo "foto": jpg, png ou webp) e devolve a análise em JSON
  POST /perguntar    reservado para o agente de Cultivo (Gemini + RAG). Ainda não ligado.
"""
import os, sys, argparse, threading, webbrowser

from flask import Flask, jsonify, request, send_from_directory

import analise_folha

PASTA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
TIPOS_ACEITOS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024          # fotos até 25 MB
MODELO = None                                                 # carregado uma vez no início


# ----------------------------------------------------------------------
# Textos da resposta. Quando o agente de Cultivo entrar, as "dicas" podem vir dele.
# ----------------------------------------------------------------------
DICAS_FOTO = [
    "Chegue mais perto: uma ou duas folhas ocupando quase toda a foto.",
    "Use boa luz, de preferência luz do dia, sem sombra forte em cima da folha.",
    "Deixe a folha em foco (toque na tela do celular em cima dela antes de tirar).",
    "Evite morangos, flores e muita terra no fundo.",
]


def montar_mensagem(r):
    if r["classe"] == "folha_ruim":
        r["titulo"] = "Folha com sinal de doença"
        r["texto"] = ("Encontrei um sinal de problema nesta folha (mancha de doença ou queima das bordas). "
                      "A foto mostra que há algo errado, mas não diz qual doença é.")
        r["dicas_titulo"] = "O que fazer agora"
        r["dicas"] = [
            "Separe a planta das outras, se possível.",
            "Retire as folhas com manchas e jogue fora, longe do canteiro.",
            "Regue no substrato, sem molhar as folhas.",
            "Mostre a planta a um agrônomo para saber qual é o problema.",
        ]
    elif r["classe"] == "folha_boa":
        r["titulo"] = "Folha saudável!"
        r["texto"] = "Não encontrei manchas, queimaduras nem pó branco nesta folha."
        r["dicas_titulo"] = "Para continuar assim"
        r["dicas"] = [
            "Olhe as folhas uma vez por semana, também por baixo.",
            "Se aparecer alguma mancha nova, mande outra foto.",
        ]
    else:
        r["titulo"] = "Não tenho certeza"
        if not r["achou_folha"]:
            r["texto"] = "Não achei folha nesta foto. Pode me mandar outra, mais de perto?"
        elif r.get("observacao", "").startswith("possível mancha"):
            r["texto"] = ("Vi uma possível mancha em um lugar só da foto e não quero dar alarme à toa. "
                          "Pode tirar uma foto de perto dessa folha?")
        elif r["recorte"].get("fracao_borrada", 0) >= 0.3:          # v4.2: foto borrada
            r["texto"] = ("Parte da foto está borrada (fora de foco), e assim eu não consigo ver bem a folha. "
                          "Pode tirar outra, com a folha em foco?")
        else:
            r["texto"] = "Não consegui decidir se a folha está saudável ou doente. Pode me mandar outra foto?"
        r["dicas_titulo"] = "Como tirar uma foto melhor"
        r["dicas"] = DICAS_FOTO
    r["fonte_dicas"] = "dicas gerais"         # depois: "agente de Cultivo" com as fontes das apostilas
    return r


def responder_pergunta(texto):
    """LUGAR DO AGENTE DE CULTIVO (Gemini + RAG), ainda não ligado.
    Para ligar depois, algo como:
        agente = AquaVitaReAct(PASTA_BASE, cliente, types)       # do caderno AquaVita_Cultivo_1.0
        saida = agente.responder(texto, detalhes='')
        return {"pronto": True, "resposta": saida["resposta"], "fontes": ...}
    """
    return {
        "pronto": False,
        "resposta": "As perguntas por texto chegam em breve, com o agente de Cultivo. "
                    "Por enquanto, mande a foto de uma folha de morango que eu digo se ela está saudável. 📷",
    }


# ----------------------------------------------------------------------
# Rotas
# ----------------------------------------------------------------------
@app.get("/")
def tela():
    return send_from_directory(PASTA_WEB, "index.html")


@app.get("/<path:arquivo>")
def arquivos(arquivo):
    return send_from_directory(PASTA_WEB, arquivo)


@app.get("/saude")
def saude():
    return jsonify(ok=MODELO is not None, modelo_versao=MODELO and MODELO["versao"],
                   modelo_arquivo=MODELO and MODELO["arquivo"], regra=analise_folha.REGRA, cultivo_ligado=False)


@app.post("/analisar")
def analisar():
    foto = request.files.get("foto")
    if foto is None or not foto.filename:
        return jsonify(erro="Nenhuma foto recebida. Envie no campo 'foto'."), 400
    ext = os.path.splitext(foto.filename.lower())[1]
    if ext and ext not in TIPOS_ACEITOS:
        return jsonify(erro=f"Tipo de arquivo {ext} não aceito. Use jpg, png ou webp."), 400
    try:
        resultado = analise_folha.analisar(MODELO, foto.stream)
    except Exception as erro:
        app.logger.exception("falha na análise")
        return jsonify(erro="Não consegui abrir essa imagem. Tente outra foto (jpg, png ou webp).",
                       detalhe=str(erro)), 422
    return jsonify(montar_mensagem(resultado))


@app.post("/perguntar")
def perguntar():
    dados = request.get_json(silent=True) or {}
    return jsonify(responder_pergunta((dados.get("texto") or "").strip()))


@app.errorhandler(413)
def grande_demais(_):
    return jsonify(erro="A foto é grande demais (máximo 25 MB)."), 413


def iniciar(modelo=None, porta=8000, abrir_navegador=True, host="0.0.0.0"):
    global MODELO
    MODELO = analise_folha.carregar_modelo(modelo)
    if abrir_navegador:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{porta}")).start()
    print(f"\n🍓 AquaVita rodando em  http://localhost:{porta}   (para parar: Ctrl+C)\n")
    app.run(host=host, port=porta, debug=False, use_reloader=False, threaded=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="AquaVita · app de fotos")
    p.add_argument("--modelo", help="caminho do .keras (padrão: o mais novo da pasta modelo/)")
    p.add_argument("--porta", type=int, default=int(os.environ.get("PORT", 8000)))
    p.add_argument("--sem-navegador", action="store_true", help="não abrir o navegador sozinho")
    a = p.parse_args()
    iniciar(a.modelo, a.porta, not a.sem_navegador)
