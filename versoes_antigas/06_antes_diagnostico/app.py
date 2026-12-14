"""
AquaVita · app de fotos (servidor).

Rodar:   python app.py            -> abre http://localhost:8000
Opções:  python app.py --modelo outra_rede.keras --porta 8000 --sem-navegador

Rotas:
  GET  /             a tela (pasta web/)
  GET  /saude        diz se o modelo está carregado e qual versão
  POST /analisar     recebe a foto (campo "foto": jpg, png ou webp) e devolve a análise em JSON
  POST /perguntar    pergunta de texto -> agente de Cultivo (Gemini + RAG, com fontes)
  POST /clima        {"lat","lon"} | {"cep"} | {"cidade"} -> clima da região + alertas (Open-Meteo, CC BY 4.0)
                     A posição é arredondada (~10 km) e não é salva. Vai em POST para não aparecer no log.

Chave do Gemini (perguntas de texto + segunda opinião das fotos): variável GEMINI_API_KEY ou arquivo
chave_gemini.txt nesta pasta. Sem chave, as fotos funcionam como na v4.3 e o chat avisa que falta a chave.

Regra das fotos (v4.3 + Gemini, 23/11/2026): a rede v4.3 decide primeiro. Só quando ela fica em dúvida
("incerto") a foto vai para o Gemini (segunda_opiniao.py). Para desligar: python app.py --sem-segunda-opiniao
"""
import io, os, re, sys, json, argparse, threading, webbrowser

from flask import Flask, jsonify, request, send_from_directory

import analise_folha
import cultivo_agente
import clima
import segunda_opiniao

PASTA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
TIPOS_ACEITOS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".heif", ".bmp"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024          # fotos até 25 MB
MODELO = None                                                 # carregado uma vez no início
AGENTE, MOTIVO_SEM_AGENTE = None, "nao_iniciado"              # agente de Cultivo
TRAVA_FOTO, TRAVA_TEXTO = threading.Lock(), threading.Lock()  # um pedido de cada tipo por vez
CHECAR_FOLHA = True                                           # Gemini olha toda foto: não é folha de morango -> pede outra (--sem-checar-folha)
MOSTRAR_MAPA = True                                           # mapa de calor no cartão da foto (--sem-mapa desliga)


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
    so = r.get("segunda_opiniao")
    if r.get("nao_e_folha"):
        r["titulo"] = "Isso não parece folha de morango"
        r["texto"] = ("Pedi para o Gemini conferir a foto, e ela não parece mostrar folha de morango"
                      + (f" ({so['motivo'].rstrip('.')})" if so and so.get("motivo") else "")
                      + ". Pode me mandar uma foto de uma folha de morango, de perto?")
        r["dicas_titulo"] = "Como tirar uma foto melhor"
        r["dicas"] = DICAS_FOTO
        r["fonte_dicas"] = "dicas gerais"
        return r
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
    if so and r["classe"] == "incerto" and r.get("decidiu") != "rede v4.3":
        r["texto"] += (" Pedi também uma segunda análise (Gemini), e ela também ficou em dúvida"
                       + (f": {so['motivo'].rstrip('.')}." if so.get("motivo") else "."))
    if so and r["decidiu"].startswith("Gemini"):
        r["texto"] = ("A rede de imagens ficou em dúvida, então pedi uma segunda análise (Gemini). " + r["texto"]
                      + (f" Motivo: {so['motivo'].rstrip('.')}." if so.get("motivo") else ""))
    r["fonte_dicas"] = "dicas gerais"         # depois: "agente de Cultivo" com as fontes das apostilas
    return r


AVISOS_SEM_AGENTE = {
    "sem_chave": "O agente de Cultivo está desligado porque falta a chave do Gemini (GEMINI_API_KEY). "
                 "Veja o LEIA-ME para colocar a chave. As fotos continuam funcionando. 📷",
    "sem_base": "O agente de Cultivo está desligado porque a base de documentos (pasta base_rag) não foi encontrada.",
    "sem_biblioteca": "O agente de Cultivo está desligado porque falta a biblioteca google-genai. "
                      "Rode o arquivo de iniciar de novo para instalar.",
}


def clima_seguro(local):
    """Clima da região ou None. Nunca derruba a foto nem a pergunta se a Open-Meteo falhar."""
    if not local:
        return None, None
    try:
        return clima.clima_do_pedido(local)
    except Exception as erro:
        app.logger.warning("clima indisponível: %s", type(erro).__name__)
        return None, None


def limpar_nome(nome):
    """Só letras, espaço, hífen e apóstrofo; até 40 caracteres. O nome não é salvo, só vai para esta resposta."""
    return re.sub(r"[^\w\s'-]|\d|_", "", str(nome or ""))[:40].strip()


def responder_pergunta(texto, local=None, nome=""):
    if not texto:
        return {"pronto": False, "resposta": "Escreva sua dúvida sobre o cultivo de morangos."}
    if AGENTE is None:
        return {"pronto": False, "aviso": True,
                "resposta": AVISOS_SEM_AGENTE.get(MOTIVO_SEM_AGENTE, "O agente de Cultivo não abriu. Veja a janela do servidor.")}
    try:
        with TRAVA_TEXTO:
            dados_clima, nome_local = clima_seguro(local)
            detalhes = clima.resumo_para_agente(dados_clima, nome_local) if dados_clima else ""
            nome = limpar_nome(nome)
            if nome:
                detalhes = (f"Nome do cliente: {nome} (use o nome ao responder). " + detalhes).strip()
            saida = cultivo_agente.responder_para_app(AGENTE, texto[:1500], detalhes)
            if dados_clima:
                saida["usou_clima"] = True
            return saida
    except Exception as erro:
        app.logger.exception("falha no agente de Cultivo")
        msg = str(erro)
        if "429" in msg:
            texto_erro = "O Gemini está no limite de uso agora (erro 429). Espere um minuto e tente de novo."
        elif any(c in msg for c in ("401", "403", "API key", "API_KEY")):
            texto_erro = "O Gemini recusou a chave. Confira se a GEMINI_API_KEY está certa."
        else:
            texto_erro = "Não consegui falar com o Gemini agora. Confira a internet e tente de novo."
        return {"pronto": False, "aviso": True, "resposta": texto_erro}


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
                   modelo_arquivo=MODELO and MODELO["arquivo"], regra=analise_folha.REGRA, cultivo_ligado=AGENTE is not None,
                   cultivo_motivo=MOTIVO_SEM_AGENTE, segunda_opiniao_ligada=segunda_opiniao.ligado(),
                   segunda_opiniao_motivo=segunda_opiniao.MOTIVO_DESLIGADO)


@app.post("/analisar")
def analisar():
    foto = request.files.get("foto")
    if foto is None or not foto.filename:
        return jsonify(erro="Nenhuma foto recebida. Envie no campo 'foto'."), 400
    ext = os.path.splitext(foto.filename.lower())[1]
    if ext and ext not in TIPOS_ACEITOS:
        return jsonify(erro=f"Tipo de arquivo {ext} não aceito. Use jpg, png ou webp."), 400
    try:
        with TRAVA_FOTO:
            dados_da_foto = foto.read()
            resultado = analise_folha.analisar(MODELO, io.BytesIO(dados_da_foto), com_imagens=MOSTRAR_MAPA)
    except Exception as erro:
        app.logger.exception("falha na análise")
        return jsonify(erro="Não consegui abrir essa imagem. Tente outra foto (jpg, png ou webp).",
                       detalhe=str(erro)), 422
    resultado["decidiu"] = "rede v4.3"
    rede_incerta = resultado["classe"] == "incerto"
    # Uma chamada só ao Gemini: com CHECAR_FOLHA em toda foto (é folha de morango?), sem ela só quando a rede fica em dúvida.
    if resultado.get("achou_folha") and segunda_opiniao.ligado() and (CHECAR_FOLHA or rede_incerta):
        resultado["classe_rede"] = resultado["classe"]
        so = segunda_opiniao.opinar(dados_da_foto, foto.mimetype)        # None se der erro: segue só com a rede
        if so:
            resultado["segunda_opiniao"] = so
            if CHECAR_FOLHA and so.get("e_morango") == "nao":
                resultado.update(classe="incerto", pedir_nova_foto=True, nao_e_folha=True, imagens=None,
                                 decidiu="Gemini (não é folha de morango)")
            elif rede_incerta and so["classe"] != "incerto":
                resultado["classe"] = so["classe"]
                resultado["pedir_nova_foto"] = False
                resultado["decidiu"] = "Gemini (rede em dúvida)"
            elif rede_incerta:
                resultado["decidiu"] = "rede e Gemini em dúvida"
    resultado = montar_mensagem(resultado)
    try:
        local = json.loads(request.form.get("local") or "null")
    except ValueError:
        local = None
    dados_clima, _ = clima_seguro(local)
    if dados_clima:
        resultado["alertas_clima"] = dados_clima["alertas"]
    return jsonify(resultado)


@app.post("/perguntar")
def perguntar():
    dados = request.get_json(silent=True) or {}
    return jsonify(responder_pergunta((dados.get("texto") or "").strip(), dados.get("local"), dados.get("nome")))


@app.post("/clima")
def rota_clima():
    dados = request.get_json(silent=True) or {}
    try:
        info, nome = clima.clima_do_pedido(dados)
    except Exception as erro:
        app.logger.warning("clima indisponível: %s", type(erro).__name__)
        return jsonify(ok=False, erro="Não consegui buscar o clima agora. Confira a internet."), 502
    if not info:
        return jsonify(ok=False, erro="Não achei esse lugar. Confira o CEP ou o nome da cidade."), 404
    return jsonify(ok=True, local=nome, fonte=clima.FONTE, **info)


@app.errorhandler(413)
def grande_demais(_):
    return jsonify(erro="A foto é grande demais (máximo 25 MB)."), 413


def iniciar(modelo=None, porta=8000, abrir_navegador=True, host="0.0.0.0", com_segunda_opiniao=True):
    global MODELO, AGENTE, MOTIVO_SEM_AGENTE
    MODELO = analise_folha.carregar_modelo(modelo)
    if not com_segunda_opiniao:
        segunda_opiniao.MOTIVO_DESLIGADO = "desligada"
        print("ℹ️  Segunda opinião do Gemini desligada: fotos só com a rede v4.3.")
    elif segunda_opiniao.ligar(cultivo_agente.ler_chave()):
        print("✅ Segunda opinião ligada: quando a rede v4.3 ficar em dúvida, o Gemini decide.")
    else:
        print("ℹ️  Segunda opinião desligada (sem chave do Gemini): fotos só com a rede v4.3.")
    try:
        AGENTE, MOTIVO_SEM_AGENTE = cultivo_agente.criar_agente()
    except Exception as erro:
        AGENTE, MOTIVO_SEM_AGENTE = None, "erro"
        print(f"⚠️  O agente de Cultivo não abriu: {type(erro).__name__}: {erro}")
    if AGENTE is None and MOTIVO_SEM_AGENTE in AVISOS_SEM_AGENTE:
        print("⚠️  " + AVISOS_SEM_AGENTE[MOTIVO_SEM_AGENTE].replace(" 📷", ""))
    if abrir_navegador:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{porta}")).start()
    print(f"\n🍓 AquaVita rodando em  http://localhost:{porta}   (para parar: Ctrl+C)\n")
    app.run(host=host, port=porta, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="AquaVita · app (fotos + agente de Cultivo)")
    p.add_argument("--modelo", help="caminho do .keras (padrão: o mais novo da pasta modelo/)")
    p.add_argument("--porta", type=int, default=int(os.environ.get("PORT", 8000)))
    p.add_argument("--sem-navegador", action="store_true", help="não abrir o navegador sozinho")
    p.add_argument("--sem-checar-folha", action="store_true", help="Gemini só nas fotos em dúvida (não confere se é folha)")
    p.add_argument("--sem-mapa", action="store_true", help="não mostrar o mapa de calor (resposta mais leve)")
    p.add_argument("--sem-segunda-opiniao", action="store_true", help="fotos só com a rede v4.3 (sem Gemini)")
    a = p.parse_args()
    MOSTRAR_MAPA = not a.sem_mapa
    CHECAR_FOLHA = not a.sem_checar_folha
    iniciar(a.modelo, a.porta, not a.sem_navegador, com_segunda_opiniao=not a.sem_segunda_opiniao)
