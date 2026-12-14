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
  POST /diagnostico/concluir   {"id","respostas","nome"} -> doença mais provável (agente de Diagnóstico)
  GET  /diagnostico/relatorio/<id>   relatório PDF para mandar ao agrônomo

Mapa de calor + base de doenças (26/11/2026, mapa_doencas.py): o diagnóstico também compara o mapa de calor
com 2.135 folhas doentes com rótulo (base_mapa_calor/) e mostra a ficha da doença provável da base em texto (base_doencas/).
Agente de Diagnóstico (25/11/2026, diagnostico_agente.py): quando a v4.3 marca "folha_ruim", o app reaproveita
essa mesma resposta (sem rodar a v4.3 de novo) e chama a rede de doenças v1 (oídio, mancha de Mycosphaerella,
mancha angular, leaf scorch) + o clima dos 7 dias anteriores; o Gemini só entra se a rede ficar abaixo de 60%
ou se os sintomas apontarem outra doença. Tudo aparece no mesmo cartão da foto.
PAUSADO em 26/11/2026 (o mapa de calor da v4.3 no cartão da foto continua). Ligar de novo: --com-diagnostico

Agente 1 (Cultivo) v1.5.1 (26/11/2026, cultivo_v151.py): LangChain + Gemini, tools consultar_rag e consultar_clima,
contrato JSON 1.0. Folha saudável: mensagem de aprovação + 2 perguntas prontas para o agente 1 + "analisar outra folha".
Rede de doenças: só uso NÃO comercial (fotos iNaturalist CC BY-NC). Open-Meteo grátis: só NÃO comercial.

Chave do Gemini (perguntas de texto + segunda opinião das fotos): variável GEMINI_API_KEY ou arquivo
chave_gemini.txt nesta pasta. Sem chave, as fotos funcionam como na v4.3 e o chat avisa que falta a chave.

Regra das fotos (v4.3 + Gemini, 23/11/2026): a rede v4.3 decide primeiro. Só quando ela fica em dúvida
("incerto") a foto vai para o Gemini (segunda_opiniao.py). Para desligar: python app.py --sem-segunda-opiniao
"""
import io, os, re, sys, json, shutil, secrets, argparse, tempfile, threading, webbrowser
from collections import OrderedDict

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

import analise_folha
import cultivo_agente
import clima
import segunda_opiniao
try:
    import diagnostico_agente as da          # agente de Diagnóstico (rede de doenças + clima 7 dias + relatório)
except Exception as _erro:                   # sem o arquivo: o app segue como antes
    da, _ERRO_DIAG = None, f"{type(_erro).__name__}: {_erro}"

PASTA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
TIPOS_ACEITOS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".heif", ".bmp"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024          # fotos até 25 MB
MODELO = None                                                 # carregado uma vez no início
AGENTE, MOTIVO_SEM_AGENTE = None, "nao_iniciado"              # agente de Cultivo
TRAVA_FOTO, TRAVA_TEXTO = threading.Lock(), threading.Lock()  # um pedido de cada tipo por vez
CHECAR_FOLHA = True                                           # Gemini olha toda foto: não é folha de morango -> pede outra (--sem-checar-folha)
MOSTRAR_MAPA = True                                           # mapa de calor no cartão da foto (--sem-mapa desliga)
# agente de Diagnóstico: cada folha doente vira um "caso" guardado só na memória (e a foto numa pasta temporária)
# até o produtor baixar o relatório. Guarda os últimos 30; os mais velhos são apagados.
DIAG_MOTIVO, GEMINI_DIAG = "nao_iniciado", None
CASOS, MAX_CASOS = OrderedDict(), 30
PASTA_CASOS = None
TRAVA_DIAG = threading.Lock()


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
        r["texto"] = "Ótima notícia! 🌱 Sua folha está saudável, sem sinais de doença. Continue assim!"
        r["perguntas_saudavel"] = ["Quer saber como estará o clima nos próximos dias?",
                                   "Quer dicas para manter sua planta saudável?"]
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
            # 26/11: Agente 1 v1.5.1 (contrato JSON). Ele mesmo consulta o clima pela tool, com 'Cidade, UF'.
            saida = cultivo_agente.responder_para_app(AGENTE, texto[:1500], detalhes, localizacao=nome_local)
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
# Agente de Diagnóstico (só para folha_ruim)
# ----------------------------------------------------------------------
def _nome_doenca(k):
    return da.TODAS.get(k, {}).get("nome", k)


def _sem_marcas(t):
    return re.sub(r"\s*\[FONTE:[^\]]*\]", "", str(t or "")).strip()


def iniciar_diagnostico(dados_da_foto, nome_arquivo, resultado, local):
    """Reaproveita a resposta da v4.3 (resultado) e roda rede de doenças + clima 7 dias (+ Gemini se precisar)."""
    ident = secrets.token_urlsafe(9)
    pasta = os.path.join(PASTA_CASOS, ident); os.makedirs(pasta)
    ext = os.path.splitext(nome_arquivo or "")[1].lower() or ".jpg"
    caminho = os.path.join(pasta, "foto" + (ext if ext in TIPOS_ACEITOS else ".jpg"))
    with open(caminho, "wb") as f:
        f.write(dados_da_foto)
    estado = da.iniciar(caminho, local, GEMINI_DIAG, triagem=dict(resultado))
    with TRAVA_DIAG:
        CASOS[ident] = {"estado": estado, "pasta": pasta}
        while len(CASOS) > MAX_CASOS:
            _, velho = CASOS.popitem(last=False)
            shutil.rmtree(velho["pasta"], ignore_errors=True)
    rede, p = estado.get("rede_doencas"), estado.get("palpite")
    resumo = {"id": ident, "avisos": estado["avisos"], "clima_texto": estado.get("clima_texto"),
              "local": (estado.get("clima") or {}).get("local") or "", "perguntas": estado["perguntas"],
              "gemini_chamado_por": estado.get("gemini_chamado_por"), "limiar": da.LIMIAR_REDE,
              "causas_clima": [[_nome_doenca(k), c["nivel"], c["motivo"]] for k, c in
                               sorted(estado.get("causas_clima", {}).items(), key=lambda x: {"alto": 0, "medio": 1}.get(x[1]["nivel"], 2))
                               if c["nivel"] != "baixo"]}
    if rede:
        resumo["rede"] = {"doenca": _nome_doenca(rede["doenca"]), "certeza": rede["certeza"], "confiavel": rede["confiavel"],
                          "probabilidades": [[_nome_doenca(k), v] for k, v in sorted(rede["probabilidades"].items(), key=lambda x: -x[1])]}
    m = estado.get("mapa_calor")
    if m:
        resumo["mapa"] = {"descricao": m["descricao"], "confiavel": m["confiavel"], "vizinhos": m["vizinhos"],
                          "votos": [[_nome_doenca(k), v] for k, v in m["votos"].items()], "top3": _top3_para_tela(estado)}
    resumo["base_doencas"] = _fichas_para_tela(estado.get("base_doencas"))
    if p:
        resumo["gemini"] = {"sinais": p.get("sinais_na_foto", ""),
                            "hipoteses": [[_nome_doenca(h.get("id")), h.get("chance"), h.get("por_que", "")] for h in p.get("hipoteses", [])[:3]]}
    return resumo


def _top3_para_tela(estado):
    """Top 3 do mapa de calor (diagnóstico provável) com sinais e o que conferir da base de doenças."""
    import mapa_doencas as md
    m = estado.get("mapa_calor") or {}
    fichas = {f["id"]: f for f in (estado.get("base_doencas") or [])}
    saida = []
    for k, v in m.get("top3", []):
        f = fichas.get(md.ID_PARA_TEXTO.get(k, ""), {})
        saida.append({"doenca": _nome_doenca(k), "voto": v, "sinais": f.get("sinais") or [], "conferir": f.get("conferir"),
                      "limite": f.get("limite"), "fonte": f"{f.get('instituicao') or ''} · {f.get('pagina_oficial') or ''}" if f else ""})
    return saida


def _fichas_para_tela(fichas):
    return [{"papel": f["papel"], "titulo": f["titulo"], "sinais": f.get("sinais") or [], "conferir": f.get("conferir"),
             "limite": f.get("limite"), "fonte": f"{f.get('instituicao') or ''} · {f.get('pagina_oficial') or ''}"}
            for f in (fichas or [])]


def texto_com_diagnostico(r):
    d = r["diagnostico"]; rede = d.get("rede"); g = d.get("gemini")
    if rede and rede["confiavel"]:
        t = f"Pela rede de doenças, o mais provável é {rede['doenca'].lower()} ({rede['certeza']*100:.0f}% de certeza)."
    elif g and g["hipoteses"]:
        t = (f"A rede de doenças ficou em dúvida, então pedi ao Gemini: ele acha que pode ser {g['hipoteses'][0][0].lower()}"
             + (f" ({g['hipoteses'][0][1]}%)" if g['hipoteses'][0][1] is not None else "") + ".")
    elif rede:
        t = (f"A rede de doenças ficou em dúvida (o mais perto foi {rede['doenca'].lower()}, {rede['certeza']*100:.0f}%). "
             "Suas respostas abaixo vão ajudar a decidir.")
    else:
        t = "Não consegui fazer o mapa de calor desta foto agora; suas respostas abaixo vão ajudar a decidir."
    top = (d.get("mapa") or {}).get("top3") or []
    if top:      # 26/11: o top 3 do mapa de calor é o diagnóstico provável (norte para o agrônomo)
        t = ("Pelo mapa de calor, as 3 hipóteses mais prováveis são: "
             + ", ".join(f"{i}. {x['doenca'].lower()} ({x['voto']*100:.0f}%)" for i, x in enumerate(top, 1)) + ". "
             + (f"A rede de doenças aponta {rede['doenca'].lower()} ({rede['certeza']*100:.0f}%)." if rede else "")
             + (f" Como o mapa ficou em dúvida, pedi ao Gemini: ele acha que pode ser {g['hipoteses'][0][0].lower()}." if g and g["hipoteses"] else ""))
    r["texto"] = ("Encontrei sinal de doença nesta folha. " + t +
                  " Responda às perguntas abaixo e eu gero um relatório em PDF para você mandar ao agrônomo.")
    return r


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
                   segunda_opiniao_motivo=segunda_opiniao.MOTIVO_DESLIGADO,
                   diagnostico_ligado=DIAG_MOTIVO is None, diagnostico_motivo=DIAG_MOTIVO,
                   diagnostico_gemini=bool(GEMINI_DIAG and GEMINI_DIAG.ligado))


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
    if not isinstance(local, dict):
        local = None
    if DIAG_MOTIVO is None and resultado["classe"] == "folha_ruim" and not resultado.get("nao_e_folha"):
        try:
            with TRAVA_FOTO:                           # a rede de doenças usa o mesmo TensorFlow
                resultado["diagnostico"] = iniciar_diagnostico(dados_da_foto, foto.filename, resultado, local)
            resultado = texto_com_diagnostico(resultado)
        except Exception as erro:
            app.logger.exception("falha no diagnóstico")
            resultado["diagnostico_erro"] = f"O agente de Diagnóstico falhou nesta foto ({type(erro).__name__})."
    resultado.pop("quadrados_doentes", None)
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


@app.post("/diagnostico/concluir")
def diagnostico_concluir():
    dados = request.get_json(silent=True) or {}
    caso = CASOS.get(str(dados.get("id", "")))
    if caso is None:
        return jsonify(erro="Esse diagnóstico expirou (o servidor reiniciou ou já passaram muitas fotos). Mande a foto de novo."), 404
    respostas = {str(k): str(v)[:300] for k, v in (dados.get("respostas") or {}).items()}
    nome = limpar_nome(dados.get("nome") or "")
    try:
        with TRAVA_DIAG:
            estado = da.concluir(caso["estado"], respostas, GEMINI_DIAG)
            pdf = os.path.join(caso["pasta"], "relatorio_diagnostico_aquavita.pdf")
            da.gerar_relatorio_pdf(estado, pdf, nome)
    except Exception as erro:
        app.logger.exception("falha ao concluir o diagnóstico")
        return jsonify(erro=f"Não consegui fechar o diagnóstico ({type(erro).__name__})."), 500
    c = estado["conclusao"]
    return jsonify(
        doenca=_nome_doenca(c["doenca_provavel"]), confianca=c.get("confianca"),
        outras=[_nome_doenca(k) for k in c.get("outras_possibilidades", []) if k in da.TODAS],
        justificativa=_sem_marcas(c.get("justificativa")), causas=[_sem_marcas(x) for x in c.get("causas_provaveis", [])],
        cuidados=[_sem_marcas(x) for x in c.get("cuidados_iniciais", [])],
        para_o_especialista=[_sem_marcas(x) for x in c.get("para_o_especialista", [])],
        quem_concluiu=c.get("_modelo"), gemini_chamado_por=estado.get("gemini_chamado_por"),
        fontes=list(dict.fromkeys(f"{t.get('titulo')} ({t.get('instituicao')}" + (f", {t.get('ano')})" if t.get('ano') else ")") for t in estado.get("base", {}).get("trechos", [])))[:4],
        base_doencas=_fichas_para_tela(estado.get("base_doencas")),
        mapa_top3=_top3_para_tela(estado),
        relatorio=f"/diagnostico/relatorio/{dados['id']}", aviso=da.AVISO)


@app.get("/diagnostico/relatorio/<ident>")
def diagnostico_relatorio(ident):
    caso = CASOS.get(ident)
    pdf = caso and os.path.join(caso["pasta"], "relatorio_diagnostico_aquavita.pdf")
    if not pdf or not os.path.exists(pdf):
        abort(404)
    return send_file(pdf, mimetype="application/pdf", as_attachment=True, download_name="relatorio_diagnostico_aquavita.pdf")


@app.errorhandler(413)
def grande_demais(_):
    return jsonify(erro="A foto é grande demais (máximo 25 MB)."), 413


def ligar_diagnostico():
    """Rede de doenças + Gemini do agente de Diagnóstico. Reaproveita a rede v4.3 já carregada (MODELO)."""
    global DIAG_MOTIVO, GEMINI_DIAG, PASTA_CASOS
    if da is None:
        DIAG_MOTIVO = f"sem o arquivo diagnostico_agente.py ({_ERRO_DIAG})"
    else:
        try:
            da._MODELO_V43 = MODELO
            if da.USAR_REDE_DOENCAS:                 # 26/11: desligada (hipóteses só pelo mapa de calor)
                da.carregar_rede_doencas()
            try:                                   # mapa de calor + base de doenças em texto (26/11): opcional
                md = da.mapa_doencas()
                print(f"✅ Mapa de calor + base de doenças: {md.n_fotos} folhas com rótulo, {len(md.chunks)} resumos de doenças")
            except Exception as erro:
                print(f"⚠️  Mapa de calor / base de doenças desligado ({type(erro).__name__}: {erro})")
            GEMINI_DIAG = da.Gemini(cultivo_agente.ler_chave() or None)
            PASTA_CASOS = PASTA_CASOS or tempfile.mkdtemp(prefix="aquavita_diagnostico_")
            DIAG_MOTIVO = None
        except Exception as erro:
            DIAG_MOTIVO = f"{type(erro).__name__}: {erro}"
    if DIAG_MOTIVO is None:
        print("✅ Agente de Diagnóstico ligado: folha doente -> 3 hipóteses pelo mapa de calor + clima 7 dias + relatório PDF"
              + ("" if GEMINI_DIAG.ligado else " (Gemini desligado: decide pelo mapa de calor, sintomas e clima)."))
    else:
        print(f"⚠️  Agente de Diagnóstico desligado: {DIAG_MOTIVO}")


def iniciar(modelo=None, porta=8000, abrir_navegador=True, host="0.0.0.0", com_segunda_opiniao=True, com_diagnostico=False):
    global MODELO, AGENTE, MOTIVO_SEM_AGENTE, DIAG_MOTIVO
    MODELO = analise_folha.carregar_modelo(modelo)
    if com_diagnostico:
        ligar_diagnostico()
    else:
        DIAG_MOTIVO = "pausado por enquanto (--com-diagnostico liga de novo)"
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
    p.add_argument("--com-diagnostico", action="store_true", help="liga o agente de Diagnóstico (hipóteses pelo mapa de calor; pausado por enquanto)")
    a = p.parse_args()
    MOSTRAR_MAPA = not a.sem_mapa
    CHECAR_FOLHA = not a.sem_checar_folha
    iniciar(a.modelo, a.porta, not a.sem_navegador, com_segunda_opiniao=not a.sem_segunda_opiniao, com_diagnostico=a.com_diagnostico)
