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
  POST /agronomos/buscar {"cidade"} -> contatos públicos de agrônomos da cidade\n  GET  /relatorio/<id>   relatório PDF da folha doente para o agrônomo (relatorio.py; só na memória, 30 últimos)
                     A posição é arredondada (~10 km) e não é salva. Vai em POST para não aparecer no log.

Hipóteses pelo mapa de calor (26/11/2026, rag_heatmap.py do Matheus): quando a v4.3 marca "folha_ruim", o app pega
o quadrado que decidiu + o Grad-CAM dele + a máscara de folha, mede as lesões na zona quente (cor, forma, borda),
escreve uma frase de sintomas e busca na base de doenças em texto (base_doencas/, só leitura): top 3 hipóteses com
pontuação relativa (não é probabilidade). O agente de Diagnóstico antigo (rede de doenças, perguntas, PDF) saiu.
Base de doenças: sem licença aberta, só uso acadêmico/não comercial.

Agente 1 (Cultivo) v1.5.1 (26/11/2026, cultivo_v151.py): LangChain + Gemini, tools consultar_rag e consultar_clima,
contrato JSON 1.0. Folha saudável: mensagem de aprovação + 2 perguntas prontas para o agente 1 + "analisar outra folha".
Rede v4.1: só uso NÃO comercial (Tipburn CC BY-NC). Open-Meteo grátis: só NÃO comercial.

Chave do Gemini (perguntas de texto + segunda opinião das fotos): variável GEMINI_API_KEY ou arquivo
chave_gemini.txt nesta pasta. Sem chave, as fotos funcionam como na v4.3 e o chat avisa que falta a chave.

Regra das fotos (v4.3 + Gemini, 23/11/2026): a rede v4.3 decide primeiro. Só quando ela fica em dúvida
("incerto") a foto vai para o Gemini (segunda_opiniao.py). Para desligar: python app.py --sem-segunda-opiniao
"""
import io, os, re, sys, json, shutil, secrets, argparse, tempfile, threading, webbrowser
from datetime import datetime
from collections import OrderedDict

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

import analise_folha
import cultivo_agente
import clima
import segunda_opiniao
try:
    import relatorio                         # 26/11: PDF para o agrônomo (precisa do reportlab)
except Exception as _erro_rel:
    relatorio, _ERRO_REL = None, f"{type(_erro_rel).__name__}: {_erro_rel}"
try:
    import agronomos                         # 09/12: agrônomos da região para o PDF (só precisa do requests)
except Exception:
    agronomos = None
try:
    import rag_heatmap                       # 26/11: hipóteses pelo mapa de calor (precisa do opencv)
except Exception as _erro:                   # sem opencv: o app segue sem as hipóteses
    rag_heatmap, _ERRO_RAG = None, f"{type(_erro).__name__}: {_erro}"

PASTA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
TIPOS_ACEITOS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".heif", ".bmp"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024          # fotos até 25 MB
MODELO = None                                                 # carregado uma vez no início
AGENTE, MOTIVO_SEM_AGENTE = None, "nao_iniciado"              # agente de Cultivo
TRAVA_FOTO, TRAVA_TEXTO = threading.Lock(), threading.Lock()  # um pedido de cada tipo por vez
CHECAR_FOLHA = True                                           # Gemini olha toda foto: não é folha de morango -> pede outra (--sem-checar-folha)
MOSTRAR_MAPA = True                                           # mapa de calor no cartão da foto (--sem-mapa desliga)
PASTA_BASE_DOENCAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "base_doencas")
BASE_DOENCAS, HIPOTESES_MOTIVO = None, "nao_iniciado"         # base de doenças do rag_heatmap (lida uma vez)
# relatório para o agrônomo: cada folha doente vira um "caso" guardado só na memória (os 30 últimos), sem salvar em disco
CASOS, MAX_CASOS, TRAVA_CASOS = OrderedDict(), 30, threading.Lock()


# ----------------------------------------------------------------------
# 04/12: memória das fotos ("caso"). Quando a rede fica em dúvida e pede outra foto, o app guarda um RESUMO da
# foto (sem a imagem) por até 30 minutos. A foto seguinte enviada pelo botão "Enviar outra foto" chega com o id
# do caso, e a decisão passa a olhar as fotos juntas. Sem id de caso, tudo funciona exatamente como antes.
# ----------------------------------------------------------------------
CASOS_FOTO, TRAVA_CASOS_FOTO = OrderedDict(), threading.Lock()
VALIDADE_CASO_FOTO = 30 * 60      # segundos
MAX_CASOS_FOTO = 100              # casos abertos ao mesmo tempo (os mais velhos saem)
MAX_FOTOS_POR_CASO = 3            # na 3ª foto ainda em dúvida, o app para de pedir foto


def _agora():
    return datetime.now().timestamp()


def _ler_caso_foto(ident):
    """Devolve (id limpo, lista de resumos das fotos anteriores) ou (id, None) se não existe ou venceu."""
    ident = re.sub(r"[^\w-]", "", str(ident or ""))[:40]
    if not ident:
        return None, None
    with TRAVA_CASOS_FOTO:
        caso = CASOS_FOTO.get(ident)
        if caso and _agora() - caso["criado"] > VALIDADE_CASO_FOTO:
            CASOS_FOTO.pop(ident, None)
            caso = None
        return ident, (list(caso["fotos"]) if caso else None)


def _guardar_caso_foto(ident, fotos):
    ident = ident or "F-" + secrets.token_hex(6).upper()
    with TRAVA_CASOS_FOTO:
        CASOS_FOTO[ident] = {"criado": _agora(), "fotos": fotos}
        CASOS_FOTO.move_to_end(ident)
        while len(CASOS_FOTO) > MAX_CASOS_FOTO:
            CASOS_FOTO.popitem(last=False)
    return ident


def _apagar_caso_foto(ident):
    with TRAVA_CASOS_FOTO:
        CASOS_FOTO.pop(ident, None)


def _resumo_foto(r, classe_rede):
    """O que fica guardado de cada foto: números da rede e a opinião do Gemini, nunca a imagem."""
    rec = r.get("recorte") or {}
    n = int(rec.get("quadrados") or 0)
    fortes = int(rec.get("doentes") or 0)              # quadrados com chance de doença >= 85%
    # mesma regra da v4.2: com até 3 quadrados, a foto inteira também vota
    if 0 < n <= analise_folha.POUCOS_QUADRADOS and (rec.get("chance_doenca_foto_inteira") or 0) >= analise_folha.LIMIAR_RUIM_QUADRADO:
        fortes += 1
    so = r.get("segunda_opiniao") or {}
    return {"classe_rede": classe_rede, "classe": r.get("classe"), "fortes": fortes,
            "maior_chance_doenca": rec.get("maior_chance_doenca"), "gemini": so.get("classe"),
            "observacao": r.get("observacao", "")}


def _juntar_fotos(r, anteriores, atual):
    """Regra combinada (só roda quando há fotos anteriores do mesmo caso):
    - a foto atual ainda em dúvida, com 1+ quadrado doente, e somando as fotos dá 2+ quadrados doentes
      (o mesmo mínimo da regra v4.3) ou o Gemini já tinha visto doença antes -> folha_ruim;
    - ainda em dúvida na 3ª foto -> para de pedir foto (limite_fotos);
    - folha_boa ou folha_ruim na foto atual -> mantém a decisão desta foto (o texto lembra a anterior)."""
    fortes_antes = sum(p["fortes"] for p in anteriores)
    gemini_doente_antes = any(p.get("gemini") == "folha_ruim" for p in anteriores)
    r["fotos_juntas"] = len(anteriores) + 1
    r["fortes_antes"] = fortes_antes
    if r["classe"] != "incerto":
        return
    if atual["fortes"] >= 1 and (fortes_antes + atual["fortes"] >= analise_folha.MIN_QUADRADOS_RUINS or gemini_doente_antes):
        r.update(classe="folha_ruim", pedir_nova_foto=False, decidiu="rede v4.3 (juntando as fotos)",
                 confianca=atual.get("maior_chance_doenca") or r.get("confianca"),
                 observacao=(f"sinal de doença em {r['fotos_juntas']} fotos da mesma folha "
                             f"({fortes_antes + atual['fortes']} quadrado(s) doentes somando as fotos)"))
    elif r["fotos_juntas"] >= MAX_FOTOS_POR_CASO:
        r["pedir_nova_foto"] = False
        r["limite_fotos"] = True


def _texto_com_fotos_anteriores(r):
    n = r["fotos_juntas"]
    if r.get("limite_fotos"):
        r["titulo"] = "Não consegui decidir"
        r["texto"] = (f"Já olhei {n} fotos desta folha e, mesmo juntando todas, não consegui decidir com segurança. "
                      "Para não ficar pedindo foto sem fim: mostre a planta a um agrônomo, ou me conte aqui no chat "
                      "o que você está vendo (cor das manchas, onde aparecem, se são pontinhos brancos).")
        r["dicas_titulo"] = "O que fazer agora"
        r["dicas"] = ["Mostre a planta a um agrônomo ou técnico da sua região.",
                      "Se quiser tentar de novo, use outra folha, de perto e com luz do dia.",
                      "Descreva no chat o que está vendo nas folhas."]
    elif r.get("decidiu") == "rede v4.3 (juntando as fotos)":
        r["texto"] = ("Obrigado pela nova foto. Na foto anterior eu tinha visto uma possível mancha, "
                      "e nesta ela apareceu de novo. " + r["texto"])
    elif r["classe"] == "folha_boa" and r.get("fortes_antes"):
        r["texto"] += (" Na foto anterior eu tinha visto uma possível mancha, mas nesta a folha parece saudável. "
                       "Se a mancha continuar aparecendo, mande outra foto dela bem de perto.")
    elif r["classe"] == "incerto":
        r["texto"] = "Ainda não consegui decidir, mesmo juntando com a foto anterior. " + r["texto"]
    else:
        r["texto"] = "Obrigado pela nova foto. " + r["texto"]


# ----------------------------------------------------------------------
# Textos da resposta. Quando o agente de Cultivo entrar, as "dicas" podem vir dele.
# ----------------------------------------------------------------------
DICAS_FOTO = [
    "Chegue mais perto: uma ou duas folhas ocupando quase toda a foto.",
    "Use boa luz, de preferência luz do dia, sem sombra forte em cima da folha.",
    "Deixe a folha em foco (toque na tela do celular em cima dela antes de tirar).",
    "Evite morangos, flores e muita terra no fundo.",
    "Use a moldura do app: encha o quadrado com UMA folha, sem dedos, talos ou outras plantas atrás.",   # 10/12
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
        elif r.get("observacao", "").startswith("pouca folha dentro da moldura"):   # 11/12
            r["titulo"] = "Enquadre uma folha"
            r["texto"] = ("Dentro da moldura quase não tem folha: aparecem mais dedos, talos, flores ou terra. "
                          "Assim eu posso errar. Pode mandar de novo, ajustando a moldura para UMA folha encher o quadrado?")
        elif r.get("observacao", "").startswith("mancha de outra cor"):     # 10/12: mancha pequena não passa
            r["texto"] = ("A folha parece quase toda saudável, mas vi uma mancha de outra cor nela (marquei no mapa). "
                          "Como deixar uma doença passar é pior que um alarme à toa, não vou dizer que está saudável. "
                          "Pode tirar uma foto bem de perto dessa mancha?")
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


def responder_pergunta(texto, local=None, nome="", conversa=None):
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
            # 03/12: id da conversa (um por aba do app) -> memória do chat no cultivo_v151.py. A TRAVA_TEXTO garante 1 por vez.
            AGENTE.conversa_id = re.sub(r"[^\w-]", "", str(conversa or ""))[:64] or None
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
# Hipóteses pelo mapa de calor (rag_heatmap.py), só para folha_ruim
# ----------------------------------------------------------------------
def hipoteses_da_folha(evidencia):
    """Recorte que decidiu + Grad-CAM + máscara -> rag_heatmap.analisar_folha_ruim (top 3 na base de doenças)."""
    saida = rag_heatmap.analisar_folha_ruim(evidencia["recorte"], evidencia["cam"], PASTA_BASE_DOENCAS,
                                            mascara_folha=evidencia.get("mascara"), base=BASE_DOENCAS,
                                            chave_api=cultivo_agente.ler_chave() or None)
    return saida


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
                   hipoteses_ligadas=HIPOTESES_MOTIVO is None, hipoteses_motivo=HIPOTESES_MOTIVO,
                   checar_folha_ligado=bool(CHECAR_FOLHA and segunda_opiniao.ligado()))


def _caixa_moldura(texto):
    """11/12 (v2.2): caixa da moldura dentro da foto enviada, em frações [x0, y0, x1, y1]. None = a foto toda."""
    try:
        x0, y0, x1, y1 = [min(1.0, max(0.0, float(v))) for v in json.loads(texto or "null")]
    except (TypeError, ValueError):
        return None
    if x1 - x0 < 0.05 or y1 - y0 < 0.05 or (x0 < 0.01 and y0 < 0.01 and x1 > 0.99 and y1 > 0.99):
        return None
    return (x0, y0, x1, y1)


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
            resultado = analise_folha.analisar(MODELO, io.BytesIO(dados_da_foto), com_imagens=MOSTRAR_MAPA,
                                               com_evidencia=HIPOTESES_MOTIVO is None,
                                               da_moldura=request.form.get("moldura") == "1",   # 11/12
                                               caixa_moldura=_caixa_moldura(request.form.get("moldura_caixa")))
    except Exception as erro:
        app.logger.exception("falha na análise")
        return jsonify(erro="Não consegui abrir essa imagem. Tente outra foto (jpg, png ou webp).",
                       detalhe=str(erro)), 422
    resultado["decidiu"] = "rede v4.3"
    classe_rede_foto = resultado["classe"]          # 04/12: para a memória das fotos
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
    # 27/11: a rede sozinha NÃO sabe se é folha de morango (qualquer folha verde passa). Só o Gemini confere,
    # e só com chave. Quando a conferência não aconteceu, a tela avisa.
    resultado["folha_conferida"] = bool(CHECAR_FOLHA and resultado.get("segunda_opiniao"))
    # 04/12: memória das fotos. Junta com as fotos anteriores do mesmo caso e guarda esta se ainda houver dúvida.
    caso_id, anteriores = _ler_caso_foto(request.form.get("caso"))
    resumo_foto, novo_caso = _resumo_foto(resultado, classe_rede_foto), None
    if resultado.get("nao_e_folha"):
        novo_caso = caso_id if anteriores else None     # foto que não é de morango não conta; o caso continua aberto
    else:
        if anteriores:
            _juntar_fotos(resultado, anteriores, resumo_foto)
        if resultado["classe"] == "incerto" and resultado.get("pedir_nova_foto"):
            novo_caso = _guardar_caso_foto(caso_id if anteriores else None, (anteriores or []) + [resumo_foto])
        elif anteriores:
            _apagar_caso_foto(caso_id)
    if novo_caso:
        resultado["caso"] = novo_caso
    resultado = montar_mensagem(resultado)
    try:
        local = json.loads(request.form.get("local") or "null")
    except ValueError:
        local = None
    if not isinstance(local, dict):
        local = None
    evidencia = resultado.pop("_evidencia", None)
    # 04/12: hipóteses só quando a rede decidiu (sozinha ou juntando as fotos), como antes; nunca na decisão do Gemini
    if (evidencia is not None and resultado["classe"] == "folha_ruim" and not resultado.get("nao_e_folha")
            and not resultado["decidiu"].startswith("Gemini")):
        try:
            resultado["hipoteses"] = h = hipoteses_da_folha(evidencia)
            if h.get("ha_sinal_visual") and h.get("top3"):
                resultado["texto"] = ("Encontrei um sinal de problema nesta folha. Pelo mapa de calor, separei 3 hipóteses "
                                      "para investigar com um agrônomo (não é diagnóstico).")
        except Exception as erro:
            app.logger.exception("falha nas hipóteses do mapa de calor")
            resultado["hipoteses_erro"] = f"Não consegui montar as hipóteses nesta foto ({type(erro).__name__})."
    if resultado.get("fotos_juntas"):                # 04/12: o texto lembra a foto anterior
        _texto_com_fotos_anteriores(resultado)
    resultado.pop("quadrados_doentes", None)
    dados_clima, nome_local = clima_seguro(local)
    if dados_clima:
        resultado["alertas_clima"] = dados_clima["alertas"]
    if relatorio is not None and resultado["classe"] == "folha_ruim" and not resultado.get("nao_e_folha"):
        ident = "AV-" + datetime.now().strftime("%Y%m%d") + "-" + secrets.token_hex(3).upper()
        with TRAVA_CASOS:
            CASOS[ident] = {"id": ident, "criado": datetime.now(), "nome": limpar_nome(request.form.get("nome")),
                            "local": nome_local or "", "foto": os.path.basename(foto.filename or "")[:80],
                            "resultado": dict(resultado), "hipoteses": resultado.get("hipoteses")}
            while len(CASOS) > MAX_CASOS:
                CASOS.popitem(last=False)
        resultado["relatorio"] = f"/relatorio/{ident}"
        threading.Thread(target=_buscar_agronomos, args=(ident,), daemon=True).start()   # adianta a busca enquanto o produtor lê
    return jsonify(resultado)


def _clima_passado(nome_local):
    """7 dias anteriores (Open-Meteo, mesmo serviço do agente 1). None se não der."""
    cidade_uf = cultivo_agente._cidade_uf(nome_local)
    if not cidade_uf:
        return None
    try:
        from aquavita.servicos.clima import consultar_open_meteo
        return consultar_open_meteo(cidade_uf).get("ultimos_7_dias")
    except Exception as erro:
        app.logger.warning("clima passado indisponível: %s", type(erro).__name__)
        return None


def _buscar_agronomos(ident):
    """09/12: acha agrônomos da cidade (agronomos.py) e guarda no caso. Nunca derruba o app."""
    caso = CASOS.get(ident)
    if caso is None or agronomos is None or "agronomos" in caso:
        return
    try:
        cidade_uf = cultivo_agente._cidade_uf(caso["local"])
        caso["agronomos"] = agronomos.buscar(cidade_uf) if cidade_uf else []
    except Exception as erro:
        app.logger.warning("agrônomos indisponíveis: %s", type(erro).__name__)
        caso["agronomos"] = []


@app.post("/agronomos/buscar")
def buscar_agronomos_cidade():
    """Busca contatos públicos de agrônomos a partir da cidade informada, mesmo sem uma folha doente."""
    if agronomos is None:
        return jsonify(erro="A busca de agrônomos está indisponível neste momento."), 503
    dados = request.get_json(silent=True) or {}
    cidade = re.sub(r"[<>\\x00-\\x1f]", "", str(dados.get("cidade") or "")).strip()[:100]
    if len(cidade) < 2:
        return jsonify(erro="Informe uma cidade para procurar agrônomos."), 400
    try:
        lista = agronomos.buscar(cidade)
        campos = ("nome", "endereco", "site", "telefone", "telefone_fmt", "whatsapp", "whatsapp_link", "whatsapp_confirmado", "fonte")
        return jsonify(cidade=cidade, agronomos=[{k: a.get(k) for k in campos} for a in lista])
    except Exception:
        app.logger.exception("falha ao buscar agrônomos por cidade")
        return jsonify(erro="Não consegui buscar agrônomos agora. Tente novamente."), 502


@app.get("/agronomos/<ident>")
def listar_agronomos(ident):
    """09/12: lista de agrônomos da cidade do caso, para a tela mostrar no cartão da folha doente."""
    if CASOS.get(ident) is None:
        return jsonify(erro="Caso não encontrado."), 404
    _buscar_agronomos(ident)                          # espera a busca em segundo plano, se ainda estiver rodando
    caso = CASOS.get(ident) or {}
    campos = ("nome", "endereco", "site", "telefone", "telefone_fmt", "whatsapp", "whatsapp_link", "whatsapp_confirmado", "fonte")
    return jsonify(cidade=caso.get("local") or "", agronomos=[{k: a.get(k) for k in campos} for a in caso.get("agronomos") or []])


@app.get("/relatorio/<ident>")
def baixar_relatorio(ident):
    caso = CASOS.get(ident)
    if caso is None:
        return jsonify(erro="Esse relatório expirou (o servidor reiniciou ou já passaram muitas fotos). Mande a foto de novo."), 404
    if "clima_passado" not in caso:
        caso["clima_passado"] = _clima_passado(caso["local"])
    if "agronomos" not in caso:                       # a busca em segundo plano ainda não guardou: faz agora (ou espera ela)
        _buscar_agronomos(ident)
    pdf = relatorio.gerar_pdf(caso)
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name=f"relatorio_agronomo_{ident}.pdf")


@app.post("/perguntar")
def perguntar():
    dados = request.get_json(silent=True) or {}
    return jsonify(responder_pergunta((dados.get("texto") or "").strip(), dados.get("local"), dados.get("nome"),
                                      dados.get("conversa")))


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


@app.errorhandler(Exception)
def erro_inesperado(erro):
    """11/12: qualquer erro vira JSON com mensagem em português (antes saía página HTML e o cartão quebrava)."""
    from werkzeug.exceptions import HTTPException
    if isinstance(erro, HTTPException):
        return jsonify(erro=erro.description or erro.name), erro.code
    app.logger.exception("erro inesperado")
    return jsonify(erro="Algo deu errado no servidor com essa foto. Tente de novo ou envie outra foto.",
                   detalhe=type(erro).__name__), 500


def ligar_hipoteses():
    """Lê a base de doenças em texto uma vez (só leitura) para o rag_heatmap."""
    global BASE_DOENCAS, HIPOTESES_MOTIVO
    if rag_heatmap is None:
        HIPOTESES_MOTIVO = f"sem o rag_heatmap/opencv ({_ERRO_RAG})"
    else:
        try:
            BASE_DOENCAS = rag_heatmap.BaseDoencas(PASTA_BASE_DOENCAS)
            HIPOTESES_MOTIVO = None
        except Exception as erro:
            HIPOTESES_MOTIVO = f"{type(erro).__name__}: {erro}"
    if HIPOTESES_MOTIVO is None:
        print(f"✅ Hipóteses pelo mapa de calor ligadas: folha doente -> top 3 na base de doenças ({len(BASE_DOENCAS.chunks)} resumos)")
    else:
        print(f"⚠️  Hipóteses pelo mapa de calor desligadas: {HIPOTESES_MOTIVO}")


def iniciar(modelo=None, porta=8000, abrir_navegador=True, host="0.0.0.0", com_segunda_opiniao=True, com_hipoteses=True):
    global MODELO, AGENTE, MOTIVO_SEM_AGENTE, HIPOTESES_MOTIVO
    MODELO = analise_folha.carregar_modelo(modelo)
    if com_hipoteses:
        ligar_hipoteses()
    else:
        HIPOTESES_MOTIVO = "desligadas (--sem-hipoteses)"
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
    p.add_argument("--sem-hipoteses", action="store_true", help="folha doente sem as 3 hipóteses pelo mapa de calor")
    a = p.parse_args()
    MOSTRAR_MAPA = not a.sem_mapa
    CHECAR_FOLHA = not a.sem_checar_folha
    iniciar(a.modelo, a.porta, not a.sem_navegador, com_segunda_opiniao=not a.sem_segunda_opiniao, com_hipoteses=not a.sem_hipoteses)
