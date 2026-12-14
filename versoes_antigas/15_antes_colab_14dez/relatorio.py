"""
AquaVita · relatório em PDF para o agrônomo (26/11/2026, modelo aprovado pelo Matheus).

Gerado na hora em que o produtor clica em "Baixar relatório" (nada fica salvo em disco).
Partes: dados do caso · resultado da triagem (foto com pedaços + mapa de calor) · o que foi medido na área quente
· 3 hipóteses do rag_heatmap · clima dos últimos 7 dias (Open-Meteo) · campos para o agrônomo · aviso e licenças.
Fontes: Nunito e Fraunces (SIL Open Font License), as mesmas da tela. ReportLab: BSD.
"""
import base64, io, os
from datetime import datetime

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape
from reportlab.platypus import CondPageBreak

import especialistas

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relatorio_arquivos")
pdfmetrics.registerFont(TTFont("AVTexto", os.path.join(PASTA, "Nunito-400.ttf")))
pdfmetrics.registerFont(TTFont("AVTextoB", os.path.join(PASTA, "Nunito-700.ttf")))
pdfmetrics.registerFont(TTFont("AVTitulo", os.path.join(PASTA, "Fraunces-600.ttf")))
pdfmetrics.registerFontFamily("AVTexto", normal="AVTexto", bold="AVTextoB", italic="AVTexto", boldItalic="AVTextoB")

VERDE, VINHO, CINZA, TINTA = (colors.HexColor(c) for c in ("#3f6b3a", "#b0504a", "#857a6c", "#3d3a35"))
EST = {
    "t": ParagraphStyle("t", fontName="AVTitulo", fontSize=16, leading=20, textColor=VERDE),
    "s": ParagraphStyle("s", fontName="AVTexto", fontSize=9, textColor=CINZA),
    "h": ParagraphStyle("h", fontName="AVTitulo", fontSize=12.5, textColor=VERDE, spaceBefore=9, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="AVTexto", fontSize=9.8, leading=13.5, textColor=TINTA),
    "pb": ParagraphStyle("pb", fontName="AVTitulo", fontSize=11, leading=14, textColor=VINHO),
    "m": ParagraphStyle("m", fontName="AVTexto", fontSize=8, leading=10.5, textColor=CINZA),
}
TABELA = TableStyle([("FONT", (0, 0), (-1, -1), "AVTexto", 8.5), ("FONT", (0, 0), (-1, 0), "AVTextoB", 8.5),
                     ("TEXTCOLOR", (0, 0), (-1, -1), TINTA), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3e6")),
                     ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9cfbd")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                     ("LEFTPADDING", (0, 0), (-1, -1), 4)])
AVISO_FINAL = "Triagem automática por imagem; não substitui a avaliação de um agrônomo."
LICENCAS = ("Licenças: rede v4.1 e base de doenças só para uso acadêmico/não comercial. "
            "Dados do tempo: Open-Meteo.com (CC BY 4.0).")


def _p(texto, estilo="p"):
    return Paragraph(texto, EST[estilo])


def _e(t):
    return escape(str(t if t is not None else "-"))


def _img(b64, largura):
    dados = base64.b64decode(b64.split(",", 1)[1])
    w, h = Image.open(io.BytesIO(dados)).size
    return RLImage(io.BytesIO(dados), width=largura, height=largura * h / w)


def _num(v, casas=0):
    return "-" if not isinstance(v, (int, float)) or isinstance(v, bool) else f"{v:.{casas}f}".replace(".", ",")


def _pct(v):
    return "-" if not isinstance(v, (int, float)) or isinstance(v, bool) else f"{round(v * 100)}%"


def _link(url, rotulo, cor="#3f6b3a"):
    return f'<a href="{escape(url, {chr(34): "&quot;"})}" color="{cor}">{_e(rotulo)}</a>'


def _secao_especialistas(caso):
    """6. Especialistas perto do produtor (especialistas.py), com mensagem e link direto do WhatsApp."""
    busca = caso.get("especialistas") or {"status": "erro", "lista": []}
    saida = [CondPageBreak(60 * mm), _p("6. Especialistas perto de você", "h")]
    if busca["status"] == "sem_local":
        return saida + [_p("Para eu indicar especialistas, informe seu CEP ou sua cidade no app, mande a foto de novo "
                           "e baixe o relatório.")]
    if busca["status"] != "ok":
        return saida + [_p("Não consegui buscar especialistas agora. Baixe o relatório de novo em alguns minutos.")]
    onde = f"{busca['cidade']}, {busca['uf']}"
    lista = busca["lista"]
    if not lista:
        return saida + [_p(f"Procurei em {_e(onde)} e no estado, mas não achei contatos com WhatsApp publicado. Procure a "
                           "assistência técnica rural ou a secretaria de agricultura do seu município.")]
    nome = caso.get("nome") or ""
    ola = f"{_e(nome)}, você" if nome else "Você"
    quantos = "1 contato" if len(lista) == 1 else f"{len(lista)} contatos"
    falta = "" if len(lista) >= especialistas.QUANTOS else \
        f" Procurei {especialistas.QUANTOS}, mas só estes tinham WhatsApp publicado e citavam a sua região."
    saida += [_p(f"<b>{ola} não precisa resolver isso sozinho!</b> Encontrei {quantos} para a região de {_e(onde)}. "
                 "Toque em <b>Chamar no WhatsApp</b>: a mensagem já vai escrita, é só enviar e anexar este relatório. "
                 f"Seus morangos agradecem.{falta}"), Spacer(1, 6)]
    mensagem = ("Olá! " + (f"Meu nome é {nome}. " if nome else "") + f"Cultivo morangos na região de {onde}. "
                f"O app AquaVita apontou sinal de doença numa folha (caso {caso['id']}). Você pode me ajudar? "
                "Tenho o relatório em PDF para enviar.")
    for n, x in enumerate(lista, 1):
        regiao = f"a página cita {busca['cidade']}" if x["na_cidade"] else \
            f"a página cita o estado ({busca['uf']}), não a sua cidade"
        tema = "cita morango" if x["cita_morango"] else "não cita morango: confirme se atende essa cultura"
        url = especialistas.link_whatsapp(x["telefone"], mensagem)
        dados = [_p(f"{n}. {_e(x['nome'])}", "pb"),
                 _p(f"{_e(regiao[0].upper() + regiao[1:])} · {tema}."),
                 _p(f"Fonte: {_link(x['pagina'], x['site'])}", "m")]
        zap = [_p(f"<b>{_link(url, 'Chamar no WhatsApp')}</b>"),
               _p(_link(url, especialistas.telefone_bonito(x["telefone"]), "#857a6c"), "m")]
        t = Table([[dados, zap]], colWidths=[128 * mm, 50 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#eef3e6")),
                               ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9cfbd")),
                               ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        saida += [KeepTogether([t]), Spacer(1, 4)]
    osm = " Localização: © colaboradores do OpenStreetMap." if busca.get("usou_osm") else ""
    saida.append(_p("Contatos coletados automaticamente de páginas públicas. O AquaVita não verifica nem recomenda esses "
                    f"profissionais: confirme o registro no CREA, a especialidade e o preço antes de contratar.{osm}", "m"))
    return saida


def gerar_pdf(caso):
    """caso: {"id", "criado", "nome", "local", "foto", "resultado", "hipoteses", "clima_passado", "especialistas"} -> bytes do PDF."""
    r, h = caso["resultado"], caso.get("hipoteses") or {}
    saida = io.BytesIO()
    doc = SimpleDocTemplate(saida, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title="AquaVita · relatório para o agrônomo", author="AquaVita")
    E = []
    logo = RLImage(os.path.join(PASTA, "logo.png"), width=42 * mm, height=42 * mm * 200 / 836)
    cab = Table([[logo, _p("Relatório para o agrônomo", "t")]], colWidths=[48 * mm, 130 * mm])
    cab.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#e3d8c4")), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    criado = caso.get("criado") or datetime.now()
    E += [cab, Spacer(1, 4), _p(f"Gerado em {criado.strftime('%d/%m/%Y às %H:%M')} · Caso nº {_e(caso['id'])}", "s"), Spacer(1, 6)]
    dados = [["Produtor", caso.get("nome") or "não informado"], ["Local", caso.get("local") or "não informado"],
             ["Foto", caso.get("foto") or "-"]]
    t = Table([[_p(f"<font color='#857a6c'>{_e(a)}</font>"), _p(_e(b))] for a, b in dados], colWidths=[38 * mm, 140 * mm])
    t.setStyle(TableStyle([("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("TOPPADDING", (0, 0), (-1, -1), 1), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E.append(t)

    # 1. triagem
    rec = r.get("recorte") or {}
    E += [_p("1. Resultado da triagem por imagem", "h"),
          _p(f"<b>Folha com sinal de doença</b> (rede neural {_e(r.get('modelo_versao'))} com regra {_e(r.get('regra'))}, "
             f"confiança {r.get('confianca', 0):.0%}). {rec.get('doentes', '-')} de {rec.get('quadrados', '-')} pedaços da folha "
             "com sinal de doença.")]
    im = r.get("imagens") or {}
    if im.get("foto_com_quadrados") and im.get("foto_com_mapa"):
        fig = Table([[_img(im["foto_com_quadrados"], 85 * mm), _img(im["foto_com_mapa"], 85 * mm)],
                     [_p("Foto com os pedaços avaliados (vermelho = sinal de doença)", "m"),
                      _p("Mapa de calor: onde a rede olhou (moldura = pedaço que decidiu)", "m")]], colWidths=[89 * mm, 89 * mm])
        fig.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        E += [Spacer(1, 4), fig]

    # 2. medidas
    c = h.get("caracteristicas") or {}
    E.append(_p("2. O que foi medido na área quente do mapa de calor", "h"))
    if h.get("ha_sinal_visual"):
        E.append(_p(_e(h.get("descricao_consulta", "").replace("Folha de morangueiro. ", ""))))
    else:
        E.append(_p("A área destacada pelo mapa de calor não mostrou alteração visual clara. Vale olhar a planta no local "
                    "ou pedir outra foto, mais de perto e com boa luz."))
    if c:
        cor = max(c.get("cor_lesao") or {"-": 0}, key=(c.get("cor_lesao") or {"-": 0}).get) if c.get("n_lesoes") else "-"
        med = [["Medida", "Valor"], ["Área quente do pedaço", f"{c.get('area_quente', 0):.0%}"],
               ["Lesões na área quente", str(c.get("n_lesoes", "-"))], ["Parte da folha afetada", f"{c.get('prop_afetada', 0):.1%}"],
               ["Lesões na borda da folha", "-" if c.get("frac_lesao_na_borda") is None else f"{c['frac_lesao_na_borda']:.0%}"],
               ["Cor principal das lesões", cor]]
        t = Table(med, colWidths=[70 * mm, 40 * mm]); t.setStyle(TABELA); E += [Spacer(1, 3), t]

    # 3. hipóteses
    E.append(_p("3. Hipóteses para investigar (top 3)", "h"))
    if h.get("top3"):
        E += [_p("Ranking na base de doenças em texto, pela frase acima. A semelhança é relativa à hipótese que mais combinou (100%) e <b>não é a chance de ser essa doença</b>.", "m"),
              Spacer(1, 3)]
        for x in h["top3"]:
            E.append(KeepTogether([
                _p(f"{x['posicao']}. {_e(x['doenca_ou_fator'])} <font name='AVTexto' size='8.5' color='#857a6c'>"
                   f"({_e(x.get('agente_ou_fator'))}) · semelhança {_pct(x.get('pontuacao_relativa'))}</font>", "pb"),
                _p(f"<b>Sinais que batem:</b> {_e(', '.join(x.get('sinais_que_batem') or []) or '-')}"),
                _p(f"<b>Como confirmar:</b> {_e(x.get('como_confirmar'))}"),
                _p(f"<b>Limite:</b> {_e(x.get('limite'))}"),
                _p(f"Fonte: {_e(x.get('fonte'))}", "m"), Spacer(1, 5)]))
    else:
        E.append(_p("Sem hipóteses: a foto não mostrou sinal visual suficiente para buscar na base de doenças."))

    # 4. clima
    E.append(_p("4. Clima dos últimos 7 dias (Open-Meteo, regional)", "h"))
    dias = caso.get("clima_passado") or []
    if dias:
        linhas = [[""] + [datetime.fromisoformat(d["data"]).strftime("%d/%m") for d in dias],
                  ["Mín/máx (°C)"] + [f"{_num(d.get('temperatura_min_c'))}/{_num(d.get('temperatura_max_c'))}" for d in dias],
                  ["Chuva (mm)"] + [_num(d.get("precipitacao_mm"), 1) for d in dias]]
        t = Table(linhas, colWidths=[26 * mm] + [152 * mm / len(dias)] * len(dias)); t.setStyle(TABELA)
        E += [t, _p("Dados regionais de modelo para a cidade informada, não medição na propriedade.", "m")]
    else:
        E.append(_p("Clima não disponível (cidade não informada ou serviço fora do ar)."))

    # 5. campos
    E.append(_p("5. Para o agrônomo preencher", "h"))
    camp = [["Doença / problema confirmado:", ""], ["Como foi confirmado (visual, lupa, laboratório):", ""],
            ["Recomendação:", ""], ["Nome e registro (CREA):", ""]]
    t = Table(camp, colWidths=[72 * mm, 106 * mm], rowHeights=[11 * mm] * 4)
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "AVTexto", 9), ("TEXTCOLOR", (0, 0), (-1, -1), TINTA),
                           ("LINEBELOW", (1, 0), (1, -1), 0.5, CINZA), ("VALIGN", (0, 0), (-1, -1), "BOTTOM")]))
    E.append(t)

    # 6. especialistas
    E += _secao_especialistas(caso)
    E += [Spacer(1, 10), _p(f"<b>Aviso:</b> {_e(h.get('aviso') or '')} {AVISO_FINAL}", "m"), _p(LICENCAS, "m")]
    doc.build(E)
    return saida.getvalue()
