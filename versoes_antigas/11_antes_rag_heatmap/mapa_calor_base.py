"""
AquaVita · base de conhecimento do MAPA DE CALOR (Grad-CAM) das folhas ruins.

Para cada foto de folha doente (com a doença conhecida pelo rótulo do dataset):
  1. roda a rede v4.1 + regra v4.3, igual ao app (analise_folha.py);
  2. faz o Grad-CAM da classe folha_ruim em cada quadrado onde a rede viu doença (>= 50%)
     e junta tudo num mapa da foto inteira (o app mostra só o quadrado que decidiu);
  3. mede a ÁREA QUENTE (mapa >= 0,6, só dentro da máscara de folha): % da folha, posição
     (borda / meio / centro), número e tamanho das manchas quentes, cor da foto ali;
  4. escreve uma frase em português com essas medidas + a doença do rótulo.

Cuidado: o mapa mostra ONDE a rede olhou, não O QUE ela viu.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import analise_folha as af

LIMIAR_QUENTE = 0.6
LADO_TRABALHO = 512          # as medidas são feitas numa cópia da foto com lado maior = 512
MIN_MANCHA = 0.002           # mancha quente menor que 0,2% da folha não conta como mancha

NOMES = {"oidio": "oídio", "mancha_folha": "mancha de folha (Mycosphaerella)",
         "mancha_angular": "mancha angular", "leaf_scorch": "queima das folhas (leaf scorch)"}

CORES = ["verde", "amarelo_laranja", "marrom", "vermelho_roxo", "branco_acinzentado", "escuro"]
NOME_COR = {"verde": "verde", "amarelo_laranja": "amarelo/laranja", "marrom": "marrom",
            "vermelho_roxo": "vermelho/roxo", "branco_acinzentado": "branco/acinzentado", "escuro": "escuro/preto"}


def classes_de_cor(rgb):
    """rgb uint8 (H, W, 3) -> índice da cor de cada pixel (ordem de CORES)."""
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(np.float32) / 255
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    c = np.full(h.shape, 0, np.int8)                                  # verde (padrão)
    colorido = s >= 0.25
    c[colorido & ((h < 0.035) | (h > 0.83))] = 3                      # vermelho/roxo
    c[colorido & (h >= 0.035) & (h < 0.16) & (v < 0.55)] = 2          # marrom
    c[colorido & (h >= 0.035) & (h < 0.16) & (v >= 0.55)] = 1         # amarelo/laranja
    c[(s < 0.25) & (v >= 0.55)] = 4                                   # branco/acinzentado (pó)
    c[(v < 0.22) | ((s < 0.25) & (v < 0.55))] = 5                    # escuro/preto ou cinza escuro (sombra, necrose)
    return c, s, v


def mapa_da_foto(m, im):
    """Roda a v4.3 como o app e devolve (resultado, mapa da foto inteira 0..1, máscara de folha) no tamanho de trabalho."""
    caixas, mascaras = af.quadrados_de_folha(im)
    lote = np.stack([af.preparar(im)] + [af.preparar(im.crop(c)) for c in caixas])
    q_todos = m["modelo"].predict(lote, verbose=0)[:, af.RUIM]
    q_inteira, q = float(q_todos[0]), q_todos[1:]
    borrada = af.NITIDEZ.get("fracao_borrada", 0.0)
    pontos = af.pontos_brancos(im)
    classe, conf, i, obs = af.decidir(q_inteira, q, borrada, pontos)

    esc = LADO_TRABALHO / max(im.size)
    W, H = max(1, round(im.width * esc)), max(1, round(im.height * esc))
    mapa = np.zeros((H, W), np.float32)
    coberto = np.zeros((H, W), bool)
    usados = [j for j in range(len(q)) if q[j] >= 0.5]
    if not usados:                                   # nenhum quadrado com doença: usa o que decidiu (ou a foto toda)
        usados = [i] if i is not None else []
    regioes = [(caixas[j], lote[1 + j]) for j in usados] or [((0, 0, im.width, im.height), lote[0])]
    for (x0, y0, x1, y1), arr in regioes:
        cam = af.grad_cam(m, arr, af.RUIM)
        a0, b0 = round(x0 * esc), round(y0 * esc)
        a1, b1 = max(a0 + 1, min(W, round(x1 * esc))), max(b0 + 1, min(H, round(y1 * esc)))
        pedaco = np.asarray(Image.fromarray(cam.astype(np.float32)).resize((a1 - a0, b1 - b0), Image.BILINEAR))
        mapa[b0:b1, a0:a1] = np.maximum(mapa[b0:b1, a0:a1], pedaco)
        coberto[b0:b1, a0:a1] = True

    folha = mascaras[0]
    folha = np.asarray(Image.fromarray(folha.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
    res = {"v43_classe": classe, "v43_confianca": round(float(conf), 3), "v43_quadrados": int(len(q)),
           "v43_quadrados_doentes": int((q >= af.LIMIAR_RUIM_QUADRADO).sum()) if len(q) else 0,
           "v43_maior_chance": round(float(q.max()), 3) if len(q) else round(q_inteira, 3),
           "pontos_brancos": round(float(pontos), 1), "quadrados_no_mapa": len(regioes)}
    return res, mapa, folha, coberto, esc


def medir(im, mapa, folha, esc, poligonos=None):
    """Medidas da área quente. poligonos = lista de manchas marcadas no dataset (pontos na foto original), se houver."""
    W, H = mapa.shape[1], mapa.shape[0]
    rgb = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))
    area_folha = int(folha.sum())
    d = {"area_folha_px": area_folha}
    if area_folha < 200:
        d["sem_folha"] = True
        folha = np.ones_like(folha)                 # sem máscara útil: mede na foto toda
        area_folha = int(folha.sum())
    quente = (mapa >= LIMIAR_QUENTE) & folha
    aq = int(quente.sum())
    d["pct_folha_quente"] = round(100 * aq / area_folha, 1)
    d["pct_quente_fora_folha"] = round(100 * float(((mapa >= LIMIAR_QUENTE) & ~folha).sum()) / max(1, (mapa >= LIMIAR_QUENTE).sum()), 1)

    # posição: profundidade dentro da folha (0 = contorno, 1 = ponto mais central)
    dist = ndi.distance_transform_edt(folha)
    prof = dist / max(dist.max(), 1)
    if aq:
        p = prof[quente]
        d["pct_borda"] = round(100 * float((p < 0.2).mean()), 1)
        d["pct_meio"] = round(100 * float(((p >= 0.2) & (p < 0.5)).mean()), 1)
        d["pct_centro"] = round(100 * float((p >= 0.5).mean()), 1)
    else:
        d["pct_borda"] = d["pct_meio"] = d["pct_centro"] = 0.0

    # manchas quentes
    rot, n = ndi.label(quente)
    areas = np.sort(ndi.sum(quente, rot, np.arange(1, n + 1)))[::-1] if n else np.array([])
    areas = areas[areas >= MIN_MANCHA * area_folha]
    d["n_manchas_quentes"] = int(len(areas))
    d["maior_mancha_pct_folha"] = round(100 * float(areas[0]) / area_folha, 1) if len(areas) else 0.0
    d["mancha_media_pct_folha"] = round(100 * float(areas.mean()) / area_folha, 2) if len(areas) else 0.0

    # cor da foto na área quente e comparação com o resto da folha
    cor, s, v = classes_de_cor(rgb)
    resto = folha & ~quente
    for k, nome in enumerate(CORES):
        d[f"cor_{nome}"] = round(100 * float((cor[quente] == k).mean()), 1) if aq else 0.0
    if aq and resto.sum() > 50:
        d["brilho_quente_menos_resto"] = round(float(v[quente].mean() - v[resto].mean()), 3)
        d["saturacao_quente_menos_resto"] = round(float(s[quente].mean() - s[resto].mean()), 3)
        desvio = np.sqrt(np.maximum(ndi.uniform_filter(v ** 2, 5) - ndi.uniform_filter(v, 5) ** 2, 0))
        d["textura_quente"] = round(float(desvio[quente].mean()), 3)     # variação de brilho em volta (pintas, pó)
    else:
        d["brilho_quente_menos_resto"] = d["saturacao_quente_menos_resto"] = d["textura_quente"] = None
    d["rgb_medio_quente"] = "/".join(str(int(x)) for x in rgb[quente].mean(0)) if aq else ""

    # só no Strawberry Disease: a área quente bate com as manchas marcadas por especialistas?
    if poligonos:
        from PIL import ImageDraw
        tela = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(tela)
        for pts in poligonos:
            dr.polygon([(x * esc, y * esc) for x, y in pts], fill=255)
        marcado = ndi.binary_dilation(np.asarray(tela) > 0, iterations=3)
        d["pct_quente_na_mancha_marcada"] = round(100 * float((quente & marcado).sum()) / max(1, aq), 1) if aq else 0.0
        d["pct_mancha_marcada_quente"] = round(100 * float((quente & marcado).sum()) / max(1, (marcado & folha).sum()), 1)
    return d


def _pct(x):
    """3.0 -> '3', 0.4 -> '0,4' (número pequeno com uma casa)."""
    return f"{x:.0f}" if x >= 10 or x == 0 else f"{x:.1f}".replace(".", ",")


def _posicao(d):
    b, m_, c = d["pct_borda"], d["pct_meio"], d["pct_centro"]
    lugares = sorted([(b, "na borda"), (m_, "entre a borda e o centro"), (c, "no centro")], reverse=True)
    if lugares[0][0] >= 60:
        return f"concentrada {lugares[0][1]} da folha ({lugares[0][0]:.0f}%)"
    return f"espalhada: {b:.0f}% na borda, {m_:.0f}% entre a borda e o centro e {c:.0f}% no centro"


def _cores(d):
    cs = sorted([(d[f"cor_{k}"], NOME_COR[k]) for k in CORES], reverse=True)
    cs = [f"{n} {p:.0f}%" for p, n in cs if p >= 10][:3]
    return ", ".join(cs) if cs else "sem cor dominante"


def _num(x):
    return isinstance(x, (int, float, np.floating)) and not np.isnan(x)


def descricao(d):
    """Só o que dá para medir numa foto NOVA (sem o nome da doença): é este texto que vira embedding."""
    txt = f"A rede v4.3 respondeu {d['v43_classe'].replace('_', ' ')} ({d['v43_confianca']*100:.0f}%). "
    if d["pct_folha_quente"] <= 0:
        return txt + "O mapa de calor não ficou forte (>= 0,6) em nenhuma parte da folha."
    n = d["n_manchas_quentes"]
    if n == 0:
        onde = "em pontos pequenos"
    elif n == 1:
        onde = "em 1 mancha"
    else:
        onde = f"em {n} manchas (a maior com {_pct(d['maior_mancha_pct_folha'])}% da folha)"
    txt += (f"No mapa de calor, a área quente (onde a rede olhou) cobre {_pct(d['pct_folha_quente'])}% da folha, "
            f"{onde}, {_posicao(d)}. Cor da foto nessa área: {_cores(d)}.")
    if _num(d.get("brilho_quente_menos_resto")):
        b, s = d["brilho_quente_menos_resto"], d["saturacao_quente_menos_resto"]
        txt += (f" Comparada com o resto da folha, a área quente é "
                f"{'mais clara' if b > 0.04 else 'mais escura' if b < -0.04 else 'de brilho parecido'} e "
                f"{'mais saturada' if s > 0.04 else 'menos saturada (mais apagada)' if s < -0.04 else 'de saturação parecida'}.")
    if d.get("pontos_brancos", 0) >= 60:
        txt += f" Há muitos pontinhos brancos na folha ({d['pontos_brancos']:.0f} por 10 mil pixels)."
    return txt


def frase(d):
    """Frase completa da foto: doença do rótulo + descrição do mapa (+ comparação com as manchas marcadas, se houver)."""
    txt = (f"Folha de morango com {NOMES[d['doenca']]} (rótulo do dataset {d['fonte']}, {d['ambiente']}). "
           + descricao(d))
    if _num(d.get("pct_quente_na_mancha_marcada")) and d["pct_folha_quente"] > 0:
        txt += f" {d['pct_quente_na_mancha_marcada']:.0f}% da área quente cai sobre as manchas marcadas pelos autores do dataset."
    return txt
