"""
AquaVita · análise de foto de folha de morango (folha boa / folha ruim / incerto).

Mesma lógica do caderno AquaVita_Folha_Pronto_v4_1.ipynb (rede v4.1):
  1. acha a folha na foto pela cor (deixa morango e flor de fora);
  2. escolhe até 12 quadrados que são quase só folha;
  3. a rede neural dá a chance de doença de cada quadrado;
  4. regra v4: 2 quadrados com doença >= 85% (1, se a foto só tem 1 ou 2 quadrados) -> folha_ruim
               só 1 quadrado doente -> incerto (o app pede foto de perto daquela folha)
               nenhum quadrado acima de 50% (e o resto calmo) -> folha_boa
               senão -> incerto (o app pede outra foto).
     O recorte da v4.1 não confunde o pó branco do oídio com flor (flor = mancha branca com miolo amarelo).

Para TROCAR O MODELO: ponha o novo .keras na pasta  modelo/  (o app usa o arquivo mais novo de lá)
ou rode  python app.py --modelo caminho/do/arquivo.keras
"""
import os, io, glob, base64, zipfile, warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # menos mensagens do TensorFlow
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")     # não precisa de GPU
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image, ImageOps, ImageDraw
import tensorflow as tf

try:                                    # fotos .heic de iPhone, se a biblioteca opcional estiver instalada
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

CLASSES = ["folha_boa", "folha_ruim"]
BOA, RUIM = 0, 1
TAMANHO = (128, 128)
LIMIAR_CONFIANCA = 0.80
LADO_MAXIMO_FOTO = 2048          # fotos maiores são reduzidas antes (só para ficar rápido)

PASTA_APP = os.path.dirname(os.path.abspath(__file__))
PASTA_MODELO = os.path.join(PASTA_APP, "modelo")


# ---------- Recorte automático da folha (novo na v3) ----------
# Sem rede pronta: só cor e forma (processamento de imagem clássico).
#   verde            → folha
#   amarelo/marrom/roxo GRUDADO no verde ou DENTRO dele → também folha (são as manchas!)
#   vermelho vivo e grande → morango (fica de fora)
#   branco médio cercado de planta → flor (fica de fora)
# Depois escolhe quadrados da foto que sejam quase só folha. Cada quadrado vai para a rede.
from scipy import ndimage as ndi
from PIL import ImageDraw

LADO_MASCARA = 384          # a máscara é calculada numa cópia pequena da foto (rápido)
TAMANHOS_QUADRADO = (0.45, 0.65, 0.85)   # lado do quadrado em relação ao lado menor da foto
MIN_FOLHA_NO_QUADRADO = 0.75             # v3.1: pelo menos 75% do quadrado tem que ser folha (antes 55%: entrava muita terra)
MIN_FOLHA_RESERVA = 0.60                 # se nenhum quadrado tiver 75%, tenta com 60%
MAX_QUADRADOS = 12
TAMANHOS_PEQUENOS = (0.30, 0.22)   # v4: para muda pequena no meio da terra
MIN_BRILHO_QUADRADO = 0.18               # v4.2: quadrado muito escuro (sombra funda) fica de fora
NITIDEZ = {}                             # v4.2: quanto da folha está borrada na última foto (a resposta usa)
MIN_NITIDEZ_RELATIVA = 0.25              # v4.2: quadrado com menos de 25% da nitidez do mais nítido (borrado) fica de fora
# 10/12 (teste com usuário real): filtro de folha mais rígido (versão com moldura)
MIN_PELE = 0.02                          # mancha cor de pele GRANDE (>= 2% da foto) encostada na borda = dedo/mão, sai da folha
MAX_PELE_NO_QUADRADO = 0.10              # quadrado com mais de 10% de dedo/mão não vota
RAIO_TALO = 0.012                        # talo, estolão e pecíolo finos saem da folha
MIN_FOLHA_MOLDURA = 0.25                 # 11/12: foto da moldura com menos de 25% de folha (sem dedo/talo/fundo) = pedir para
                                         # enquadrar uma folha. No meio das fotos públicas, 3 de 100 doentes ficam abaixo disso.
EXTRA = {}                               # máscaras extras da última foto (pele)
# 11/12 (v2.2): moldura sem esticar a foto. O app manda um pedaço da foto com no máximo 2x de zoom (escala que a rede
# conhece) e a caixa da moldura dentro dele (frações x0, y0, x1, y1). O que fica FORA da caixa não é folha e não vota.
MOLDURA = {"caixa": None}


def _manchas_grandes(mascara, area_min, area_max=None, valores=None, media_min=None):
    rot, n = ndi.label(mascara)
    if n == 0:
        return np.zeros_like(mascara)
    idx = np.arange(1, n + 1)
    areas = ndi.sum(mascara, rot, idx)
    ok = areas >= area_min
    if area_max is not None:
        ok &= areas <= area_max
    if valores is not None:
        ok &= np.asarray(ndi.mean(valores, rot, idx)) > media_min
    return np.isin(rot, idx[ok])


def contorno_convexo(mascara, area_min):
    """Fecho convexo (como um elástico em volta) de cada pedaço grande da máscara."""
    from scipy.spatial import ConvexHull
    rot, n = ndi.label(mascara)
    tela = Image.new("L", mascara.shape[::-1], 0)
    desenho = ImageDraw.Draw(tela)
    for i in range(1, n + 1):
        ys, xs = np.nonzero(rot == i)
        if len(xs) >= area_min:
            pts = np.c_[xs, ys]
            try:
                desenho.polygon([tuple(p) for p in pts[ConvexHull(pts).vertices]], fill=255)
            except Exception:
                pass
    return np.asarray(tela) > 0


def _fora_da_moldura(forma):
    H, W = forma
    x0, y0, x1, y1 = MOLDURA["caixa"]
    fora = np.ones(forma, bool)
    fora[int(round(y0 * H)):int(round(y1 * H)), int(round(x0 * W)):int(round(x1 * W))] = False
    return fora


def mascaras_da_foto(im):
    """Devolve (folha, morango, flor) em tamanho reduzido e a escala usada."""
    W, H = im.size
    esc = LADO_MASCARA / max(W, H)
    peq = im.convert("RGB").resize((max(1, round(W * esc)), max(1, round(H * esc))), Image.BILINEAR)
    hsv = np.asarray(peq.convert("HSV")).astype(np.float32) / 255
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rgb = np.asarray(peq).astype(np.float32)
    total = h.size

    verde = (h > 0.14) & (h < 0.50) & (s > 0.18) & (v > 0.12) & (rgb[..., 1] > rgb[..., 0] * 0.95)
    vermelho = ((h < 0.04) | (h > 0.92)) & (s > 0.55) & (v > 0.40)
    # amarelo, marrom, roxo (não azul). v3.1: saturação mínima 0.30 para a terra (marrom apagado) não virar folha
    doente = ~verde & (s > 0.30) & (v > 0.20) & ~((h > 0.52) & (h < 0.85))
    branco = (s < 0.15) & (v > 0.80)

    # morango: mancha vermelha GRANDE e bem viva (mancha vermelha pequena pode ser doença e fica)
    # v3.1: pega também morango PEQUENO (antes só os grandes) e deixa uma margem maior em volta
    morango_ = _manchas_grandes(ndi.binary_opening(vermelho), 0.0004 * total, valores=s, media_min=0.62)
    morango = ndi.binary_dilation(morango_, iterations=6)
    # flor ou fundo branco (v4.1): mancha branca com MIOLO AMARELO (flor) ou branca PURA (papel, vaso, céu) fica de fora.
    # Mancha branca meio acinzentada/esverdeada em cima da folha pode ser oídio (pó branco) e fica.
    amarelo = (h > 0.10) & (h < 0.20) & (s > 0.45) & (v > 0.55)
    branco_puro = (s < 0.06) & (v > 0.93)
    flor = _manchas_grandes(ndi.binary_opening(branco), 0.002 * total, 0.08 * total)
    rot, n = ndi.label(flor)
    if n:
        idx = np.arange(1, n + 1)
        perto = ndi.grey_dilation(rot, size=(7, 7))            # a mancha branca e um pouco em volta
        miolo = np.asarray(ndi.sum(amarelo, perto, idx))
        area = np.asarray(ndi.sum(flor, rot, idx))
        puro = np.asarray(ndi.mean(branco_puro, rot, idx))
        flor = np.isin(rot, idx[(miolo >= np.maximum(3, 0.02 * area)) | (puro > 0.5)])
    flor = ndi.binary_dilation(flor, iterations=3)
    po = ~verde & (s < 0.30) & (v > 0.45) & ~branco_puro       # pó branco/acinzentado (oídio), não branco puro

    # 10/12: DEDO/MÃO. Cor de pele (YCrCb) em mancha GRANDE, lisa e encostada na borda da foto.
    # Mancha marrom de doença também tem "cor de pele", mas fica DENTRO da folha (não encosta na borda) e tem textura.
    ycc = np.asarray(peq.convert("YCbCr")).astype(np.float32)
    Y, Cb, Cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    cor_pele = (Cr > 135) & (Cr < 180) & (Cb > 75) & (Cb < 135) & (Y > 70) & ~verde
    textura = np.sqrt(np.maximum(ndi.uniform_filter(v * v, 7) - ndi.uniform_filter(v, 7) ** 2, 0))
    pele = np.zeros_like(cor_pele)
    rot, n = ndi.label(ndi.binary_closing(ndi.binary_opening(cor_pele, iterations=2), iterations=3))
    if n:
        idx = np.arange(1, n + 1)
        area = np.asarray(ndi.sum(np.ones_like(v), rot, idx))
        m_b = max(2, round(0.03 * max(cor_pele.shape)))            # "encosta" = chega a 3% da borda
        borda = np.zeros_like(cor_pele); borda[:m_b, :] = True; borda[-m_b:, :] = True; borda[:, :m_b] = True; borda[:, -m_b:] = True
        encosta = np.asarray(ndi.sum(borda, rot, idx)) > 0
        lisa = np.asarray(ndi.mean(textura, rot, idx)) < 0.06
        pele = np.isin(rot, idx[(area >= MIN_PELE * total) & encosta & lisa])
    pele = ndi.binary_dilation(pele, iterations=3)

    # folha = verde que "cresce" para as manchas grudadas nele
    lado = max(peq.size)
    # 10/12: talos/estolões/pecíolos. A "massa de folha" é o que sobra depois de apagar as partes finas.
    cru = (verde | doente) & ~pele
    massa = ndi.binary_opening(cru, structure=np.ones((3, 3)), iterations=max(2, round(RAIO_TALO * max(peq.size))))
    massa = ndi.binary_dilation(massa, iterations=max(2, round(RAIO_TALO * max(peq.size))))
    verde = ndi.binary_dilation(verde & massa, iterations=max(3, round(0.08 * lado)), mask=(verde | doente) & ~morango_ & ~pele & massa)
    raio = max(2, round(0.012 * lado))
    fechado = ndi.binary_closing(verde, iterations=raio)
    folha = ndi.binary_fill_holes(fechado)

    def parece_mancha(regiao):
        # para cada pedaço da região: True se tem cor de mancha (amarelo/marrom/roxo) e não é escuro (terra/sombra)
        rot, n = ndi.label(regiao)
        if n == 0:
            return np.zeros_like(regiao)
        idx = np.arange(1, n + 1)
        ok = (np.asarray(ndi.mean(doente, rot, idx)) > 0.6) & (np.asarray(ndi.mean(v, rot, idx)) > 0.28)
        ok |= np.asarray(ndi.mean(po, rot, idx)) > 0.6         # v4.1: buraco de pó branco dentro da folha também é mancha
        return np.isin(rot, idx[ok])

    # buraco DENTRO da folha: pequeno = mancha (fica); grande = só fica se parecer mancha ou pó branco (senão é terra entre plantas)
    buracos = folha & ~fechado
    grandes = _manchas_grandes(buracos, 0.06 * total)
    folha &= ~(grandes & ~parece_mancha(grandes))
    # mancha grande na BORDA da folha (não forma buraco): olha o contorno "esticado" (fecho convexo) de cada folha grande
    candidato = ndi.binary_opening(contorno_convexo(folha, 0.05 * total) & ~folha & doente, iterations=2)
    candidato = _manchas_grandes(candidato, 0.01 * total, valores=v, media_min=0.28)   # grande e não escuro
    folha |= ndi.binary_closing(candidato, iterations=raio) & ~flor
    folha = ndi.binary_opening(folha, iterations=2) & ~morango & ~flor & ~pele
    folha &= ndi.binary_fill_holes(massa)                      # 10/12: o fechamento acima não pode trazer os talos de volta
    if MOLDURA["caixa"] is not None:                           # 11/12 (v2.2): fora da moldura não conta
        fora = _fora_da_moldura(folha.shape)
        folha &= ~fora
        pele = pele | fora                                     # quadrado com mais de 10% fora da moldura não vota
    EXTRA.clear(); EXTRA.update(pele=pele)
    return folha, morango, flor, esc


def quadrados_de_folha(im, tamanhos=TAMANHOS_QUADRADO, min_folha=MIN_FOLHA_NO_QUADRADO, max_quadrados=MAX_QUADRADOS):
    """Quadrados (x0, y0, x1, y1) da foto original com bastante folha e sem morango/flor."""
    folha, morango, flor, esc = mascaras_da_foto(im)
    pele = EXTRA.get("pele", np.zeros_like(folha))
    Hm, Wm = folha.shape
    soma_p = np.pad(pele.astype(np.float32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    soma_f = np.pad(folha.astype(np.float32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    soma_o = np.pad((morango | flor).astype(np.float32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    def fracao(ii, x, y, L):
        return (ii[y + L, x + L] - ii[y, x + L] - ii[y + L, x] + ii[y, x]) / (L * L)

    # v4.2: nitidez e brilho de cada quadrado. Quadrado BORRADO (fora de foco) ou ESCURO demais (sombra) não vota:
    # a rede não aprendeu a julgar folha assim e confundia borrão/sombra com mancha.
    NITIDEZ.clear(); NITIDEZ.update(fracao_borrada=0.0, melhor=0.0)
    peq = im.convert("L").resize((Wm, Hm), Image.BILINEAR)
    cinza = np.asarray(peq, np.float32) / 255
    nitidez = ndi.laplace(ndi.gaussian_filter(cinza, 0.7)) ** 2
    soma_n = np.pad(nitidez.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    soma_v = np.pad(cinza.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def varrer(tamanhos):
        lista = []
        for t in tamanhos:
            L = max(16, int(min(Wm, Hm) * t))
            passo = max(4, L // 4) if MOLDURA["caixa"] is None else max(2, L // 12)   # 11/12: moldura = passo fino
            for y in range(0, Hm - L + 1, passo):
                for x in range(0, Wm - L + 1, passo):
                    if (fracao(soma_o, x, y, L) <= 0.01 and fracao(soma_v, x, y, L) >= MIN_BRILHO_QUADRADO
                            and fracao(soma_p, x, y, L) <= MAX_PELE_NO_QUADRADO):
                        lista.append((fracao(soma_f, x, y, L), x, y, L, fracao(soma_n, x, y, L)))
        if lista:                                   # nitidez comparada com o quadrado mais nítido da própria foto
            melhor = max(c[4] for c in lista)
            com_folha = [c for c in lista if c[0] >= min_folha] or lista
            NITIDEZ["fracao_borrada"] = float(np.mean([c[4] < MIN_NITIDEZ_RELATIVA * melhor for c in com_folha]))
            NITIDEZ["melhor"] = float(melhor)
            lista = [c for c in lista if c[4] >= MIN_NITIDEZ_RELATIVA * melhor]
        return [c[:4] for c in lista]

    todos = varrer(tamanhos)
    candidatos = [c for c in todos if c[0] >= min_folha]
    if not candidatos:                               # foto com pouca folha: aceita quadrados com um pouco menos de folha
        candidatos = [c for c in todos if c[0] >= min(min_folha, MIN_FOLHA_RESERVA)]
    if not candidatos and MOLDURA["caixa"] is None:  # v4: planta pequena na foto (muda): tenta quadrados menores
        # (11/12: com moldura NÃO: quadrado menor = folha ampliada demais, e a rede via nervuras como doença)
        candidatos = [c for c in varrer(TAMANHOS_PEQUENOS) if c[0] >= MIN_FOLHA_RESERVA]
    candidatos.sort(key=lambda c: -c[0])
    escolhidos = []                                  # evita quadrados quase iguais
    for f, x, y, L in candidatos:
        if all(max(0, min(x + L, x2 + L2) - max(x, x2)) * max(0, min(y + L, y2 + L2) - max(y, y2)) / min(L, L2) ** 2 <= 0.6
               for _, x2, y2, L2 in escolhidos):
            escolhidos.append((f, x, y, L))
        if len(escolhidos) >= max_quadrados:
            break
    caixas = [(round(x / esc), round(y / esc), round((x + L) / esc), round((y + L) / esc)) for _, x, y, L in escolhidos]
    return caixas, (folha, morango, flor, pele)



# ---------- pontinhos brancos de oídio (novo na v4.3) ----------
# Oídio fraco aparece como MUITOS pontinhos brancos redondos espalhados na folha. Eles são pequenos demais para a rede
# (que vê cada quadrado em 128×128), então aqui eles são contados direto na foto, em resolução maior.
LADO_PONTOS = 768
MIN_PONTOS_OIDIO = 95        # pontinhos por 10.000 pixels de folha (nas folhas sadias testadas, o máximo foi 87)

def pontos_brancos(im, lado=LADO_PONTOS):
    im = im.convert("RGB").copy()
    im.thumbnail((lado, lado))
    folha, _, _, _ = mascaras_da_foto(im)
    f = np.asarray(Image.fromarray(folha.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
    f = ndi.binary_erosion(f, iterations=4)               # longe da borda da folha
    if f.sum() < 500:
        return 0.0
    hsv = np.asarray(im.convert("HSV")).astype(np.float32) / 255
    s, v = hsv[..., 1], hsv[..., 2]
    claro = v - ndi.grey_opening(v, size=(9, 9))          # bem mais claro que a folha em volta
    ponto = (claro > 0.10) & (s < 0.40) & f
    rot, n = ndi.label(ponto)
    if n == 0:
        return 0.0
    areas = ndi.sum(ponto, rot, np.arange(1, n + 1))
    redondos = 0
    for k, (ys, xs) in enumerate(ndi.find_objects(rot)):
        a, b = ys.stop - ys.start, xs.stop - xs.start
        if 3 <= areas[k] <= 80 and max(a, b) <= 3 * min(a, b) + 1:   # pontinho redondo, não risco de reflexo na nervura
            redondos += 1
    return float(redondos / f.sum() * 1e4)


# ---------- mancha pequena de outra cor (novo em 10/12) ----------
# Teste com usuário real: uma folha com UMA mancha clara bem visível saiu "saudável", porque a mancha era pequena
# e nenhum quadrado da rede chegou perto de 50%. Doença passar é pior que alarme falso: então, se a folha tem
# uma mancha nítida de outra cor (castanha, amarela, palha, roxa) longe da borda, a resposta não pode ser "saudável".
LADO_MANCHAS = 768
MANCHA_AREA_MIN = 0.003      # mancha com pelo menos 0,3% da área de folha...
MANCHA_DIST_MIN = 0.40       # ...e cor bem diferente do verde da própria folha (distância RGB 0-1)
MANCHA_AREA_MAX = 0.40       # 10/12 (2º teste): lesão grande de perto (até 40% da folha) também conta
MANCHA_REDE_MIN = 0.85       # mancha nítida + rede com pelo menos isto no mesmo lugar = folha_ruim
# v3.2 (10/12, 3º teste): mancha nítida GRANDE decide sozinha, mesmo com a rede dizendo "saudável".
# A rede v4.1 quase não acende em lesão grande e clara (bege/palha), então ela não pode ter a última palavra.
# Testado nas 450 fotos públicas: +5 doenças certas, +2 alarmes falsos em 150 folhas saudáveis (1% -> 3 alarmes).
MANCHA_GRANDE = 0.005        # mancha com pelo menos 0,5% da folha (11/12: era 1%; foto de longe com várias folhas deixava a mancha "pequena")
MANCHA_VERDE_EM_VOLTA = 0.5  # ...e pelo menos metade da volta dela é folha verde (terra/palha do fundo não conta)
MANCHA_NITIDEZ_MIN = 0.5     # 10/12: a volta da mancha tem que estar pelo menos meio tão em foco quanto a folha
                             # (fundo desfocado, terra e vão entre folhas davam alarme falso; 450 fotos: 7 -> 3 alarmes)

def manchas_na_folha(im, lado=LADO_MANCHAS):
    """Manchas compactas de outra cor DENTRO da folha (longe da borda). Devolve lista de dicts com a caixa na foto original."""
    W0, H0 = im.size
    im = im.convert("RGB").copy()
    im.thumbnail((lado, lado))
    k = W0 / im.width
    folha, _, _, _ = mascaras_da_foto(im)
    f = np.asarray(Image.fromarray(folha.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
    dentro = ndi.binary_erosion(f, iterations=max(3, round(0.025 * max(im.size))))   # longe da borda da folha
    if dentro.sum() < 2000:
        return []
    hsv = np.asarray(im.convert("HSV")).astype(np.float32) / 255
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rgb = np.asarray(im).astype(np.float32) / 255
    verde = (h > 0.16) & (h < 0.50)
    base = dentro & verde
    # nitidez local (fundo desfocado não é folha em foco: mancha lá é borrão de terra/fundo)
    cinza = np.asarray(im.convert("L"), np.float32) / 255
    energia = ndi.uniform_filter(ndi.laplace(ndi.gaussian_filter(cinza, 1.0)) ** 2, 15)
    nitidez_folha = float(np.median(energia[base])) if base.sum() > 100 else float(np.median(energia))
    cor_folha = np.median(rgb[base], 0) if base.sum() > 100 else np.median(rgb[dentro], 0)
    dist = np.linalg.norm(rgb - cor_folha, axis=-1)
    cand = ndi.binary_opening(~verde & (s > 0.10) & (v > 0.25) & (dist > 0.20) & f, iterations=1)
    # 11/12: lesão com textura (pontilhada, com nervuras verdes cruzando) saía em vários pedaços na foto em
    # resolução alta, e nenhum pedaço chegava ao tamanho mínimo. Junta os pedaços vizinhos e fecha os buraquinhos.
    junta = max(2, round(0.006 * max(im.size)))
    cand = ndi.binary_fill_holes(ndi.binary_closing(cand, iterations=junta)) & f
    rot, n = ndi.label(cand)
    if n == 0:
        return []
    idx = np.arange(1, n + 1)
    area = ndi.sum(cand, rot, idx); no_meio = ndi.mean(dentro, rot, idx); d_media = ndi.mean(dist, rot, idx)
    A = f.sum()
    saida = []
    for j, (ys, xs) in enumerate(ndi.find_objects(rot)):
        a, b = ys.stop - ys.start, xs.stop - xs.start
        compacta = max(a, b) <= 4 * min(a, b) + 2 and area[j] / (a * b) >= 0.35     # mancha, não risco/nervura
        if area[j] >= 0.0008 * A and area[j] <= MANCHA_AREA_MAX * A and no_meio[j] >= 0.8 and compacta:
            # 10/12: quanto da volta da mancha é folha VERDE (mancha de doença fica cercada de folha;
            # terra ou palha do fundo que entrou na máscara não fica)
            y0, y1 = max(0, ys.start - a), min(f.shape[0], ys.stop + a); x0, x1 = max(0, xs.start - b), min(f.shape[1], xs.stop + b)
            mancha = rot[y0:y1, x0:x1] == j + 1
            anel = ndi.binary_dilation(mancha, iterations=max(3, round(0.3 * max(a, b)))) & ~mancha
            verde_em_volta = float(verde[y0:y1, x0:x1][anel].mean()) if anel.any() else 0.0
            nitidez = float(np.median(energia[y0:y1, x0:x1][anel]) / (nitidez_folha + 1e-9)) if anel.any() else 0.0
            saida.append({"area": float(area[j] / A), "dist": float(d_media[j]), "verde_em_volta": verde_em_volta, "nitidez": nitidez,
                          "caixa": tuple(round(c * k) for c in (xs.start, ys.start, xs.stop, ys.stop))})
    return sorted(saida, key=lambda m: -m["area"] * m["dist"])


def quadrado_em_volta(caixa, W, H, minimo):
    """Quadrado centrado na mancha, com 3x o tamanho dela (e pelo menos `minimo` px), dentro da foto."""
    x0, y0, x1, y1 = caixa
    L = int(min(max(3 * max(x1 - x0, y1 - y0), minimo), W, H))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    x = min(max(0, cx - L // 2), W - L); y = min(max(0, cy - L // 2), H - L)
    return (x, y, x + L, y + L)


# ======================================================================
# Modelo
# ======================================================================
def achar_modelo(caminho=None):
    """Caminho dado, ou variável AQUAVITA_MODELO, ou o .keras mais novo da pasta modelo/."""
    caminho = caminho or os.environ.get("AQUAVITA_MODELO")
    if caminho:
        return caminho
    candidatos = sorted(glob.glob(os.path.join(PASTA_MODELO, "*.keras")), key=os.path.getmtime)
    if not candidatos:
        raise FileNotFoundError("Nenhum arquivo .keras na pasta modelo/. Coloque o modelo lá.")
    return candidatos[-1]


def _montar_v3():
    """A rede do grupo (mesma arquitetura da v3 à v4.1), montada no código. Usada só se o .keras não abrir (versão diferente do Keras)."""
    from tensorflow.keras import layers
    entrada = tf.keras.Input(shape=TAMANHO + (3,))
    x = layers.Rescaling(1.0 / 255, name="rescaling")(entrada)
    for nome, filtros in (("conv2d", 16), ("conv2d_1", 32), ("conv2d_2", 64), ("ultima_conv", 64)):
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu", name=nome)(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu", name="dense")(x)
    saida = layers.Dense(2, activation="softmax", name="dense_1")(x)
    return tf.keras.Model(entrada, saida, name="folha_boa_ruim_aquavita")


def _carregar_pesos_direto(caminho):
    """Lê os pesos de dentro do .keras (é um zip) sem depender da versão do Keras."""
    import h5py
    with zipfile.ZipFile(caminho) as z:
        dados = z.read("model.weights.h5")
    modelo = _montar_v3()
    with h5py.File(io.BytesIO(dados), "r") as f:
        grupos = f["layers"]
        convs = sorted([n for n in grupos if n.startswith("conv2d")], key=lambda n: int(n.split("_")[-1]) if "_" in n else 0)
        denses = sorted([n for n in grupos if n.startswith("dense")], key=lambda n: int(n.split("_")[-1]) if "_" in n else 0)
        alvo = ["conv2d", "conv2d_1", "conv2d_2", "ultima_conv", "dense", "dense_1"]
        for nome_modelo, nome_h5 in zip(alvo, convs + denses):
            v = grupos[nome_h5]["vars"]
            modelo.get_layer(nome_modelo).set_weights([v["0"][()], v["1"][()]])
    return modelo


def carregar_modelo(caminho=None):
    caminho = achar_modelo(caminho)
    try:
        modelo = tf.keras.models.load_model(caminho, compile=False)
        jeito = "load_model"
    except Exception as erro:                      # ex.: Keras de outra versão
        print(f"⚠️  load_model falhou ({type(erro).__name__}); lendo só os pesos (arquitetura v3/v4.1).")
        modelo = _carregar_pesos_direto(caminho)
        jeito = "pesos direto (rede montada no código)"
    versao = os.path.splitext(os.path.basename(caminho))[0].replace("folha_boa_ruim_", "")
    convs = [c for c in modelo.layers if isinstance(c, tf.keras.layers.Conv2D)]
    camada_cam = "ultima_conv" if any(c.name == "ultima_conv" for c in modelo.layers) else convs[-1].name
    modelo_cam = tf.keras.Model(modelo.inputs, [modelo.get_layer(camada_cam).output, modelo.output])
    print(f"✅ Modelo carregado: {caminho} | versão: {versao} | jeito: {jeito}")
    return {"modelo": modelo, "modelo_cam": modelo_cam, "versao": versao, "arquivo": os.path.basename(caminho)}


# ======================================================================
# Foto -> resultado
# ======================================================================
def abrir_foto(arquivo):
    """Igual ao treino: gira conforme o celular (EXIF) e fundo transparente vira branco."""
    im = Image.open(arquivo)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        fundo = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(fundo, im)
    im = im.convert("RGB")
    if max(im.size) > LADO_MAXIMO_FOTO:
        im.thumbnail((LADO_MAXIMO_FOTO, LADO_MAXIMO_FOTO), Image.LANCZOS)
    return im


def preparar(im):
    return tf.image.resize(np.asarray(im, dtype=np.float32), TAMANHO, antialias=True).numpy()


# regra v4.3 (recorte e regra v4.3; mesma rede v4.1)
REGRA = "v4.3"
LIMIAR_RUIM_QUADRADO = 0.85  # certeza mínima da rede no quadrado
MIN_QUADRADOS_RUINS = 2      # quadrados doentes para responder folha_ruim (1 se a foto só tem 1 ou 2 quadrados)
MAX_BOA = 0.50               # folha_boa: nenhum quadrado acima de 50%...
FRACAO_BOA = 0.60            # ...pelo menos 60% dos quadrados com chance de doença <= 35%...
INTEIRA_BOA = 0.60           # ...e a foto inteira abaixo de 60%
POUCOS_QUADRADOS = 3         # v4.2: com até 3 quadrados, a foto inteira entra como mais um voto

def _decidir(q_inteira, q):
    """q = chance de folha_ruim de cada quadrado. Devolve (classe, confiança, índice do quadrado que decidiu, observação)."""
    if len(q) == 0:                                      # não achou folha: usa a foto inteira
        k = RUIM if q_inteira >= 0.5 else BOA
        conf = q_inteira if k == RUIM else 1 - q_inteira
        return (CLASSES[k] if conf >= LIMIAR_CONFIANCA else "incerto"), float(conf), None, "não achei folha; usei a foto inteira"
    # v4.2: com poucos quadrados (folha pequena ou sozinha na foto), os quadrados podem não pegar a BORDA da folha,
    # onde fica a queima. Aí a foto inteira também vota, como se fosse mais um quadrado.
    precisa = 1 if len(q) <= 2 else MIN_QUADRADOS_RUINS     # conta só os quadrados de verdade
    if len(q) <= POUCOS_QUADRADOS:
        q = np.append(q, q_inteira)
    fortes = [i for i in range(len(q)) if q[i] >= LIMIAR_RUIM_QUADRADO]
    if len(fortes) >= precisa:
        i = max(fortes, key=lambda j: q[j])
        return "folha_ruim", float(q[i]), i, f"{len(fortes)} quadrado(s) com sinal de doença"
    if len(fortes) == 1:
        return "incerto", float(q[fortes[0]]), fortes[0], "possível mancha em um lugar só: tire uma foto de perto dessa folha"
    if q.max() < MAX_BOA and (q <= 0.35).mean() >= FRACAO_BOA and q_inteira < INTEIRA_BOA:
        return "folha_boa", float(1 - q.mean()), int(q.argmin()), "nenhum quadrado com sinal de doença"
    return "incerto", float(max(q.max(), 1 - q.mean())), int(q.argmax()), "a rede ficou em dúvida"

FOTO_BORRADA = 0.5           # v4.2: metade ou mais dos quadrados de folha borrados = pedir outra foto (se não for doença clara)
AVISO_BORRADA = 0.3          # a partir daqui, o pedido de outra foto lembra de deixar a folha em foco

def decidir(q_inteira, q, fracao_borrada=0.0, pontos=0.0):
    n = len(q)
    classe, conf, i, obs = _decidir(q_inteira, q)
    # v4.3: muitos pontinhos brancos na folha + a rede já desconfiada (algum quadrado >= 50%) = oídio
    if classe != "folha_ruim" and n and pontos >= MIN_PONTOS_OIDIO and q.max() >= 0.5:
        i = int(np.argmax(q))
        return "folha_ruim", float(q[i]), i, f"muitos pontinhos brancos na folha ({pontos:.0f} por 10 mil pixels): possível oídio"
    if i is not None and i >= n:                        # quem decidiu foi a foto inteira (v4.2)
        i, obs = None, obs + " (a foto inteira também votou: a folha está pequena na foto)"
    if fracao_borrada >= FOTO_BORRADA and classe == "folha_boa":
        classe, obs = "incerto", "boa parte da foto está borrada"
    if classe == "incerto" and fracao_borrada >= AVISO_BORRADA:
        obs += "; parte da foto está borrada: tire outra com a folha em foco"
    return classe, conf, i, obs

def grad_cam(m, arr, classe_idx):
    with tf.GradientTape() as tape:
        saida_conv, pred = m["modelo_cam"](arr[None], training=False)
        alvo = pred[:, classe_idx]
    grads = tape.gradient(alvo, saida_conv)
    pesos = tf.reduce_mean(grads, axis=(0, 1, 2))
    mapa = tf.reduce_sum(saida_conv[0] * pesos, axis=-1)
    mapa = tf.maximum(mapa, 0) / (tf.reduce_max(mapa) + 1e-8)
    return tf.image.resize(mapa[..., None], TAMANHO).numpy()[..., 0]


# ---------- 10/12: mapa de calor mais sensível (opção 4 + mancha de cor) ----------
# O Grad-CAM de uma camada só (16x16) marcava só pontinhos e quase nunca a lesão grande e clara.
# Opção 4: Grad-CAM de 2 camadas (16x16 e 32x32) e da foto girada/espelhada 8 vezes, somados e suavizados.
# + mancha de cor: partes da FOLHA com cor bem diferente do verde (bege, marrom, amarelo, roxo) também acendem,
#   só no mapa da classe "ruim". A decisão boa/ruim/incerto NÃO muda: só o mapa e as hipóteses.
MAPA_SENSIVEL = True        # False = volta ao Grad-CAM antigo (uma camada)
PESO_MANCHA_COR = 0.9       # quanto a mancha de cor pesa no mapa (0 = só a rede)


def _grad_cam_camada(modelo_cam, arr, classe_idx):
    with tf.GradientTape() as tape:
        saida_conv, pred = modelo_cam(arr[None], training=False)
        alvo = pred[:, classe_idx]
    grads = tape.gradient(alvo, saida_conv)
    pesos = tf.reduce_mean(grads, axis=(0, 1, 2))
    mapa = tf.maximum(tf.reduce_sum(saida_conv[0] * pesos, axis=-1), 0)
    mapa = mapa / (tf.reduce_max(mapa) + 1e-8)
    return tf.image.resize(mapa[..., None], TAMANHO).numpy()[..., 0]


def _modelos_cam(m):
    """A última camada convolucional (a de sempre) e a anterior, com mais resolução."""
    if "modelos_cam_sensivel" not in m:
        convs = [c for c in m["modelo"].layers if isinstance(c, tf.keras.layers.Conv2D)]
        m["modelos_cam_sensivel"] = [m["modelo_cam"]] + [
            tf.keras.Model(m["modelo"].inputs, [convs[-2].output, m["modelo"].output])] if len(convs) >= 2 else [m["modelo_cam"]]
    return m["modelos_cam_sensivel"]


def _mancha_de_cor(arr, folha_pedaco=None):
    """0..1: onde o pedaço tem cor bem diferente do verde da própria folha (lesão, queima, pó)."""
    pedaco = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    hsv = np.asarray(pedaco.convert("HSV")).astype(np.float32) / 255
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rgb = np.asarray(pedaco).astype(np.float32) / 255
    verde = (h > 0.16) & (h < 0.50)
    cor_folha = np.median(rgb[verde], 0) if verde.sum() > 50 else np.median(rgb.reshape(-1, 3), 0)
    dist = np.linalg.norm(rgb - cor_folha, axis=-1)
    mancha = ndi.binary_opening(~verde & (s > 0.10) & (v > 0.25) & (dist > 0.25), iterations=1)
    if folha_pedaco is not None and folha_pedaco.any():          # só dentro da folha (terra/fundo não acende)
        f = np.asarray(Image.fromarray(folha_pedaco.astype(np.uint8) * 255).resize(TAMANHO, Image.NEAREST)) > 0
        mancha &= f
    # 11/12: só mancha CERCADA de verde (dentro do contorno de uma folha verde). Dedo, terra e fundo que a máscara
    # deixou passar não ficam cercados de verde, então não acendem mais o mapa inteiro.
    contorno_verde = ndi.binary_fill_holes(ndi.binary_closing(verde, iterations=4))
    mancha &= contorno_verde
    return ndi.gaussian_filter(mancha.astype(np.float32), 2)


def mapa_sensivel(m, arr, classe_idx, folha_pedaco=None):
    if not MAPA_SENSIVEL:
        return grad_cam(m, arr, classe_idx)
    mapas = []
    for espelho in (False, True):
        a0 = arr[:, ::-1] if espelho else arr
        for giro in range(4):
            a = np.ascontiguousarray(np.rot90(a0, giro))
            mp = np.mean([_grad_cam_camada(mc, a, classe_idx) for mc in _modelos_cam(m)], axis=0)
            mp = np.rot90(mp, -giro)
            mapas.append(mp[:, ::-1] if espelho else mp)
    mapa = ndi.gaussian_filter(np.mean(mapas, axis=0), 3)
    mapa = mapa / (mapa.max() + 1e-8)
    if classe_idx == RUIM and PESO_MANCHA_COR > 0:
        mapa = np.maximum(mapa, PESO_MANCHA_COR * _mancha_de_cor(arr, folha_pedaco))
        mapa = mapa / (mapa.max() + 1e-8)
    return mapa.astype(np.float32)


def _folha_do_pedaco(mascaras, im, caixa):
    folha = mascaras[0]
    esc = folha.shape[1] / im.width
    x0, y0, x1, y1 = caixa if caixa is not None else (0, 0, im.width, im.height)
    x0, y0, x1, y1 = [round(v * esc) for v in (x0, y0, x1, y1)]
    return folha[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]


# ---------- imagens que vão para o app ----------
def _png_base64(im, lado=None):
    if lado:
        im = im.copy(); im.thumbnail((lado, lado), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _cores_calor(mapa):
    """Mapa 0..1 -> cores azul, verde, amarelo, vermelho (parecido com o 'jet' do caderno)."""
    x = np.clip(mapa, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


COR_RUIM, COR_BOA, COR_DUVIDA = (214, 39, 40), (44, 160, 44), (255, 191, 0)


def _foto_com_quadrados(im, caixas, q, mascaras, i_decidiu):
    folha, morango, flor = mascaras[:3]
    pele = mascaras[3] if len(mascaras) > 3 else np.zeros_like(folha)
    base = im.copy()
    camada = np.zeros(folha.shape + (4,), np.uint8)
    camada[folha] = (26, 204, 51, 70)
    camada[morango | flor | pele] = (255, 0, 0, 120)
    camada = Image.fromarray(camada, "RGBA").resize(im.size, Image.NEAREST)
    base = Image.alpha_composite(base.convert("RGBA"), camada).convert("RGB")
    d = ImageDraw.Draw(base)
    esp = max(3, round(max(im.size) / 220))
    for j, (c, p) in enumerate(zip(caixas, q)):
        cor = COR_RUIM if p >= LIMIAR_CONFIANCA else (COR_BOA if p <= 1 - LIMIAR_CONFIANCA else COR_DUVIDA)
        d.rectangle(c, outline=cor, width=esp * (2 if j == i_decidiu else 1))
    return base


def _mapa_na_foto(im, caixa, mapa):
    """Foto inteira com o mapa de calor pintado só no pedaço que decidiu (ou na foto toda) e uma moldura."""
    base = im.convert("RGB").copy()
    x0, y0, x1, y1 = caixa if caixa is not None else (0, 0, im.width, im.height)
    pedaco = base.crop((x0, y0, x1, y1))
    calor = Image.fromarray(_cores_calor(mapa)).resize(pedaco.size, Image.BILINEAR)
    forca = np.clip((mapa - 0.2) / 0.6, 0, 1)              # só pinta onde a rede olhou (o resto fica com a cor da foto)
    alfa = Image.fromarray((forca * 230).astype(np.uint8)).resize(pedaco.size, Image.BILINEAR)
    pedaco.paste(calor, (0, 0), alfa)                      # mais forte onde a rede olhou mais
    base.paste(pedaco, (x0, y0))
    if caixa is not None:
        esp = max(3, round(max(im.size) / 200))
        ImageDraw.Draw(base).rectangle((x0, y0, x1, y1), outline=(255, 255, 255), width=esp)
    return base


def analisar(m, arquivo, com_imagens=True, com_evidencia=False, da_moldura=False, caixa_moldura=None):
    """caixa_moldura (11/12, v2.2): (x0, y0, x1, y1) em frações da foto; só o que está dentro analisa."""
    MOLDURA["caixa"] = caixa_moldura
    try:
        return _analisar(m, arquivo, com_imagens, com_evidencia, da_moldura or caixa_moldura is not None)
    finally:
        MOLDURA["caixa"] = None


def _analisar(m, arquivo, com_imagens=True, com_evidencia=False, da_moldura=False):
    """com_imagens=False pula o mapa de calor e as imagens (o app do cliente não mostra; fica mais rápido).
    Recebe o caminho ou um arquivo aberto (bytes) da foto e devolve um dicionário pronto para virar JSON."""
    im = abrir_foto(arquivo)
    caixas, mascaras = quadrados_de_folha(im)
    inteira = im
    if MOLDURA["caixa"] is not None:                 # 11/12 (v2.2): "foto inteira" = só o que está na moldura
        x0, y0, x1, y1 = MOLDURA["caixa"]
        inteira = im.crop((round(x0 * im.width), round(y0 * im.height), round(x1 * im.width), round(y1 * im.height)))
    lote = np.stack([preparar(inteira)] + [preparar(im.crop(c)) for c in caixas])
    q_todos = m["modelo"].predict(lote, verbose=0)[:, RUIM]
    q_inteira, q = float(q_todos[0]), q_todos[1:]
    borrada = NITIDEZ.get("fracao_borrada", 0.0)
    pontos = pontos_brancos(im)
    classe, conf, i, obs = decidir(q_inteira, q, borrada, pontos)
    # 11/12: a pessoa usou a moldura, mas dentro dela quase não tem folha (dedo, talos, terra, fundo): não analisa
    fracao_folha = float(mascaras[0].mean())
    if MOLDURA["caixa"] is not None:                 # 11/12 (v2.2): folha medida só dentro da moldura
        Hf, Wf = mascaras[0].shape
        x0, y0, x1, y1 = MOLDURA["caixa"]
        dentro = mascaras[0][int(round(y0 * Hf)):max(int(round(y0 * Hf)) + 1, int(round(y1 * Hf))),
                             int(round(x0 * Wf)):max(int(round(x0 * Wf)) + 1, int(round(x1 * Wf)))]
        fracao_folha = float(dentro.mean())
    sem_folha_na_moldura = da_moldura and fracao_folha < MIN_FOLHA_MOLDURA

    # 10/12: mancha pequena não passa. Se a rede disse "saudável" mas a folha tem uma mancha nítida de outra cor,
    # a rede olha um quadrado em volta da mancha e a resposta vira "incerto" (pede foto de perto da mancha).
    # 10/12 (2º teste, foto de perto de uma lesão grande): se a rede ficou em dúvida, mas a mancha nítida está
    # no MESMO lugar em que a rede viu doença (>= 85%), a resposta é folha_ruim: duas provas no mesmo lugar.
    manchas = manchas_na_folha(im) if classe in ("folha_boa", "incerto") else []
    fortes = [mc for mc in manchas if mc["area"] >= MANCHA_AREA_MIN and mc["dist"] >= MANCHA_DIST_MIN
              and mc.get("nitidez", 1.0) >= MANCHA_NITIDEZ_MIN]
    if fortes:
        mc = fortes[0]
        caixa_m = quadrado_em_volta(mc["caixa"], im.width, im.height, round(0.25 * min(im.size)))
        arr_m = preparar(im.crop(caixa_m))
        q_m = float(m["modelo"].predict(arr_m[None], verbose=0)[0, RUIM])
        cx, cy = (mc["caixa"][0] + mc["caixa"][2]) / 2, (mc["caixa"][1] + mc["caixa"][3]) / 2
        no_lugar = [j for j in range(len(q)) if q[j] >= MANCHA_REDE_MIN
                    and caixas[j][0] <= cx <= caixas[j][2] and caixas[j][1] <= cy <= caixas[j][3]]
        caixas = list(caixas) + [caixa_m]
        lote = np.concatenate([lote, arr_m[None]])
        q = np.append(q, q_m)
        grande = mc["area"] >= MANCHA_GRANDE and mc.get("verde_em_volta", 0) >= MANCHA_VERDE_EM_VOLTA
        if grande and not (q_m >= MANCHA_REDE_MIN or no_lugar):          # v3.2: a mancha grande decide sozinha
            i = len(q) - 1
            classe, conf = "folha_ruim", max(q_m, 0.5)
            obs = (f"mancha nítida grande de outra cor ({mc['area'] * 100:.1f}% da folha), cercada de folha verde; "
                   f"a rede deu {q_m * 100:.0f}% nesse pedaço, mas a mancha é clara demais para dizer que está tudo bem")
        elif q_m >= MANCHA_REDE_MIN or no_lugar:
            i = len(q) - 1 if q_m >= max([q[j] for j in no_lugar], default=0) else no_lugar[0]
            classe, conf = "folha_ruim", float(q[i])
            obs = (f"mancha nítida de outra cor ({mc['area'] * 100:.1f}% da folha) no mesmo lugar em que a rede viu "
                   f"doença ({q[i] * 100:.0f}%)")
        elif classe == "folha_boa":
            i = len(q) - 1
            classe, conf = "incerto", max(q_m, 0.5)
            obs = (f"mancha de outra cor na folha ({mc['area'] * 100:.1f}% da folha; "
                   f"a rede deu {q_m * 100:.0f}% de chance de doença nesse pedaço): tire uma foto de perto dessa mancha")


    if sem_folha_na_moldura:
        classe, conf = "incerto", 0.5
        obs = (f"pouca folha dentro da moldura ({fracao_folha * 100:.0f}%): enquadre UMA folha, "
               "sem dedos, talos, flores ou terra")

    resultado_imagens = None
    arr = lote[1 + i] if i is not None else lote[0]
    mapa = None
    if com_imagens:
        k = RUIM if classe != "folha_boa" else BOA            # incerto: mostra onde a rede viu doença
        mapa = mapa_sensivel(m, arr, k, _folha_do_pedaco(mascaras, im, caixas[i] if i is not None else None))   # 10/12
        quadrado = Image.fromarray(arr.astype(np.uint8)).resize((256, 256), Image.LANCZOS)
        calor = Image.fromarray(_cores_calor(mapa)).resize((256, 256), Image.BILINEAR)
        calor = Image.blend(quadrado, calor, 0.45)
        resultado_imagens = {
              "foto_com_quadrados": _png_base64(_foto_com_quadrados(im, caixas, q, mascaras, i), 900),
              "quadrado_que_decidiu": _png_base64(quadrado),
              "mapa_de_calor": _png_base64(calor),
              "foto_com_mapa": _png_base64(_mapa_na_foto(im, caixas[i] if i is not None else None, mapa), 900),
        }

    # 26/11: evidência para o rag_heatmap (só folha_ruim): recorte que decidiu em resolução cheia + Grad-CAM da
    # classe "ruim" nesse recorte + máscara de folha recortada. Não muda a decisão; o app tira isto antes do JSON.
    evidencia = None
    # 04/12: também no "incerto" com um quadrado doente, para o caso de a foto seguinte confirmar a mancha
    # (memória das fotos no app.py). A decisão desta foto não muda.
    if com_evidencia and (classe == "folha_ruim"
                          or (classe == "incerto" and i is not None and q[i] >= LIMIAR_RUIM_QUADRADO)):
        caixa = caixas[i] if i is not None else (0, 0, im.width, im.height)
        cam = mapa if mapa is not None else mapa_sensivel(m, arr, RUIM, _folha_do_pedaco(mascaras, im, caixa))   # 10/12
        folha = mascaras[0]
        esc = folha.shape[1] / im.width
        x0, y0, x1, y1 = [round(v * esc) for v in caixa]
        mascara = folha[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
        evidencia = {"recorte": np.asarray(im.convert("RGB").crop(caixa)), "cam": np.asarray(cam, np.float32),
                     "mascara": mascara if mascara.any() else None}

    return {
        "_evidencia": evidencia,
        "classe": classe,                                  # folha_boa | folha_ruim | incerto
        "confianca": round(conf, 3),
        "observacao": obs,
        "pedir_nova_foto": classe == "incerto",
        "achou_folha": bool(caixas),
        "recorte": {
            "quadrados": int(len(q)),
            "doentes": int((q >= LIMIAR_RUIM_QUADRADO).sum()),
            "saudaveis": int((q <= 1 - LIMIAR_CONFIANCA).sum()),
            "maior_chance_doenca": round(float(q.max()), 3) if len(q) else None,
            "chance_doenca_foto_inteira": round(q_inteira, 3),
            "fracao_borrada": round(float(borrada), 2),
            "pontos_brancos": round(float(pontos), 1),
            "quadrado_que_decidiu": list(map(int, caixas[i])) if i is not None else None,
        },
        "imagens": resultado_imagens,
        # 25/11: quadrados onde a rede viu doença (caixa + chance). O agente de Diagnóstico usa isto
        # para olhar só esses pedaços com a rede de doenças, sem rodar a v4.3 de novo. Não muda a decisão.
        "quadrados_doentes": [[list(map(int, caixas[j])), round(float(q[j]), 3)] for j in range(len(q)) if q[j] >= 0.5],
        "modelo_versao": m["versao"],
        "regra": REGRA,
        "aviso": "Triagem automática por imagem. Não substitui a avaliação de um agrônomo.",
    }
