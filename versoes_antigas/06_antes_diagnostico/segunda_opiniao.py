"""
AquaVita · segunda opinião do Gemini (regra "v4.3 + Gemini", 23/11/2026).

A rede v4.3 decide primeiro. SÓ quando ela fica em dúvida ("incerto"), a foto vai para o Gemini,
que responde "doente", "saudavel" ou "incerto". Teste nas 21 fotos do zip:
  v4.3 sozinha 15 certas / 6 incertas / 0 erradas  ->  v4.3 + Gemini 18 / 0 / 3 (3 alarmes falsos, 0 doença passou).

- Usa a mesma chave do agente de Cultivo (GEMINI_API_KEY ou chave_gemini.txt). Sem chave, fica desligado
  e o app continua igual à v4.3 (pede outra foto).
- Checagem "é folha de morango?" (23/11, pedido do Matheus): a mesma pergunta diz se a foto é folha de morango.
  Com a checagem ligada, o Gemini é chamado em TODA foto (uma chamada só); se não for folha de morango, o app pede outra foto.
- A foto vai reduzida (lado maior até 1024 px, JPEG) para gastar menos e subir mais rápido.
- Qualquer erro (sem internet, limite 429, chave recusada) devolve None: o app continua com "incerto".
"""
import io
import json
import time

PERGUNTA = """Você é um agrônomo olhando uma foto enviada para um app de folhas de morango.
1) Diga se a foto mostra folha de MORANGO (Fragaria). Se for outra coisa (carro, pessoa, objeto, outra planta,
falso-morango/Potentilla), "e_folha_de_morango" é "nao". Se não der para saber, "incerto".
2) Se for morango, avalie SOMENTE as folhas. Responda "doente" se houver qualquer sinal de doença ou problema na folha
(manchas, pó branco de oídio, bordas queimadas ou secas, amarelecimento anormal, lesões,
furos ou recortes de mordida de inseto/praga).
Responda "saudavel" se as folhas visíveis parecem sadias. Responda "incerto" se a foto não permite decidir
(folha muito pequena, borrada, escura ou sem folha). Deixar passar uma doença é pior que um alarme falso.
Devolva só JSON: {"e_folha_de_morango": "sim" | "nao" | "incerto", "resposta": "saudavel" | "doente" | "incerto", "motivo": "frase curta"}"""

MODELOS = ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash")   # tenta na ordem
PARA_CLASSE = {"saudavel": "folha_boa", "doente": "folha_ruim"}
LADO_MAXIMO = 1024
TEMPO_POR_CHAMADA = 15     # segundos; se o Gemini não responder, desiste
TEMPO_TOTAL = 25           # segundos somando os modelos; depois disso o app segue só com a rede

_cliente, _tipos, MOTIVO_DESLIGADO = None, None, "nao_iniciado"


def ligar(chave):
    """Prepara o cliente do Gemini. Devolve True se ficou ligado."""
    global _cliente, _tipos, MOTIVO_DESLIGADO
    if not chave:
        MOTIVO_DESLIGADO = "sem_chave"
        return False
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        MOTIVO_DESLIGADO = "sem_biblioteca"
        return False
    try:      # sem novas tentativas automáticas (num 429 elas podem demorar minutos) e com tempo máximo
        opcoes = types.HttpOptions(timeout=TEMPO_POR_CHAMADA * 1000,
                                   retry_options=types.HttpRetryOptions(attempts=1))
    except Exception:   # versões antigas do google-genai
        opcoes = types.HttpOptions(timeout=TEMPO_POR_CHAMADA * 1000)
    _cliente, _tipos, MOTIVO_DESLIGADO = genai.Client(api_key=chave, http_options=opcoes), types, None
    return True


def ligado():
    return _cliente is not None


def _foto_reduzida(dados, mime_original):
    """JPEG com lado maior até LADO_MAXIMO. Se o Pillow não abrir (ex.: HEIC), manda como veio."""
    try:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(dados))).convert("RGB")
        im.thumbnail((LADO_MAXIMO, LADO_MAXIMO))
        saida = io.BytesIO()
        im.save(saida, "JPEG", quality=90)
        return saida.getvalue(), "image/jpeg"
    except Exception:
        return dados, mime_original or "image/jpeg"


def opinar(dados_da_foto, mime_original="image/jpeg"):
    """Devolve {"classe", "resposta", "e_morango", "motivo", "modelo"} ou None se não deu para perguntar."""
    if _cliente is None:
        return None
    foto, mime = _foto_reduzida(dados_da_foto, mime_original)
    parte = _tipos.Part.from_bytes(data=foto, mime_type=mime)
    config = _tipos.GenerateContentConfig(response_mime_type="application/json", temperature=0)
    inicio = time.monotonic()
    for modelo in MODELOS:
        if time.monotonic() - inicio > TEMPO_TOTAL - TEMPO_POR_CHAMADA:
            print("⚠️  segunda opinião: tempo esgotado, seguindo só com a rede")
            break
        try:
            r = _cliente.models.generate_content(model=modelo, contents=[parte, PERGUNTA], config=config)
            j = json.loads(r.text)
            resposta = str(j.get("resposta", "")).strip().lower()
            e_morango = str(j.get("e_folha_de_morango", "sim")).strip().lower()
            return {"classe": PARA_CLASSE.get(resposta, "incerto"), "resposta": resposta, "e_morango": e_morango,
                    "motivo": str(j.get("motivo", ""))[:200], "modelo": modelo}
        except Exception as erro:
            print(f"⚠️  segunda opinião ({modelo}) falhou: {type(erro).__name__}: {str(erro)[:120]}")
    return None
