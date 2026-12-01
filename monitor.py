"""
AquaVita · MLOps parte 4: monitor anônimo das fotos analisadas pelo app.

Cada foto vira UMA linha em logs/monitor_aquavita.csv, só com números da análise:
  dia (sem hora), versão do modelo e da regra, o que a rede disse, o que o app respondeu no fim,
  quem decidiu (rede ou Gemini), confiança, maior chance de doença, nº de quadrados, quanto da foto
  estava borrada, pontinhos brancos, brilho médio e quanto da foto é verde.

O que NÃO vai para o log: a foto, o nome do arquivo, o nome da pessoa, o local, o IP e o horário.
Esse log serve para ver se as fotos de verdade estão ficando diferentes das do treino (data drift):
mais "incerto", confiança caindo, fotos mais escuras etc. Quem lê o log é o notebook
AquaVita_Monitorar_e_Retreinar.ipynb (parte 4) ou:  python mlops/relatorio_monitor.py logs/monitor_aquavita.csv

Para desligar: variável de ambiente AQUAVITA_MONITOR=0.

Parte 5 (opcional, DESLIGADO por padrão): com AQUAVITA_GUARDAR_INCERTAS=1, a foto em que a REDE ficou em dúvida
é guardada em logs/fotos_incertas/ com nome aleatório (sem nome da pessoa, local ou horário), para o grupo
confirmar com o agrônomo e usar no retreino. Ligue só em testes do próprio grupo ou com o consentimento de quem
manda a foto (LGPD). Essas fotos NÃO vão para o GitHub (logs/ fica no .gitignore).
Para trocar o lugar do arquivo: AQUAVITA_MONITOR_ARQUIVO=caminho/do/arquivo.csv
"""
import os, io, csv, secrets, threading
from datetime import date

import numpy as np
from PIL import Image

PASTA_APP = os.path.dirname(os.path.abspath(__file__))
ARQUIVO = os.environ.get("AQUAVITA_MONITOR_ARQUIVO") or os.path.join(PASTA_APP, "logs", "monitor_aquavita.csv")
LIGADO = os.environ.get("AQUAVITA_MONITOR", "1") != "0"
COLUNAS = ["dia", "modelo_versao", "regra", "classe_rede", "classe_final", "decidiu", "confianca",
           "maior_chance_doenca", "chance_doenca_foto_inteira", "quadrados", "fracao_borrada",
           "pontos_brancos", "achou_folha", "brilho", "fracao_verde"]
GUARDAR_INCERTAS = os.environ.get("AQUAVITA_GUARDAR_INCERTAS", "0") == "1"
PASTA_INCERTAS = os.path.join(os.path.dirname(ARQUIVO), "fotos_incertas")
_TRAVA = threading.Lock()


def _medidas_da_foto(dados):
    """Brilho médio (0 a 1) e fração verde de uma miniatura 64x64. A foto não é guardada."""
    try:
        im = Image.open(io.BytesIO(dados)).convert("RGB")
        im.thumbnail((64, 64))
        a = np.asarray(im, dtype=np.float32) / 255.0
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        verde = ((g > r * 1.05) & (g > b * 1.05)).mean()
        return round(float(a.mean()), 3), round(float(verde), 3)
    except Exception:
        return "", ""


def registrar(resultado, dados_da_foto=None):
    """Chame uma vez por foto, depois da resposta pronta. Nunca derruba o app: erro aqui é ignorado."""
    if not LIGADO:
        return
    try:
        rec = resultado.get("recorte") or {}
        brilho, verde = _medidas_da_foto(dados_da_foto) if dados_da_foto else ("", "")
        linha = {
            "dia": date.today().isoformat(),
            "modelo_versao": resultado.get("modelo_versao", ""),
            "regra": resultado.get("regra", ""),
            "classe_rede": resultado.get("classe_rede", resultado.get("classe", "")),
            "classe_final": resultado.get("classe", ""),
            "decidiu": resultado.get("decidiu", ""),
            "confianca": resultado.get("confianca", ""),
            "maior_chance_doenca": rec.get("maior_chance_doenca", ""),
            "chance_doenca_foto_inteira": rec.get("chance_doenca_foto_inteira", ""),
            "quadrados": rec.get("quadrados", ""),
            "fracao_borrada": rec.get("fracao_borrada", ""),
            "pontos_brancos": rec.get("pontos_brancos", ""),
            "achou_folha": int(bool(resultado.get("achou_folha"))),
            "brilho": brilho,
            "fracao_verde": verde,
        }
        with _TRAVA:
            os.makedirs(os.path.dirname(ARQUIVO), exist_ok=True)
            novo = not os.path.exists(ARQUIVO)
            with open(ARQUIVO, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUNAS)
                if novo:
                    w.writeheader()
                w.writerow(linha)
            if GUARDAR_INCERTAS and dados_da_foto and linha["classe_rede"] == "incerto":
                os.makedirs(PASTA_INCERTAS, exist_ok=True)
                im = Image.open(io.BytesIO(dados_da_foto)).convert("RGB")       # regravar tira o EXIF (GPS, data, celular)
                im.save(os.path.join(PASTA_INCERTAS, f"incerta_{secrets.token_hex(4)}.jpg"), quality=92)
    except Exception as erro:                       # o monitor nunca pode atrapalhar a resposta ao usuário
        print(f"⚠️  monitor: não consegui registrar ({type(erro).__name__})")
