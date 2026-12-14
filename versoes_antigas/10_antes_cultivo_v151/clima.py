"""
AquaVita · clima da região do cliente (Open-Meteo).

- Previsão:  https://api.open-meteo.com/v1/forecast      (sem chave)
- Cidade:    https://geocoding-api.open-meteo.com/v1/search
- CEP:       https://viacep.com.br (grátis, sem chave; CEP -> cidade/UF, depois a cidade vira coordenadas)
- Licença dos dados: CC BY 4.0, a fonte precisa ser citada na tela ("Open-Meteo.com").
  A API grátis é para uso NÃO comercial. Uso comercial exige plano pago da Open-Meteo.

Privacidade: a posição é arredondada para 0,1 grau (uns 10 km, nível de cidade) antes de sair do
servidor e não é salva em lugar nenhum. O cache guarda só o clima por posição arredondada, na memória.
As regras de risco são orientações gerais, não diagnóstico.
"""
import json, time, threading, urllib.parse, urllib.request

URL_PREVISAO = "https://api.open-meteo.com/v1/forecast"
URL_CIDADE = "https://geocoding-api.open-meteo.com/v1/search"
FONTE = {"nome": "Open-Meteo.com", "link": "https://open-meteo.com/", "licenca": "CC BY 4.0"}
CACHE_MIN = 30
_cache, _trava = {}, threading.Lock()

DESCRICAO = {0: "céu limpo", 1: "quase limpo", 2: "parcialmente nublado", 3: "nublado", 45: "neblina", 48: "neblina",
             51: "garoa fraca", 53: "garoa", 55: "garoa forte", 56: "garoa gelada", 57: "garoa gelada",
             61: "chuva fraca", 63: "chuva", 65: "chuva forte", 66: "chuva gelada", 67: "chuva gelada",
             71: "neve", 73: "neve", 75: "neve", 77: "neve", 80: "pancadas de chuva", 81: "pancadas de chuva",
             82: "pancadas fortes", 85: "neve", 86: "neve", 95: "trovoada", 96: "trovoada com granizo",
             99: "trovoada com granizo"}
ICONE = {0: "☀️", 1: "🌤️", 2: "⛅", 3: "☁️", 45: "🌫️", 48: "🌫️"}


def _icone(cod):
    if cod in ICONE: return ICONE[cod]
    if cod >= 95: return "⛈️"
    if cod >= 71 and cod not in (80, 81, 82): return "❄️"
    return "🌧️"


def _get(url, params, timeout=8):
    pedido = urllib.request.Request(url + ("?" + urllib.parse.urlencode(params) if params else ""), headers={"User-Agent": "AquaVita-app"})
    with urllib.request.urlopen(pedido, timeout=timeout) as r:
        return json.loads(r.read().decode())


def arredondar(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("posição inválida")
    return round(lat, 1), round(lon, 1)


UF = {"AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
      "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
      "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
      "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
      "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina", "SP": "São Paulo",
      "SE": "Sergipe", "TO": "Tocantins"}
SIGLA = {v: k for k, v in UF.items()}


def buscar_cidade(nome, uf=None):
    """Nome da cidade (pode ser 'Cidade, UF') -> (lat, lon, 'Cidade, UF'). Prioriza o Brasil."""
    nome = (nome or "").strip()[:80]
    if "," in nome and not uf:
        nome, uf = [x.strip() for x in nome.rsplit(",", 1)]
    uf = (uf or "").strip().upper()
    estado = UF.get(uf, "")
    if len(nome) < 2:
        return None
    for extra in ({"countryCode": "BR"}, {}):
        dados = _get(URL_CIDADE, {"name": nome, "count": 10, "language": "pt", "format": "json", **extra})
        res = dados.get("results") or []
        if estado:
            res = [r for r in res if r.get("admin1") == estado] or res
        if res:
            r = res[0]
            sigla = SIGLA.get(r.get("admin1", ""), r.get("admin1", ""))
            local = ", ".join(x for x in (r.get("name"), sigla if extra else r.get("country")) if x)
            return r["latitude"], r["longitude"], local
    return None


def buscar_cep(cep):
    """CEP (8 números) -> (lat, lon, 'Cidade, UF'), pelo ViaCEP + geocoding da Open-Meteo. Só a cidade é usada."""
    cep = "".join(c for c in str(cep) if c.isdigit())
    if len(cep) != 8:
        return None
    d = _get(f"https://viacep.com.br/ws/{cep}/json/", {})
    if d.get("erro") or not d.get("localidade"):
        return None
    return buscar_cidade(d["localidade"], d.get("uf"))


def buscar_clima(lat, lon):
    """Clima de agora + 3 dias para a posição (já arredondada). Usa cache de 30 min."""
    chave = arredondar(lat, lon)
    with _trava:
        item = _cache.get(chave)
        if item and time.time() - item[0] < CACHE_MIN * 60:
            return item[1]
    d = _get(URL_PREVISAO, {
        "latitude": chave[0], "longitude": chave[1], "timezone": "auto", "forecast_days": 3,
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,relative_humidity_2m_mean",
    })
    c, dia = d["current"], d["daily"]
    clima = {
        "agora": {"temperatura": c.get("temperature_2m"), "umidade": c.get("relative_humidity_2m"),
                  "chuva_mm": c.get("precipitation"), "codigo": c.get("weather_code"),
                  "descricao": DESCRICAO.get(c.get("weather_code"), ""), "icone": _icone(c.get("weather_code") or 0)},
        "dias": [{"data": dia["time"][i],
                  "max": dia["temperature_2m_max"][i], "min": dia["temperature_2m_min"][i],
                  "chuva_mm": (dia.get("precipitation_sum") or [0] * 3)[i] or 0,
                  "chance_chuva": (dia.get("precipitation_probability_max") or [None] * 3)[i],
                  "umidade": (dia.get("relative_humidity_2m_mean") or [None] * 3)[i],
                  "codigo": dia["weather_code"][i], "icone": _icone(dia["weather_code"][i] or 0),
                  "descricao": DESCRICAO.get(dia["weather_code"][i], "")}
                 for i in range(len(dia["time"]))],
    }
    clima["alertas"] = avaliar_riscos(clima)
    with _trava:
        _cache[chave] = (time.time(), clima)
    return clima


def avaliar_riscos(clima):
    """Regras simples e gerais para morango. Cada alerta: {tipo, titulo, texto}."""
    a, dias = clima["agora"], clima["dias"]
    alertas = []
    mins = [x["min"] for x in dias if x["min"] is not None]
    maxs = [x["max"] for x in dias if x["max"] is not None]
    if mins and min(mins) <= 3:
        alertas.append({"tipo": "geada", "titulo": "Risco de geada",
                        "texto": f"A mínima prevista é {min(mins):.0f} °C. Cubra o canteiro à noite (manta ou túnel) e retire de manhã."})
    chuva_total = sum(x["chuva_mm"] or 0 for x in dias)
    chance = max([x["chance_chuva"] or 0 for x in dias] or [0])
    if chuva_total >= 5 or chance >= 70:
        alertas.append({"tipo": "chuva", "titulo": "Chuva prevista",
                        "texto": f"Cerca de {chuva_total:.0f} mm nos próximos 3 dias. Folha e fruto molhados favorecem "
                                 "fungos como o mofo-cinzento: proteja do respingo e deixe o ar circular."})
    umid = [u for u in [a["umidade"]] + [x["umidade"] for x in dias] if u is not None]
    temp_media = [(x["max"] + x["min"]) / 2 for x in dias if x["max"] is not None and x["min"] is not None]
    if umid and temp_media and max(umid) >= 60 and any(15 <= t <= 27 for t in temp_media) and chuva_total < 15:
        alertas.append({"tipo": "oidio", "titulo": "Clima bom para o oídio",
                        "texto": "Temperatura amena com ar úmido favorece o oídio (pó branco nas folhas). "
                                 "Olhe as folhas, também por baixo, nos próximos dias."})
    if maxs and max(maxs) >= 32:
        alertas.append({"tipo": "calor", "titulo": "Calor forte",
                        "texto": f"Máxima de {max(maxs):.0f} °C. Regue cedo, no substrato, e use sombrite nas horas mais quentes."})
    return alertas


def resumo_para_agente(clima, local=""):
    """Texto curto que vai como 'detalhes' para o agente de Cultivo."""
    a, d = clima["agora"], clima["dias"]
    partes = [f"Clima atual na região do cliente{(' (' + local + ')') if local else ''}: "
              f"{a['temperatura']:.0f} °C, umidade {a['umidade']:.0f}%, {a['descricao']}."]
    if d:
        partes.append("Próximos dias: mínima " + f"{min(x['min'] for x in d):.0f} °C, máxima {max(x['max'] for x in d):.0f} °C, "
                      f"chuva total {sum(x['chuva_mm'] or 0 for x in d):.0f} mm.")
    if clima["alertas"]:
        partes.append("Alertas: " + "; ".join(x["titulo"] for x in clima["alertas"]) + ".")
    return " ".join(partes)


def clima_do_pedido(local):
    """local = {"lat":.., "lon":..}, {"cep": ".."} ou {"cidade": ".."} vindo da tela. Devolve (clima, nome_do_local) ou (None, None)."""
    if not isinstance(local, dict):
        return None, None
    nome = ""
    if local.get("lat") is not None and local.get("lon") is not None:
        lat, lon = arredondar(local["lat"], local["lon"])
        nome = str(local.get("nome") or "")[:80]
    elif local.get("cep"):
        achou = buscar_cep(local["cep"])
        if not achou:
            return None, None
        lat, lon, nome = achou
    elif local.get("cidade"):
        achou = buscar_cidade(local["cidade"])
        if not achou:
            return None, None
        lat, lon, nome = achou
    else:
        return None, None
    lat, lon = arredondar(lat, lon)
    return dict(buscar_clima(lat, lon), lat=lat, lon=lon), nome
