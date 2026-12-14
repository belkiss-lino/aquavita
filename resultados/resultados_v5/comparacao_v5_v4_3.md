## Resultado do treino (18/11/2026) e comparação com a v4.3

Treino feito com `MODO = "normal"` (12 épocas de cabeça + 6 de ajuste fino). Cada foto vira **certa**, **incerta** (pede outra foto) ou **errada**.

### Conjunto de teste separado (991 fotos que a v5 nunca viu)

| Grupo | Fotos | v5: certas / incertas / erradas | v4.3: certas / incertas / erradas |
|---|---|---|---|
| **Tudo** | 991 | **958 / 31 / 2** | 859 / 114 / 18 |
| folha_boa | 195 | 187 / 7 / 1 | 175 / 17 / 3 |
| folha_ruim | 796 | 771 / 24 / 1 | 684 / 97 / 15 |
| **Oídio** | 161 | **159 / 2 / 0** | 155 / 6 / 0 |
| PlantDoc · boa | 15 | 8 / 6 / 1 | 11 / 3 / 1 |
| SmartBerry · boa | 18 | 18 / 0 / 0 | 12 / 5 / 1 |
| SmartBerry · ruim | 45 | 39 / 6 / 0 | 36 / 8 / 1 |
| Strawberry Disease · ruim | 464 | 458 / 6 / 0 | 450 / 10 / 4 |
| Tipburn · boa | 93 | 92 / 1 / 0 | 84 / 8 / 1 |
| Tipburn · ruim | 121 | 108 / 12 / 1 | 33 / 78 / 10 |

Cuidado: a v4.3 foi treinada com outra divisão, então algumas dessas fotos podem ter estado no treino dela. Mesmo assim a v5 ganha.

### As 21 fotos do zip (fotomorangos.zip: 11 saudáveis e 10 doentes)

| | Certas | Incertas | Erradas | Doentes que passaram como saudáveis |
|---|---|---|---|---|
| **v4.3** (app atual) | **15** | 6 | **0** | **0** |
| v5 | 12 | 2 | 7 | 5 (morangodoente1, 2, 3, 4, 6) |
| v5b (zoom maior + ajuste fino em 80 camadas, teste) | 13 | 2 | 6 | 4 (morangodoente1, 2, 3, 4) |

A v5 acerta o **oidio.jpg** (100%) e erra 2 saudáveis com morango vermelho na foto (morango4 e morango7, alarme falso).
As doentes que ela deixa passar são fotos de **planta inteira** ou com doença **fraca** (morangodoente2 = oídio leve): olhando a foto toda,
a parte doente fica pequena. A v4.3 pega essas porque recorta a folha em quadrados e tem a regra dos pontinhos brancos.

**Conclusão:** a v5 é bem melhor em foto de **uma folha de perto** (o tipo do teste), mas em foto de planta inteira ela deixa doença passar.
Como deixar passar doença é o pior erro, **a v4.3 continua no app**. A v5 pode entrar se o app pedir sempre foto de perto de uma folha,
ou se ela for usada junto com o recorte da v4.3 (no lugar da rede pequena dentro de cada quadrado).
