# v4.5 (v4.1 + 292 fotos saudáveis do Pl@ntNet) × v4.3 — 23/11/2026

Mesma rede (64.802 parâmetros) e mesma regra de resposta v4.3; só muda o treino (+292 fotos reais de folha saudável, CC BY-SA).
A morango7 agora conta como **ruim** (furos de inseto, correção do Matheus).

## Teste separado do notebook (fotos nunca vistas)
| | v4.1 (app) | v4.5 |
|---|---|---|
| Acurácia | 94,97% | 93,70% |
| F1 macro | 94,1% | 93,4% |
| campo · folha boa | 94,0% | 95,3% |
| campo · folha ruim | 91,6% | 87,5% |
| pedaço · folha boa | 94,3% | 96,1% |
| pedaço · folha ruim | 96,2% | 93,6% |

## 21 fotos do zip (certas / incertas / erradas)
| | v4.3 (rede v4.1) | v4.5 |
|---|---|---|
| Só a rede | 15 / 6 / 0 | 13 / 8 / 0 |
| Rede + Gemini nas incertas | 19 / 0 / 2 (morango6, morango9) | 19 / 0 / 2 (morango2, morango9) |
| Vezes que o Gemini é chamado | 6 | 8 |

Respostas do Gemini: as do teste real de 23/11 (gemini_21fotos.csv), sem rodar o Gemini de novo.

Por foto (v4.5 sozinha): acertou morango3 e morango6 (antes incertas), mas ficou incerta em morango2, 4, 8 e em 3 doentes (morangodoente1, 3, 4), que a v4.3 acertava.

**Conclusão:** a v4.5 ficou melhor em folha saudável de campo e pior em folha doente. Com o Gemini, empata com a v4.3 e chama o Gemini mais vezes. A v4.3 continua no app.
