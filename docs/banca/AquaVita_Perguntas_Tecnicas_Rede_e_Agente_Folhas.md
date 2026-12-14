# AquaVita · Perguntas técnicas: rede neural e agente das folhas

Lista para treinar com a banca, **só sobre a rede de folhas e o Agente de Diagnóstico**. Cada pergunta tem uma resposta curta, com os números reais do projeto.

Formato dos resultados: **certas / incertas / erradas**. "Errada" pode ser doença que passou como saudável (o pior caso) ou alarme falso.

Onde está no notebook **AquaVita_App_3.ipynb**: Parte 2 = `analise_folha.py` (rede e triagem), Parte 3 = `segunda_opiniao.py` (Gemini), Parte 4 = `rag_heatmap.py` (hipóteses), Parte 7 = `relatorio.py` (PDF), Parte 8 = `app.py` (orquestrador). O treino está em `Folha_Boa_ou_Ruim_v4_1.ipynb`.

> ⚠️ Onde aparece **(conferir)**, o dado não está no notebook do app. Confirme no notebook de treino antes da banca.

---

## Números para ter na ponta da língua

| O quê | Valor |
|---|---|
| Parâmetros | 64.802 |
| Entrada | 128 × 128 × 3 |
| Imagens de treino / validação / teste | 23.063 / 2.823 / 2.821 |
| Épocas | 28 (máximo 30, parada antecipada com paciência 5) |
| Acurácia no teste interno | 94,97% · F1 macro 0,941 |
| 21 fotos reais, só a rede (v4.3) | 15 / 6 / 0 |
| 21 fotos reais, rede + Gemini no incerto | 19 / 0 / 2 (2 alarmes falsos, 0 doença passou) |
| Teste separado de 177 fotos (v4.3) | 149 / 25 / 3 |
| Limiar de confiança | 80% (abaixo disso, incerto) |
| Limiar de quadrado doente | 85% |
| Pontinhos de oídio | ≥ 95 por 10 mil pixels de folha |

---

## 1. Arquitetura da rede

**1.1 Que tipo de rede é?**
Uma CNN (rede convolucional) de classificação binária: folha_boa × folha_ruim.

**1.2 Descreva as camadas.**
Rescaling (÷255) → 4 blocos de Conv2D 3×3 com ReLU e MaxPooling 2×2 (16, 32, 64 e 64 filtros) → Global Average Pooling → Dropout 0,3 → Dense 64 ReLU → Dense 2 softmax.

**1.3 Quantos parâmetros e de onde vêm?**
64.802. Conv: 448 + 4.640 + 18.496 + 36.928. Dense: 4.160 + 130.

**1.4 Por que tão pequena?**
O desafio pede uma rede simples feita pelo grupo. Além disso, ela roda em CPU, leva menos de um segundo por foto e é fácil de explicar. Rede pequena também decora menos (overfitting) com poucos dados de campo.

**1.5 Por que Global Average Pooling e não Flatten?**
Usa muito menos parâmetros (Flatten de 8×8×64 teria 4.096 entradas na Dense) e ajuda o Grad-CAM, porque cada filtro final vira um "detector" que é resumido numa média.

**1.6 Qual é o tamanho do mapa na última convolução?**
8 × 8 × 64 (128 → 64 → 32 → 16 → 8, por causa dos 4 MaxPooling).

**1.7 Por que softmax com 2 saídas e não sigmoid com 1?**
Dá no mesmo para duas classes. Usamos softmax com 2 saídas porque o Grad-CAM pode ser calculado para cada classe separadamente.

**1.8 Por que Dropout 0,3?**
Para a rede não depender de poucos neurônios e generalizar melhor. Foi o valor que funcionou desde a v1.

**1.9 Tem Batch Normalization?**
Não. Com uma rede pequena e lotes de 32, não foi necessário.

**1.10 Qual otimizador e função de perda?**
Taxa de aprendizado 0,001, lote 32. Otimizador Adam e perda de entropia cruzada **(conferir)**.

**1.11 Por que 128 × 128?**
É um equilíbrio entre detalhe e velocidade no Colab. Para não perder manchas pequenas, a foto é cortada em quadrados e cada quadrado é ampliado para 128.

**1.12 A rede é "do zero" mesmo?**
Sim. Os pesos começam aleatórios, sem ImageNet. A arquitetura também está escrita no código (`_montar_v3()`).

**1.13 Como o app carrega a rede se a versão do Keras mudar?**
Tenta `load_model`. Se falhar, monta a arquitetura no código e lê os pesos direto do arquivo `.keras`, que é um zip com `model.weights.h5`.
*Onde:* `carregar_modelo()`, `_carregar_pesos_direto()`.

---

## 2. Dados de treino

**2.1 Quais datasets?**
PlantVillage (laboratório: 456 saudáveis e 1.109 com leaf scorch), PlantDoc (96 saudáveis de campo), SmartBerry (125 saudáveis e 321 doentes), Tipburn (626 saudáveis e 805 com queima das bordas) e Strawberry Disease (1.584 doentes de campo, 684 delas com oídio).

**2.2 Por que não usaram fotos próprias no treino?**
O grupo não tem plantação. As fotos próprias (21) foram guardadas só para teste, para medir a rede em fotos que ela nunca viu.

**2.3 O que são as imagens "montadas"?**
Criamos imagens novas para ensinar o que importa:
- folhas coladas em fundos reais (terra, palha, mulching), 1.000 por classe e por tipo de fundo;
- detalhes como sombra, brilho, gota e desfoque, 400 por classe;
- 800 canteiros artificiais por classe;
- 600 imagens de oídio artificial por classe;
- 12.159 pedaços de folha.

**2.4 Por que colocar os mesmos fundos e objetos nas duas classes?**
Para a rede não aprender atalhos. Na v1, quase toda foto de campo era de folha doente, e a rede aprendeu "terra = doença". Com fundo, morango e sombra iguais nas duas classes, o único jeito de acertar é olhar a folha.

**2.5 Os dados estão desbalanceados?**
Sim. O nome do problema é **desbalanceamento de classes** (class imbalance): há mais folhas doentes, e quase todo o campo era doente. Tratamos com **pesos de classe** (class weighting), por classe × origem (laboratório × campo), e com **augmentation balanceado** (as mesmas montagens nas duas classes, um tipo de oversampling). Também testamos **undersampling** na v4.4 (tirar doentes), que não melhorou. Para medir, usamos **F1 macro**, porque a acurácia sozinha engana quando as classes são desbalanceadas.

**2.6 Que augmentation usaram?**
Giro, espelho, zoom e brilho, **sem mudar a cor**, porque a cor é justamente o sinal da doença (amarelo, marrom).

**2.7 Como dividiram treino, validação e teste?**
Mais ou menos 82% / 10% / 10% (23.063 / 2.823 / 2.821), separados por origem.

**2.8 Teve vazamento de dados?**
Achamos e tiramos uma pasta repetida do Strawberry Disease e removemos fotos iguais por md5. As fotos do grupo também foram removidas do treino por md5. Mesmo assim, o teste interno tem imagens montadas, então tratamos os 94,97% como um número otimista.

**2.9 Pedaços da mesma folha podem estar no treino e no teste?**
É um risco real. Por isso não usamos o teste interno como prova principal, e sim as 21 fotos reais e o teste separado de 177.

**2.10 Por que o StrawDI não entrou?**
Era quase só fruto sobre mulching, e a licença é não comercial e sem redistribuição.

**2.11 Licenças dos dados?**
- Tipburn: CC BY-NC. Por isso a rede é só para uso não comercial.
- SmartBerry: CC BY 4.0.
- PlantVillage, PlantDoc e Strawberry Disease: **conferir**.
- Pl@ntNet (CC BY-SA) entrou só na v4.5, que **não** foi para o app.

**2.12 A rede viu oídio no treino?**
Sim: 684 fotos de oídio do Strawberry Disease, o oídio do SmartBerry e 600 de oídio artificial por classe (v4.1).

**2.13 E pragas (ácaro, furos)?**
Não. A rede não aprendeu pragas. É uma limitação: no morango7 (furos de inseto), quem pegou foi o Gemini.

### 2B. Mais perguntas sobre os datasets

**2.14 Quantas imagens originais e quantas montadas?**
Cerca de 5.100 fotos originais: laboratório 1.565 e campo ~3.560. O resto das ~28.700 imagens de treino, validação e teste são montagens e pedaços de folha feitos a partir delas.

**2.15 Isso não é "dado sintético demais"?**
As montagens usam folhas e fundos reais, só combinados. Servem para tirar atalhos, não para inventar doença. E a prova final é feita em fotos reais que não foram montadas (as 21 e as 177).

**2.16 Qual o problema do PlantVillage?**
São folhas soltas, fotografadas em fundo liso, com luz controlada. Uma rede treinada só nele acerta perto de 100% no laboratório e erra no campo. Aconteceu com a nossa primeira rede (StrawberryNet): 99,6% no teste e, em 14 fotos de campo, 12 saíram "doente", muitas delas saudáveis.

**2.17 Como corrigiram o viés de laboratório?**
- Juntamos fotos de campo (PlantDoc, SmartBerry, Tipburn, Strawberry Disease).
- Colamos folhas de laboratório em fundos reais.
- Medimos o acerto separado por origem.

O campo ficou em 94,0% (boa) e 91,6% (ruim), contra 100% no laboratório. A diferença mostra que o campo é mais difícil, e nós deixamos isso à vista.

**2.18 Havia viés de classe por origem?**
Sim. Na v1, cerca de 95% das fotos de campo eram de folha doente, então "parecer campo" virava "doente". A v2 trouxe folhas saudáveis de campo (SmartBerry e Tipburn) e pesos por classe × origem.

**2.19 Por que não usaram o "New Plant Diseases Dataset" do Kaggle?**
É uma cópia aumentada do PlantVillage. Ia repetir as mesmas folhas e inflar a acurácia (vazamento).

**2.20 Como separaram treino e teste para não vazar?**
- A separação foi feita antes das montagens.
- Tiramos fotos repetidas por md5.
- Excluímos a pasta "Test Disease Severity Level" do Strawberry Disease, que repetia o teste.
- As 21 fotos do grupo foram retiradas do treino por md5.

**2.21 Fizeram validação cruzada?**
Não. Usamos uma separação fixa (treino, validação, teste) e testes externos (21 e 177 fotos). Com mais tempo, a validação cruzada por origem seria um bom próximo passo.

**2.22 Licenças, dataset por dataset?**

| Dataset | Licença | Uso comercial? | Está na rede do app? |
|---|---|---|---|
| Tipburn (Mendeley/Kaggle, Hariri e Avşar 2022) | CC BY-NC | Não | Sim, e é o que limita a rede |
| SmartBerry (Kaggle) | CC BY 4.0 | Sim, citando | Sim |
| PlantVillage | **conferir** | **conferir** | Sim |
| PlantDoc | **conferir** | **conferir** | Sim |
| Strawberry Disease (Kaggle) | **conferir** | **conferir** | Sim |
| Pl@ntNet (via GBIF) | CC BY-SA | Sim, compartilhando igual | Não (só a v4.5, que não entrou) |
| Roboflow d_66_projects | CC BY 4.0 | Sim, citando | Não (só o teste de YOLO) |
| StrawDI | não comercial, sem redistribuição | Não | Não (descartado) |

**2.23 O Roboflow é CC BY 4.0. Por que não usaram mais?**
Parece ser uma mistura dos mesmos datasets que já tínhamos (Strawberry Disease, Tipburn, PlantVillage). Alguns deles são não comerciais, então o "CC BY 4.0" do remix pode não valer de verdade. E o YOLO treinado nele não melhorou o resultado.

**2.24 Se a licença é não comercial, o projeto pode ser apresentado?**
Sim. O uso é acadêmico. Isso está escrito no app, no PDF e no README.

**2.25 Os datasets podem ser redistribuídos no GitHub de vocês?**
Não colocamos datasets no repositório, só o modelo treinado e as nossas 21 fotos criptografadas. O notebook de treino baixa os dados da fonte original.

**2.26 Citaram os autores?**
Sim. As fontes e licenças estão no notebook de treino e na documentação. A CC BY exige citação, e o Tipburn exige citação e uso não comercial.

**2.27 Quantas fotos de oídio, queima e mancha?**
Oídio: 684 (Strawberry Disease) + o do SmartBerry + oídio artificial. Queima das bordas: 1.109 de leaf scorch (PlantVillage) + 805 de tipburn. Manchas: o resto do Strawberry Disease e o dark spot do SmartBerry.

**2.28 Por que juntar todas as doenças numa classe "ruim"?**
Com poucas fotos de campo por doença, uma classe por doença ficaria fraca. A triagem binária é mais confiável. O "qual doença" fica para as hipóteses e o agrônomo.

**2.29 Os rótulos dos datasets são confiáveis?**
São os dos autores, sem revisão nossa por agrônomo. É uma limitação. Nas 21 fotos do grupo, os rótulos são nossos (por exemplo, decidimos que o morango7 é doente por causa dos furos).

**2.30 O que fariam para ter dados melhores?**
Fotografar canteiros reais em várias semanas, luzes e celulares diferentes, com rótulo confirmado por agrônomo. Assim daria para retreinar e também tirar o Tipburn.

---

## 3. Treino e métricas

**3.1 Qual foi a acurácia?**
94,97% no teste interno, com F1 macro de 0,941.

**3.2 Por que F1 macro?**
Porque as classes são desbalanceadas. O F1 macro dá o mesmo peso para "boa" e "ruim".

**3.3 Acerto por origem (teste de atalhos)?**
- Laboratório: boa 100% e ruim 100%.
- Campo: boa 94,0% e ruim 91,6%.
- Pedaços: boa 94,3% e ruim 96,2%.
- Fundo rosa 99,1% e fundo branco 99,5%.

**3.4 Onde a rede vai pior?**
- Tipburn ruim: 78,8%.
- SmartBerry: boa 84,6% e ruim 82,6%.
- PlantDoc boa: 85,7%, mas com só 14 fotos.

**3.5 O que é o "teste de confusão"?**
Pares de imagens que enganavam versões antigas. No oídio (pó na folha × pó no chão), a rede acertou 62% das folhas com oídio e deixou 37% como incertas. No canteiro com folha seca nos vãos, acertou 97% das saudáveis.

**3.6 Como sabem que a rede olha a folha e não o fundo?**
Medimos o "calor na folha": quanto do Grad-CAM cai em cima da folha. No caso do canteiro foram 70%, e no do oídio, 69%.

**3.7 Usaram matriz de confusão?**
Sim, no notebook de treino. Nas 21 fotos, o que importa é: 0 doentes passaram como saudáveis.

**3.8 Por que confiar nas 21 fotos se são poucas?**
São as únicas reais do nosso caso de uso. Por isso também temos o teste separado de 177 fotos (149 / 25 / 3) e falamos das duas.

**3.9 Os limiares foram ajustados olhando as 21 fotos? Isso não é "trapaça"?**
Em parte, sim. Por isso elas não são um teste totalmente cego. O próximo passo é juntar fotos novas que ninguém viu.

**3.10 Quanto tempo leva para treinar?**
Algumas dezenas de minutos no Colab, com 28 épocas **(conferir o tempo exato)**.

---

## 4. Recorte em quadrados (pré-processamento)

**4.1 Por que não mandar a foto inteira para a rede?**
A rede aprendeu com folha de perto. Numa foto de canteiro reduzida para 128 px, a mancha some. Cortando em quadrados, cada pedaço é visto de perto.

**4.2 Como o app acha a folha?**
Pela cor, em HSV, sem rede: o verde é folha; amarelo, marrom ou roxo grudado no verde também é folha (é a mancha!). A foto é reduzida para 384 px antes disso.
*Onde:* `mascaras_da_foto()`.

**4.3 Como tira o morango?**
Mancha vermelha, bem saturada e grande vira morango e fica de fora, com uma margem em volta. Mancha vermelha pequena pode ser doença e fica.

**4.4 Como tira a flor sem tirar o oídio (os dois são brancos)?**
Flor é uma mancha branca **com miolo amarelo**, ou branco puro (papel, vaso). Branco acinzentado em cima da folha pode ser oídio e fica. Isso foi a correção da v4.1.

**4.5 Como escolhe os quadrados?**
Testa quadrados de 45%, 65% e 85% do lado menor da foto. Cada quadrado precisa ter pelo menos 75% de folha (ou 60%, se não houver nenhum) e nada de morango ou flor. Ficam no máximo 12, sem quadrados quase iguais (sobreposição de até 60%).
*Onde:* `quadrados_de_folha()`.

**4.6 E se a planta é pequena (muda)?**
Tenta quadrados menores, de 30% e 22% do lado.

**4.7 O que acontece com quadrado escuro ou borrado?**
Não vota. Escuro é brilho abaixo de 0,18. Borrado é nitidez abaixo de 25% da do quadrado mais nítido da mesma foto (medida pelo laplaciano). Essa regra é da v4.2.

**4.8 E se a foto inteira está borrada?**
Se metade ou mais dos quadrados estiverem borrados e a resposta for "boa", vira incerto e o app pede outra foto em foco. A partir de 30% borrados, o app só avisa.

**4.9 E se não achar folha nenhuma?**
A foto inteira vai para a rede. Se a confiança ficar abaixo de 80%, é incerto.

**4.10 Por que usar visão clássica (cor) e não YOLO para recortar?**
Testamos o YOLOv8n: deu 13 / 4 / 4 (4 alarmes falsos), pior que a v4.3. Além disso, a licença AGPL do YOLO complica. O recorte por cor é explicável e não precisa de treino.

---

## 5. Regra de decisão (triagem)

**5.1 Qual a regra para "folha ruim"?**
Dois quadrados com chance de doença ≥ 85%, ou só um, se a foto tiver 1 ou 2 quadrados.
*Onde:* `_decidir()`.

**5.2 E se só um quadrado está doente?**
Vira incerto, e o app pede "foto de perto dessa folha". É para não dar alarme por um reflexo ou uma sujeira.

**5.3 Qual a regra para "folha boa"?**
Precisa de três coisas ao mesmo tempo: nenhum quadrado acima de 50%, pelo menos 60% dos quadrados abaixo de 35% e a foto inteira abaixo de 60%. É bem mais exigente que a regra de "ruim", de propósito.

**5.4 Por que a regra é assimétrica?**
Porque deixar passar doença é pior que alarme falso. Esse é um requisito do projeto.

**5.5 O que é "a foto inteira vota"?**
Com até 3 quadrados, a chance da foto inteira entra como mais um voto, porque os quadrados podem não pegar a borda queimada (v4.2).

**5.6 O que é a regra dos pontinhos brancos (v4.3)?**
O oídio fraco aparece como muitos pontinhos brancos pequenos demais para a rede ver em 128 px. O app conta pontinhos redondos e claros na foto a 768 px. Com 95 ou mais por 10 mil pixels de folha **e** algum quadrado ≥ 50%, a folha vira ruim.
*Onde:* `pontos_brancos()`, `MIN_PONTOS_OIDIO`.

**5.7 De onde veio o 95?**
Nas folhas saudáveis testadas, o máximo foi 87. A foto de oídio leve do grupo deu 111. O corte ficou entre os dois.

**5.8 Por que exigir também a rede ≥ 50%?**
Para que reflexo ou nervura brilhante, sozinhos, não virem oídio. A regra só confirma uma suspeita que a rede já tem.

**5.9 Essa regra pega todo oídio?**
Não. O oídio de campo do SmartBerry ficou abaixo do corte (≤ 54 pontinhos). Esses dependem da rede ou do Gemini.

**5.10 Por que isso não está dentro da rede?**
Os pontinhos são menores que a resolução da rede. Uma medida simples resolve sem treinar de novo, e ela é explicável.

**5.11 "v4.1" ou "v4.3"?**
Os pesos são da v4.1. A v4.3 é a v4.1 com as regras de recorte e decisão novas. A rede não foi treinada de novo.

**5.12 Evolução nas 21 fotos?**
v4.1: 11 / 9 / 1. v4.2: 14 / 7 / 0. v4.3: 15 / 6 / 0. Com Gemini: 19 / 0 / 2.

---

## 6. Grad-CAM (mapa de calor)

**6.1 O que é Grad-CAM?**
Pega a última convolução (8×8×64), calcula quanto cada filtro influencia a classe escolhida (média dos gradientes), soma os filtros com esses pesos, aplica ReLU e normaliza de 0 a 1.
*Onde:* `grad_cam()`.

**6.2 De qual camada?**
`ultima_conv`, a 4ª convolução.

**6.3 Por que o mapa é "borrado"?**
Porque tem só 8×8 e é ampliado para 128. Ele mostra a região, não o contorno exato.

**6.4 Em que quadrado ele é calculado?**
No quadrado que decidiu, o de maior chance. Na folha boa, é calculado para a classe "boa". Na ruim ou incerta, para a classe "ruim".

**6.5 O mapa cai em cima da mancha?**
No estudo com 2.310 fotos rotuladas, a área quente caiu sobre a mancha marcada (mediana 100%; no oídio, 53%), mas cobre só 2% a 4% da mancha. Ele diz **onde olhar**, não o tamanho da lesão.

**6.6 Para que serve no app?**
Para explicar ao produtor onde a rede viu o problema e para o Agente de Diagnóstico medir as lesões nessa área.

---

## 7. Alternativas testadas

**7.1 MobileNetV3 (v5)?**
Ótima no laboratório, mas nas 21 fotos reais deixou passar 5 folhas doentes como saudáveis. Mesmo dentro dos quadrados, deu muitos alarmes falsos. Além disso, não é rede própria.

**7.2 v4.4 (balancear tirando doentes)?**
21 fotos: 13 / 8 / 0. No teste de 177: 153 / 22 / 2, contra 149 / 25 / 3 da v4.3. Foi um empate dentro da variação, então a v4.3 ficou.

**7.3 v4.5 (mais 292 saudáveis do Pl@ntNet)?**
21 fotos: 13 / 8 / 0. Teste interno: 93,7%. Não ganhou.

**7.4 YOLO?**
13 / 4 / 4. Pior, e com licença AGPL.

**7.5 Só o Gemini, sem rede?**
17 / 0 / 4 (4 alarmes falsos). A rede com Gemini no incerto ficou melhor: 19 / 0 / 2.

**7.6 Rede de doenças (qual doença é)?**
Fizemos uma v1 (MobileNetV3, 4 doenças). Saiu do app porque não era rede própria e as fotos de campo eram poucas. No lugar entraram as hipóteses pelo mapa de calor.

**7.7 Média de redes (ensemble)?**
v3 com v4 e v5 com v4.1 não ajudaram.

**7.8 Qual é a regra para trocar de versão?**
A versão nova só entra se:
- nenhuma doença passar;
- tiver acertos ≥ e erros ≤ os da v4.3;
- e mais acertos ou menos incertos.

Se empatar, fica a v4.3.

---

## 8. Gemini como segunda opinião

**8.1 Quando o Gemini é chamado?**
Com a checagem de folha ligada, em toda foto em que a rede achou folha (uma chamada só). Ele **só muda a classe** quando a rede diz "incerto". Ele também pode barrar a foto se ela não for de folha de morango.
*Onde:* `app.py` → `/analisar`.

**8.2 Se a rede diz "ruim" e o Gemini diz "saudável", quem ganha?**
A rede. O Gemini não derruba uma resposta firme da rede.

**8.3 O que se pergunta ao Gemini?**
Se a foto é de folha de morango e, se for, se a folha está "saudável", "doente" ou "incerto", incluindo furos de praga. O prompt diz que deixar passar doença é pior que alarme falso.
*Onde:* `segunda_opiniao.py` → `PERGUNTA`.

**8.4 Como garantem resposta confiável?**
Saída em JSON obrigatório, temperatura 0 e só três respostas aceitas. O resto vira incerto. O limite é de 15 s por chamada e 25 s no total, sem novas tentativas automáticas, e há 3 modelos de reserva.

**8.5 Qual modelo?**
`gemini-3.5-flash-lite`, com `gemini-2.5-flash-lite` e `gemini-3.5-flash` de reserva.

**8.6 Quanto custa e quanto demora?**
Uma chamada por foto, cerca de US$ 0,0002. A foto vai reduzida a 1024 px.

**8.7 Sem internet ou sem chave?**
O app segue só com a rede. O incerto continua pedindo outra foto.

**8.8 Os 2 erros com Gemini foram de que tipo?**
Alarmes falsos em fotos saudáveis (morango6 e morango9). Nenhuma doença passou.

**8.9 Usar o Gemini não fere o "rede do zero"?**
Não. A rede foi construída e testada. O Gemini é uma ferramenta extra do agente, com papel limitado.

---

## 9. Agente de Diagnóstico: hipóteses pelo mapa de calor

**9.1 O que o agente faz quando a folha é ruim?**
Pega o quadrado que decidiu, o Grad-CAM e a máscara de folha. Mede as lesões na área quente, escreve uma frase de sintomas, busca na base de doenças e devolve as 3 hipóteses.
*Onde:* `rag_heatmap.py` → `analisar_folha_ruim()`.

**9.2 O que é a "área quente"?**
Os pixels com Grad-CAM ≥ 0,5, em zonas de pelo menos 0,2% do recorte.

**9.3 Como acha a lesão dentro da área quente?**
Compara a cor de cada pixel (em Lab) com a cor normal da folha (mediana da parte fria, abaixo de 0,2). O que passa da diferença normal (ΔE > máximo entre 15 e o percentil 95) é lesão.

**9.4 Que medidas tira?**
- Número de lesões, área afetada e tamanho médio.
- Circularidade e alongamento.
- Se o centro é mais claro que a borda.
- Cor das lesões (escuro, branco, púrpura, avermelhado, pardo, amarelo).
- Se as lesões estão na borda da folha (25% mais perto do contorno).
- Amarelecimento ou avermelhamento geral.

**9.5 Por que transformar em frase e não comparar números?**
A base é de texto, com embeddings de texto. Um mapa de pixels não "mora" nesse espaço. Números → frase → busca é explicável.

**9.6 Como é a busca?**
Duas buscas juntas por RRF (k = 10):
- por palavras (TF-IDF, com o campo "sinais" pesando 3×);
- por significado (embedding `gemini-embedding-001`, 768 dimensões, tipo RETRIEVAL_QUERY).

Sem chave, só por palavras.

**9.7 O que é RRF?**
Reciprocal Rank Fusion: soma 1 / (k + posição) de cada ranking. Junta as duas buscas sem precisar que as notas estejam na mesma escala.

**9.8 A porcentagem é probabilidade?**
Não. É semelhança relativa (nota ÷ nota máxima possível). Só chega a 100% quando as duas buscas põem a mesma doença em 1º lugar.

**9.9 O que tem na base de doenças?**
21 fichas:
- 7 de doenças e praga (micosferela, mancha-angular, dendrofoma, gnomonia, pestalotiopsis, oídio, ácaro-rajado);
- 6 de deficiências (Fe, P, Mg, Mn, N, K);
- estresses (encharcamento, seca, salinidade, fitotoxicidade, calor no plástico);
- verticílio, vermelhão e Diplocarpon (leaf scorch).

**9.10 Quem escreveu as fichas e foram revisadas?**
Redação própria a partir de Embrapa (Uzum), NC State e outras fontes. A revisão por agrônomo ainda está **pendente** (está escrito na configuração da base).

**9.11 E se não houver lesão visível na área quente?**
O agente não inventa hipótese: pede outra foto, mais de perto, com boa luz.
*Onde:* `tem_sinal_visual()`.

**9.12 Isso acontece muito?**
Com o limiar 0,5, nas fotos do zip só 2 de 10 doentes deram sinal visual. Com 0,2, foram 8 de 10, mas canteiros saudáveis também. Ficou 0,5 para não inventar hipótese.

**9.13 As hipóteses acertam a doença?**
Num estudo com 2.310 fotos, o vizinho mais próximo era da mesma doença em 69% dos casos pelos números e 48% pelo texto (o acaso seria 27%). Ajuda, mas não é diagnóstico.

**9.14 Por que tiraram a rede de doenças e o Gemini do diagnóstico?**
Para ficar com o que é nosso e explicável. Fotos de campo por doença eram poucas, e o mapa com a base já dá um "norte" para o agrônomo.

**9.15 Por que dá para chamar isso de agente?**
Ele encadeia ferramentas e decide o próximo passo pelo resultado do anterior:
- incerto → Gemini;
- ruim → hipóteses;
- sem sinal → pede outra foto;
- doente → relatório.

São regras, não LLM no comando, para ser repetível e explicável.

---

## 10. Clima e relatório PDF

**10.1 Por que clima no diagnóstico?**
Umidade e temperatura favorecem certas doenças. O PDF traz os 7 dias anteriores para o agrônomo ligar sintoma e condição. O app não usa clima como prova.

**10.2 De onde vem?**
Da Open-Meteo, por cidade/UF. A posição é arredondada para 0,1° (~10 km) e não é salva.

**10.3 Que alertas aparecem com a foto?**
Geada (mínima ≤ 3 °C), chuva (≥ 5 mm ou ≥ 70%), clima de oídio (umidade ≥ 60%, média de 15 a 27 °C e pouca chuva) e calor (máxima ≥ 32 °C).

**10.4 O que tem no PDF?**
- Dados do caso.
- Foto com os quadrados e o mapa de calor.
- Medidas da área quente.
- As 3 hipóteses com "como confirmar".
- Clima dos 7 dias anteriores.
- Campos para o agrônomo.
- Especialistas da região.
- Avisos e licenças.

**10.5 Onde fica guardado?**
Só na memória do servidor (os 30 últimos casos), com um id do tipo AV-data-código. Nada vai para disco. Some quando o servidor reinicia.

---

## 11. MLOps da rede

**11.1 Como testam uma nova versão automaticamente?**
O GitHub Actions roda a cada mudança no modelo ou no código da análise. Testa todos os `.keras` nas 21 fotos e falha se alguma doença passar como saudável.

**11.2 As fotos de teste ficam públicas no repositório?**
Não. Ficam criptografadas (AES-256, chave derivada com 200 mil iterações), e a senha fica num Segredo do GitHub.

**11.3 MLflow para quê?**
Para registrar os treinos (parâmetros, métricas, modelo) e marcar qual versão está em "produção" (v4.3).

**11.4 Como monitoram?**
Com um log anônimo de cada análise (sem foto e sem nome). Se os incertos subirem, é sinal de que as fotos novas estão diferentes do treino (data drift).

**11.5 Como retreinam?**
Ajuste fino com fotos confirmadas por agrônomo. Só entra se passar a regra de troca.

**11.6 Como versionam os modelos?**
O nome do arquivo tem a versão (`folha_boa_ruim_v4.1.keras`). O app usa o mais novo da pasta `modelo/`, e o `/saude` mostra a versão e a regra.

**11.7 O notebook do app tem esse MLOps?**
Não. Fica no repositório e nos notebooks de MLOps. O App_3 é só o app.

---

## 12. Limitações e pegadinhas

**12.1 A rede sabe se é folha de morango?**
Não. Sem o Gemini, ela aceita qualquer folha verde.

**12.2 Detecta praga?**
Não. Só doença. Furos e ácaro passam pela rede.

**12.3 A rede diz qual é a doença?**
Não. Só "tem sinal de problema". O nome vem das hipóteses, que não são diagnóstico.

**12.4 Funciona em folha de outra variedade, ou com luz noturna e flash?**
Não foi testado. Pouca luz tende a dar "escuro" ou "borrado", e o app pede outra foto.

**12.5 O que acontece com o verso da folha?**
Não testamos. As fotos de treino são quase todas da face de cima.

**12.6 Por que 3 erros no teste de 177 se nas 21 foram 0?**
As 21 são poucas. O teste de 177 é mais variado. Os erros existem e são a razão do "incerto" e do Gemini.

**12.7 Mapa de calor errado = rede certa pelo motivo errado?**
Pode acontecer. Por isso medimos o "calor na folha" nos testes, e as hipóteses só contam lesões dentro da máscara de folha.

**12.8 Dá para vender esse modelo?**
Hoje não (Tipburn é CC BY-NC). Teria que retreinar sem o Tipburn ou com fotos próprias.

**12.9 E se alguém mandar 100 fotos por minuto?**
O app processa uma foto por vez (trava `TRAVA_FOTO`), e fotos maiores que 25 MB são recusadas. Num produto, teria fila e limite por usuário.

**12.10 Por que o cartão às vezes diz "folha doente" e depois "tire outra foto"?**
A rede achou doença, mas a área quente não mostrou lesão clara para montar hipóteses (limiar 0,5). O resultado "doente" vale; só as hipóteses pedem outra foto.

**12.11 Como saber se a rede está "decorando"?**
Pela diferença entre o teste interno (94,97%) e o desempenho em campo (SmartBerry ~83%, Tipburn ruim 78,8%). Ela existe, e por isso a regra em quadrados e o incerto.

**12.12 O que fariam com mais tempo?**
- Juntar fotos reais com agrônomo para retreinar e medir de verdade.
- Ensinar praga.
- Ter uma rede de doenças própria.
- Revisar a base com especialista.
- Trocar o Tipburn para liberar uso comercial.
