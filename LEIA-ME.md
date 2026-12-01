# 🍓 AquaVita · app (fotos + agente de Cultivo)

Tela do estilo B (orgânico) ligada à rede neural de verdade. Você manda a foto de uma folha de morango e o app responde **folha saudável**, **folha com sinal de doença** ou **não tenho certeza** (nesse caso ele pede outra foto e dá dicas de como tirar). Você também pode **escrever uma dúvida**: quem responde é o **agente de Cultivo** (Gemini + RAG), com as fontes das publicações ao lado.

A página fica do tamanho da tela e só o chat rola.

Rede: `folha_boa_ruim_v4.1.keras` · recorte e regra **v4.2** (18/11): 2 quadrados com doença ≥ 85% = folha ruim (1 se a foto só tem 1 ou 2 quadrados); só 1 quadrado doente = incerto (pede foto de perto); nenhum quadrado acima de 50% = folha boa; senão, incerto. Novo na v4.2: quadrado **borrado ou escuro demais não vota**; se metade da folha estiver borrada, o app pede outra foto em foco; com até 3 quadrados (folha pequena na foto), a **foto inteira também vota**, para a borda queimada não ficar de fora. A versão anterior está em `versoes_antigas/v4_1/`. Novo na v4.3: **oídio fraco** (muitos pontinhos brancos redondos na folha, 95 ou mais por 10 mil pixels de folha, com a rede já desconfiada) = folha ruim; a versão v4.2 está em `versoes_antigas/v4_2/`. Não precisa de GPU.

## Regra das fotos: rede v4.3 + segunda opinião do Gemini (23/11)

A **rede v4.3** (nossa, feita do zero) decide primeiro. **Só quando ela fica em dúvida** ("não tenho certeza"), a foto vai para o **Gemini** (`segunda_opiniao.py`), que responde doente, saudável ou incerto. Se o Gemini decidir, o cartão mostra o selo **🤖 segunda opinião: Gemini** e o motivo. Se ele também ficar em dúvida, ou der erro (sem internet, limite 429, chave recusada), o app continua pedindo outra foto, como antes.

- Teste nas 21 fotos do zip: v4.3 sozinha 15 certas / 6 incertas / 0 erradas; **v4.3 + Gemini 18 / 0 / 3** (os 3 erros são alarmes falsos em folhas saudáveis: morango6, 7 e 9; nenhuma doença passou).
- Usa a mesma chave do chat (`chave_gemini.txt` ou `GEMINI_API_KEY`). Sem chave, fica desligado e as fotos funcionam como na v4.3.
- A foto vai reduzida (até 1024 px) e só nos casos de dúvida. **Privacidade:** nesses casos a foto sai do computador e vai para o Google; no plano gratuito o Google pode usar o que é enviado para melhorar os produtos.
- Para desligar: `python app.py --sem-segunda-opiniao` (PC) ou `SEGUNDA_OPINIAO_GEMINI = False` (Colab). `/saude` mostra se está ligada.
- Versão anterior (só v4.3): `versoes_antigas/v4_3_sem_gemini/`.

## Checar se é folha de morango (23/11)

Com a checagem ligada (padrão, quando há chave), o Gemini olha **toda foto** numa chamada só: diz se é folha de morango e, se for, se está doente. Se não for folha de morango (carro, pessoa, outra planta), o app responde "Isso não parece folha de morango" e pede outra foto. Se for, quem decide continua sendo a rede v4.3; o Gemini só decide quando a rede fica em dúvida. Custo estimado: menos de US$ 0,001 por foto no Flash-Lite. Para desligar: `python app.py --sem-checar-folha` (PC) ou `CHECAR_SE_E_FOLHA = False` (Colab). Fotos sem nada verde já são barradas pelo recorte por cor, sem chamar o Gemini.

## Mapa de calor no cartão da foto (23/11)

O cartão da foto mostra **"🔍 Onde a rede viu o problema"** (aberto quando a folha sai doente, fechado nos outros casos): a foto inteira com o mapa de calor (Grad-CAM) pintado no pedaço que decidiu, e esse pedaço ampliado. Vermelho e amarelo = onde a rede prestou mais atenção. Ele mostra onde a rede olhou, não o contorno exato da doença. Para deixar a resposta mais leve: `python app.py --sem-mapa`.

## Rodar no PC (2 passos)

1. Tenha o **Python 3.12** instalado (python.org, marque *Add python.exe to PATH*). Funciona do 3.10 ao 3.13.
2. Dê dois cliques em **`iniciar_windows.bat`** (no Mac/Linux: `bash iniciar_mac_linux.sh`).

Na primeira vez ele instala tudo sozinho (leva alguns minutos). Depois o navegador abre em **http://localhost:8000**. Para fechar, feche a janela preta.

**Para o chat de texto e a segunda opinião das fotos funcionarem** (Gemini), crie nesta pasta um arquivo chamado **`chave_gemini.txt`** com a sua chave do Gemini dentro (só a chave, nada mais) e abra o app de novo. Outra forma: a variável de ambiente `GEMINI_API_KEY`. Sem chave, as fotos funcionam e o chat avisa que falta a chave. ⚠️ Não mande a pasta para ninguém com o `chave_gemini.txt` dentro.

## Rodar no Colab (1 passo)

Abra `AquaVita_App_Fotos_Colab.ipynb` no Colab e clique em ▶. Ele mostra um **link público** (abre no celular e para o grupo) e um link só seu. Para o chat de texto, coloque a chave nos **Segredos** do Colab (🔑) com o nome `GEMINI_API_KEY`; se não houver, ele pergunta.

## Trocar o modelo (ex.: v5)

- **PC:** coloque o novo `.keras` na pasta `modelo/` (o app usa o arquivo mais novo de lá) e abra o app de novo.
- **Colab:** marque `TROCAR_MODELO` e envie o arquivo quando ele pedir.

Se a nova rede tiver outros limites ou outra regra, mude as constantes no começo de `decidir()` em `analise_folha.py`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `app.py` | servidor (Flask): `/analisar` (foto), `/perguntar` (texto, agente de Cultivo), `/saude` |
| `cultivo_agente.py` | agente de Cultivo: o mesmo motor RAG + ReAct do caderno AquaVita_Cultivo_1.0, ligado ao app |
| `base_rag/` | base de conhecimento do agente (73 trechos de 5 publicações, vetores gemini-embedding-001) |
| `analise_folha.py` | recorte da folha, rede, regra v4.3 e mapa de calor (igual ao caderno `AquaVita_Testar_Fotos_Colab_v4_3`) |
| `web/index.html` | a tela |
| `modelo/` | o arquivo `.keras` |

## Agente de Cultivo

Quando a pessoa escreve, o app chama `responder_pergunta()` em `app.py`, que usa `AquaVitaReAct.responder()` (mesmo motor do caderno do agente: triagem da pergunta, até 2 buscas na base, resposta só com citação válida). As citações `[FONTE: id]` viram selinhos numerados; clicando, a fonte aparece no caderno ao lado (no celular, numa janela). Se faltar chave, o Gemini estiver no limite (erro 429) ou recusar a chave, o chat avisa em português. As dicas que aparecem depois da foto ainda são dicas gerais fixas (`montar_mensagem()`).

## Licenças

- Flask (BSD-3), TensorFlow e Keras (Apache 2.0), Pillow (MIT-CMU), SciPy, NumPy e h5py (BSD): uso acadêmico e comercial permitido.
- Fontes Nunito e Fraunces (SIL Open Font License): uso acadêmico e comercial permitido.
- Só no Colab, para o link público: **cloudflared** (Apache 2.0, uso acadêmico e comercial permitido). O serviço de link rápido da Cloudflare (*trycloudflare*) é gratuito e sem conta, mas é feito para testes, sem garantia de funcionar sempre.
- **Agente de Cultivo:** biblioteca `google-genai` (Apache 2.0). A API do Gemini segue os termos do Google; no plano gratuito há limite de uso e o Google pode usar os textos enviados para melhorar os produtos. A base usa as mesmas 5 publicações públicas do caderno do agente (Embrapa, Emater-DF, Incaper/Epagri, Epagri), citadas com link.
- **A rede v4.1** foi treinada com PlantVillage (CC0), PlantDoc, Strawberry Disease e SmartBerry (CC BY 4.0) e Tipburn (CC BY-NC 3.0). Por causa do Tipburn, o modelo é só para **uso acadêmico/não comercial**.

## Nome e clima da região (18/11)

Ao abrir, o app pergunta o **nome** do cliente e depois a **região**: botão "Usar minha localização" (o navegador pede permissão), ou o **CEP**, ou o nome da **cidade**. Dá para pular as duas perguntas.
Com a região, o app mostra um cartão com o tempo de hoje e dos próximos 2 dias, mais alertas simples para o morango: geada, chuva (fungos), clima bom para o oídio e calor forte. Esses alertas também aparecem na resposta da foto e vão como contexto para o agente de Cultivo. O nome é usado nas respostas.

- **Privacidade:** a posição é arredondada para uns 10 km (nível de cidade). Nome e região ficam só na aba do navegador, e o servidor não salva nem registra nenhum dos dois.
- A localização do navegador só funciona em `localhost` ou em link `https` (os links do Colab são).
- Código: `clima.py` e a rota `POST /clima`.

**Licenças e termos:**
- **Open-Meteo** (tempo e cidade → coordenadas): os dados são **CC BY 4.0**, por isso a fonte "Open-Meteo.com" aparece na tela. A API grátis, sem chave, é só para **uso não comercial**; o uso comercial exige um plano pago.
- **ViaCEP** (CEP → cidade): grátis e sem chave. Não publica uma licença formal, só pede uso sem consultas em massa. Para uso comercial, vale confirmar com o serviço ou trocar pela BrasilAPI.

