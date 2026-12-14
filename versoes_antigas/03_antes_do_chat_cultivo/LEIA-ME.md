# 🍓 AquaVita · app de fotos

Tela do estilo B (orgânico) ligada à rede neural de verdade. Você manda a foto de uma folha de morango e o app responde **folha saudável**, **folha com sinal de doença** ou **não tenho certeza** (nesse caso ele pede outra foto e dá dicas de como tirar).

Rede: `folha_boa_ruim_v4.1.keras` · recorte e regra **v4.2** (18/11): 2 quadrados com doença ≥ 85% = folha ruim (1 se a foto só tem 1 ou 2 quadrados); só 1 quadrado doente = incerto (pede foto de perto); nenhum quadrado acima de 50% = folha boa; senão, incerto. Novo na v4.2: quadrado **borrado ou escuro demais não vota**; se metade da folha estiver borrada, o app pede outra foto em foco; com até 3 quadrados (folha pequena na foto), a **foto inteira também vota**, para a borda queimada não ficar de fora. A versão anterior está em `versoes_antigas/v4_1/`. Novo na v4.3: **oídio fraco** (muitos pontinhos brancos redondos na folha, 95 ou mais por 10 mil pixels de folha, com a rede já desconfiada) = folha ruim; a versão v4.2 está em `versoes_antigas/v4_2/`. Não precisa de GPU.

## Rodar no PC (2 passos)

1. Tenha o **Python 3.12** instalado (python.org, marque *Add python.exe to PATH*). Funciona do 3.10 ao 3.13.
2. Dê dois cliques em **`iniciar_windows.bat`** (no Mac/Linux: `bash iniciar_mac_linux.sh`).

Na primeira vez ele instala tudo sozinho (leva alguns minutos). Depois o navegador abre em **http://localhost:8000**. Para fechar, feche a janela preta.

## Rodar no Colab (1 passo)

Abra `AquaVita_App_Fotos_Colab.ipynb` no Colab e clique em ▶. Ele mostra um **link público** (abre no celular e para o grupo) e um link só seu.

## Trocar o modelo (ex.: v5)

- **PC:** coloque o novo `.keras` na pasta `modelo/` (o app usa o arquivo mais novo de lá) e abra o app de novo.
- **Colab:** marque `TROCAR_MODELO` e envie o arquivo quando ele pedir.

Se a nova rede tiver outros limites ou outra regra, mude as constantes no começo de `decidir()` em `analise_folha.py`.

## Arquivos

| Arquivo | O que é |
|---|---|
| `app.py` | servidor (Flask): `/analisar` (foto), `/saude`, `/perguntar` (reservado para o agente de Cultivo) |
| `analise_folha.py` | recorte da folha, rede, regra v4.3 e mapa de calor (igual ao caderno `AquaVita_Testar_Fotos_Colab_v4_3`) |
| `web/index.html` | a tela |
| `modelo/` | o arquivo `.keras` |

## Agente de Cultivo (depois)

A rota `/perguntar` e a função `responder_pergunta()` em `app.py` já existem e hoje respondem "em breve". É ali que entra o `AquaVitaReAct.responder()`. As dicas que aparecem depois da foto saem de `montar_mensagem()`, e também podem passar a vir do agente.

## Licenças

- Flask (BSD-3), TensorFlow e Keras (Apache 2.0), Pillow (MIT-CMU), SciPy, NumPy e h5py (BSD): uso acadêmico e comercial permitido.
- Fontes Nunito e Fraunces (SIL Open Font License): uso acadêmico e comercial permitido.
- Só no Colab, para o link público: **cloudflared** (Apache 2.0, uso acadêmico e comercial permitido). O serviço de link rápido da Cloudflare (*trycloudflare*) é gratuito e sem conta, mas é feito para testes, sem garantia de funcionar sempre.
- **A rede v4.1** foi treinada com PlantVillage (CC0), PlantDoc, Strawberry Disease e SmartBerry (CC BY 4.0) e Tipburn (CC BY-NC 3.0). Por causa do Tipburn, o modelo é só para **uso acadêmico/não comercial**.
