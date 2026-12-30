# Comunicações digitais em Python

Como é que os bits viajam por um canal com ruído, e quantos chegam errados? São 26 programas em Python que seguem o caminho todo: dos impulsos aos códigos de linha, e das modulações 2-PSK e 16-QAM à taxa de erro.

Cada simulação é comparada com a teoria. Na figura, os pontos são os bits que o programa enviou e contou, e a linha é o valor calculado.

![Taxa de erro do código NRZ: simulação e teoria](imagens/ruido-nrz.png)

## O que se vê aqui

- **NRZ e Manchester são os mais resistentes ao ruído.** Os códigos com um nível em zero (unipolar, RZ, AMI e CMI) precisam de cerca de mais 3 dB para a mesma taxa de erro.
- **A 2-PSK é a modulação mais robusta das quatro.** A 16-QAM erra mais, mas leva quatro vezes mais bits em cada símbolo.
- **Repetir bits não ajudou.** Com a mesma energia por bit de informação e decisão rígida, enviar cada bit 3 ou 5 vezes não baixou a taxa de erro na 2-PSK nem na 2-FSK, e o ritmo útil desceu para um terço ou um quinto.

## Os programas

| Pasta | O que faz |
|---|---|
| [`1-impulsos`](1-impulsos) | PAM, PWM e PPM de um sinal sinusoidal; impulsos retangulares com larguras e períodos diferentes |
| [`2-codigos-de-linha`](2-codigos-de-linha) | Sete códigos para os bits `11011000`: unipolar, NRZ, RZ, Manchester, diferencial, AMI e CMI |
| [`3-canal-com-ruido`](3-canal-com-ruido) | Envia bits de cada código por um canal AWGN e conta os erros |
| [`4-modulacoes`](4-modulacoes) | 4-ASK, 2-FSK, 2-PSK e 16-QAM no mesmo tipo de canal |
| [`5-codigos-de-repeticao`](5-codigos-de-repeticao) | Repetição de 1, 3 e 5 vezes com FSK, PSK e QAM |

O [relatório](relatorio/relatorio.pdf) explica cada resultado, com as fórmulas e as figuras. O [resumo do enunciado](docs/enunciado.md) diz o que era pedido.

## Experimentar

```bash
pip install -r requirements.txt
python 3-canal-com-ruido/AWGN_NRZ.py
```

Cada programa corre sozinho e abre os seus gráficos. Os bits e o ruído são aleatórios, por isso os pontos mudam um pouco de cada vez.

## Algumas figuras

**PWM:** a largura de cada impulso segue o valor do sinal.

![Modulação PWM](imagens/pwm.png)

**Manchester:** no tempo e na frequência. Há sempre uma transição a meio do bit, o que ajuda o recetor a manter o ritmo.

![Código Manchester](imagens/manchester.png)

**2-PSK com repetição:** as curvas com 3 e 5 repetições ficam acima da curva sem repetição.

![2-PSK com códigos de repetição](imagens/repeticao-psk.png)

## Limitações

- O sinal modulador usa uma escala de tempo normalizada, não uma frequência de áudio.
- A 4-ASK e a 16-QAM usam mapeamento binário natural em vez de código de Gray, e por isso ficam um pouco acima da teoria.
- As taxas de erro mais baixas assentam em poucos erros contados.

## Contexto

Trabalho 2 de Comunicações Digitais, da Licenciatura em Engenharia Eletrotécnica e das Telecomunicações da Escola Superior de Tecnologia de Castelo Branco, 2026/2027.

Autores: Echarme Kaya e Daisi Monteiro.
