# Sensores

## Observação atual

`SensorSystem` combina `SpatialSensor` e `EnemyTracker`. `SpatialSensor` produz uma grade de 13 linhas por 13 colunas centrada em Mario; cada célula vale `1.0` para cenário sólido ou `0.0` para espaço vazio. `EnemyTracker` lê até cinco slots de inimigos na RAM, e `SensorSystem` marca as células correspondentes com `-1.0`. A matriz é achatada para um vetor `float32` de 169 entradas antes de ser enviada à rede.

O sensor espacial lê a grade de tiles armazenada na memória do emulador e usa coordenadas do mundo para alinhar a janela com Mario. Por isso, o ambiente precisa expor acesso à RAM por meio de um wrapper interno.

## Estado complementar e perfis históricos

`mario_state.py` lê posição, velocidade, direção, estado do jogador e power-up. `environment_sensors.py` resume a composição de tiles. `experiment_sensor_system.py` mantém perfis de observação usados por experimentos com diferentes quantidades de entradas; a escolha do perfil depende do tamanho da entrada configurado no genoma.

Esses módulos complementares não substituem o `SensorSystem` 13x13 usado pelo avaliador principal. Ao retomar um checkpoint ou abrir um vencedor, é necessário manter a quantidade e a ordem de entradas esperadas pelo modelo.

## Valores de RAM

Os endereços e deslocamentos usados pelos sensores refletem a representação de Super Mario Bros no ambiente atual. Alterar a versão do jogo ou do emulador pode exigir revisar as leituras e recalibrar as posições.
