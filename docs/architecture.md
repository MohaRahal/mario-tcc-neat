# Arquitetura do projeto

O projeto treina agentes para Super Mario Bros usando o ambiente `gym-super-mario-bros`, sensores que consultam o estado do jogo e a biblioteca NEAT para evoluir redes neurais recorrentes.

## Fluxo principal

1. `src/main.py` define os parâmetros da execução e chama `train`.
2. `src/evolution/trainer.py` valida a configuração, cria ou retoma um experimento, prepara relatórios e executa a população NEAT.
3. `src/evolution/evaluator.py` executa um episódio por genoma e converte o resultado em aptidão com `src/evolution/fitness.py`.
4. `src/sensors/sensor_system.py` combina a grade de cenário de `spatial_sensor.py` com a localização de inimigos de `enemy_tracker.py`. A observação final tem 169 valores, correspondentes a uma matriz 13 por 13.
5. `src/evolution/metrics.py` registra métricas por geração. O treinador salva checkpoints e o melhor genoma em cada experimento.
6. `src/evaluation/watch_agent.py` carrega um modelo e permite observar seu comportamento.
7. Os módulos em `src/analysis/` comparam experimentos e executam benchmarks dos vencedores.

## Pastas

- `src/environment/`: criação e configuração do ambiente do jogo.
- `src/sensors/`: leitura de posição, tiles, inimigos e composição dos vetores usados pela rede.
- `src/evolution/`: aptidão, avaliação, métricas e treinamento.
- `src/evaluation/`: visualização interativa de um agente treinado.
- `src/analysis/`: comparação de métricas e benchmark de modelos.
- `configs/`: configuração padrão do NEAT.
- `data/experiments/`: configurações, metadados, métricas, modelos, gráficos e checkpoints de execuções.
- `data/analysis/`: tabelas e figuras agregadas de análise.
- `data/logs/`: registros de métricas fora de uma pasta de experimento.
- `data/exports/`: pacotes exportados de experimentos.
- `models/`: modelos serializados mantidos fora das pastas de experimentos.
- `research/`: scripts exploratórios para inspecionar o ambiente e sua RAM.
- `tests/`: verificações automatizadas dos sensores, do acesso à memória e dos artefatos de treino.
- `docs/`: explicações dos sensores, da aptidão, da configuração e dos experimentos.

As funções e métodos dos arquivos Python têm docstrings junto à implementação. Elas descrevem o papel de cada operação sem alterar sua lógica.
