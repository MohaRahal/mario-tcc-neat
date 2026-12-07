# Experimentos e resultados

Cada execução criada por `create_experiment` possui pastas para `checkpoints/`, `metrics/`, `models/`, `plots/` e `config/`, além de `experiment.json` com parâmetros e estado da execução.

- `metrics/training_metrics.csv`: estatísticas de cada geração, como melhor e média de aptidão, desvio padrão, espécies, nós, conexões e duração.
- `models/winner.pkl`: genoma de melhor aptidão disponível para avaliação ao vivo.
- `checkpoints/`: estado da população usado para retomar o treinamento.
- `config/neat-config.ini`: cópia da configuração usada no experimento.
- `plots/`: gráficos produzidos para aquela execução, quando gerados.
- `experiment.json`: nome, data, número de gerações, recursos, arquitetura, origem da retomada e estado.

`src/analysis/compare_experiments.py` lê as métricas para gerar resumos, CSVs comparativos e gráficos. `src/analysis/benchmark_winners.py` avalia os modelos vencedores e salva uma tabela de resultados. Arquivos PNG são visualizações geradas; arquivos CSV são tabelas de dados; arquivos `.pkl` são serializações binárias de genomas e não devem ser editados manualmente.

Os diretórios em `data/exports/` contêm pacotes exportados. Eles são cópias de resultados, não código-fonte. `data/analysis/` guarda resultados consolidados entre experimentos, enquanto `data/logs/` contém métricas gerais.
