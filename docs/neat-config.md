# Configuração NEAT

O arquivo `configs/neat-config.ini` define a população e os parâmetros genéticos. A arquitetura usada no treinador possui 169 entradas, sete saídas, população de 300 genomas e rede recorrente (`feed_forward = False`). A conexão inicial é direta entre entradas e saídas, sem camada oculta inicial. A função de ativação é `tanh` e a agregação é `sum`.

`src/evolution/trainer.py` valida esses parâmetros antes do treino para evitar incompatibilidade entre a rede e o vetor de sensores. Ao retomar um checkpoint, o treinador procura a cópia da configuração armazenada na pasta do experimento original; essa cópia deve ser preservada junto com o checkpoint.

As pastas `data/experiments/<nome>/config/` guardam a configuração efetivamente usada em cada execução. Para reproduzir um resultado, use essa cópia e os metadados `experiment.json`, em vez de assumir que a configuração padrão permaneceu igual.
