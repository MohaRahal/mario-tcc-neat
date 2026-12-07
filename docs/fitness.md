# Função de aptidão

`calculate_fitness` começa com o progresso horizontal (`max_x - initial_x`), limitado a zero para não premiar recuo. Quando Mario conclui a fase, soma `CLEAR_BONUS` e subtrai um ponto por salto contado, favorecendo conclusões com menos saltos. Se o episódio termina por morte ou estagnação, aplica a penalidade correspondente.

Os valores atuais são definidos em `src/evolution/fitness.py`: bônus de conclusão 10.000, penalidade por morte 100, penalidade por estagnação 100 e custo por salto 1. Como o progresso é somado antes das penalidades, episódios longos ainda refletem o avanço obtido.

`src/evolution/evaluator.py` controla o episódio, repete cada ação por cinco frames, conta inícios de salto sem contar continuamente uma ação mantida e determina as condições de término. Os limites de frames e de estagnação também ficam nesse módulo.
