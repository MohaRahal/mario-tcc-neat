from src.evolution.trainer import train


def main():
    """Inicia o fluxo principal definido por este script quando ele e executado diretamente."""
    train(
        experiment_name="Final",
        generations=2640,
        resume_from=(
            "data/experiments/"
            "teste-012-continuacao-360/"
            "checkpoints/"
            "neat-checkpoint-891"
        ),
    )


if __name__ == "__main__":
    main()
