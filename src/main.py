from src.evolution.trainer import train


def main():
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
