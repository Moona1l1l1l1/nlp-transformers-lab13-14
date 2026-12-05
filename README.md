# Практическая работа №13-14: Using Pre-Trained Transformers / Build-a-Transformer

Классификация тональности на SST-2 (подвыборка: 1000 train / 200 val / 200 test):

- **Часть A** — fine-tuning `bert-base-uncased`;
- **Часть B** — собственный encoder-only трансформер (`SimpleTransformerClassifier`: 2 слоя, d_model=64, 4 головы, d_ff=128, ~2.0M параметров);
- **Часть C** — эксперименты: число голов (1/2/4/8), sinusoidal vs learnable позиции, dropout (0.0/0.1/0.3).

## Результаты на test

| Модель | Accuracy | Precision | Recall | F1 | Обучение, с | Параметры |
|---|---|---|---|---|---|---|
| BERT | 0.85 | 0.871 | 0.871 | 0.871 | 282.8 | 109 483 778 |
| Custom Transformer | 0.58 | 0.607 | 0.785 | 0.684 | 14.1 | 2 020 482 |

Гиперпараметры: AdamW (weight decay 0.01), lr 2e-5 для BERT и 1e-3 для собственной модели, batch size 16, seed 42. Запуск выполнялся на CPU (2 потока), общее время ~6.7 мин.

## Установка и запуск

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Результаты (таблицы, графики) сохраняются в папку `lab13_14_results`.
