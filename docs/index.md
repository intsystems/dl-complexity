# DL Complexity

Библиотека теоретически обоснованных оценок сложности моделей PyTorch.
Один интерфейс объединяет информационные критерии, байесовские оценки,
кодовые длины и компрессионную границу риска. Каждый результат сохраняет
свои единицы, составляющие и допущения.

Чтобы сравнить модели, выберите один метод и зафиксируйте данные и условия
обучения. В [руководстве по экспериментам](experiments.md) показано, как
сопоставить полученные оценки с ошибкой на отложенной выборке.

Начните с [установки](installation.md) и выберите [один из пяти ноутбуков](demo.md):
знакомство с API, выбор сети, сжатие, скорость обучения или байесовские оценки.
Для последовательного кодирования есть отдельное
[руководство с формулами и рабочими примерами](prequential.md).

```{toctree}
:maxdepth: 2
:caption: Начало работы

installation
library_guide
demo
```

```{toctree}
:maxdepth: 2
:caption: Библиотека и методы

architecture
methods
prequential
experiments
extending
```

```{toctree}
:maxdepth: 2
:caption: Справочник

api/index
```

## Доступные методы

Реализованы AIC/BIC/HQIC, WAIC2, WBIC, variational free energy, Laplace/KFAC,
двухчастный MDL, три prequential-протокола, калибровка, преобразования весов,
бинарный кодек и условная граница Arora. Набор примеров работает на CPU.
В ноутбуках есть результаты на MNIST, Fashion-MNIST и Digits. Они иллюстрируют
отдельные методы и не заменяют сравнение всех оценок по единому протоколу.

## Дополнительные материалы

- [Исходный код и README](https://github.com/intsystems/dl-complexity).
- [Подробный разбор существующих вычислений](https://github.com/intsystems/dl-complexity/blob/master/docs/CODE_WALKTHROUGH.md).
- [Аналитические эталоны и тесты](https://github.com/intsystems/dl-complexity/blob/master/tests/README.md).
- [Пять первоисточников](https://github.com/intsystems/dl-complexity/blob/master/literature/README.md).
- [Архитектура библиотеки на примере BIC (PDF)](https://github.com/intsystems/dl-complexity/blob/master/presentation/proof-of-concept/main.pdf).
