# numpy-cnn-cifar10

Сверточная нейросеть на чистом numpy с интерфейсом в стиле PyTorch. Обучается на CIFAR-10. Без `torch` / `tensorflow`.

## Что внутри

- `mynn.Module`, `mynn.Sequential` — базовый модуль и контейнер слоёв.
- `mynn.Tensor` — обёртка над `np.ndarray` с `.backward()`, `.mean()`, `.sum()`.
- Слои: `Conv2D`, `Linear`, `ReLU`, `MaxPool2d`, `Dropout`, `Flatten`.
- `mynn.CrossEntropyLoss`, `mynn.AdamW`, `mynn.CosineAnnealingLR`.
- `mynn.no_grad()` — контекст-менеджер.
- `mynn.utils.data.DataLoader` — загрузчик батчей с шафлом и аугментацией.

## Запуск

Положить CIFAR-10 в `./data/cifar-10-batches-py/` и запустить:

```bash
python main.py
```

## Пример

```python
import numpy as np
import mynn as nn

inp = np.ones((1, 3, 32, 32), dtype=np.float32)
conv = nn.Conv2D(3, 32, kernel_size=3)
out = conv(inp)
loss = out.mean()
loss.backward()
```

## Графики обучения

См. `plt/loss.png` и `plt/accuracy.png`.
