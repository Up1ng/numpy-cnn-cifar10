import numpy as np

from .data import CIFAR10_CLASSES, denormalize_cifar10


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for mynn.viz. Install with `pip install matplotlib`."
        ) from e
    return plt


def loss_graph(epochs, train_loss, val_loss):
    plt = _plt()
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss, color="green", label="train loss")
    plt.plot(epochs, val_loss, color="red", label="val loss")
    plt.xlabel("эпоха")
    plt.ylabel("loss")
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def metric_graph(epochs, accuracy):
    plt = _plt()
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, accuracy, color="blue", label="accuracy")
    plt.xlabel("эпоха")
    plt.ylabel("значение")
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_example(ax, img, true_l, pred_l, logit, is_correct, class_names=CIFAR10_CLASSES):
    ax.imshow(np.transpose(denormalize_cifar10(img), (1, 2, 0)))
    ax.axis("off")

    max_l = np.max(logit)
    exp_logit = np.exp(logit - max_l)
    conf = exp_logit[pred_l] / np.sum(exp_logit)

    color = "green" if is_correct else "red"
    status = "Correct" if is_correct else "Incorrect"
    title = (
        f"{status} True: {class_names[true_l]}\n"
        f"Pred: {class_names[pred_l]} ({conf:.1%})"
    )
    ax.set_title(title, color=color, fontsize=9, pad=10)
