import copy
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import prune
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
torch.manual_seed(42)
torch.set_num_threads(2)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X.reshape(-1, 1, 8, 8) / 16, dtype=torch.float32)
y = torch.tensor(y)
a, b = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
v, t = train_test_split(b, test_size=0.5, stratify=y[b], random_state=42)
train = DataLoader(TensorDataset(X[a], y[a]), batch_size=64, shuffle=True)
val = DataLoader(TensorDataset(X[v], y[v]), batch_size=128)
test = DataLoader(TensorDataset(X[t], y[t]), batch_size=128)
# Приложение Б. Архитектура CNN и оценка
class CNN(nn.Module):
 
    def __init__(self, c=32, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(c, d, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(d * 4, 10))
 
    def forward(self, x):
        return self.net(x)
 
@torch.no_grad()
def evaluate(m, loader):
    m.eval()
    n = ok = 0
    loss = 0
    for x, y in loader:
        z = m(x)
        loss += nn.functional.cross_entropy(z, y, reduction='sum').item()
        ok += (z.argmax(1) == y).sum().item()
        n += len(y)
    return (loss / n, ok / n)
hist = {}
 
# Приложение В. Обучение учителя и контрольного ученика
def train_supervised(model, name, epochs=20):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    hist[name] = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for images, labels in train:
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        val_loss, val_acc = evaluate(model, val)
        hist[name].append((total / len(a), val_loss, val_acc))
    return model.eval()
 
# Train teacher and independent student
teacher = train_supervised(CNN(), "Teacher")
student = train_supervised(CNN(8, 16), "Student")
# Приложение Г. Дистилляция: полный цикл обучения
# Полный цикл дистилляции выделен отдельно. Код эквивалентен исходной общей функции fit; результаты в основной части относятся к исходному эксперименту.
def train_distillation(model, teacher, epochs=20):
    teacher.eval()
    teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    temperature = 3.0
    alpha = 0.5
    hist['Distilled'] = []
 
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for images, labels in train:
            # Teacher: fixed soft targets
            with torch.no_grad():
                teacher_logits = teacher(images)
                soft_targets = nn.functional.softmax(
                    teacher_logits / temperature, dim=1)
 
            # Student: predictions and hard-label loss
            student_logits = model(images)
            hard_loss = nn.functional.cross_entropy(
                student_logits, labels)
            student_log_probs = nn.functional.log_softmax(
                student_logits / temperature, dim=1)
 
            # Match the teacher distribution
            soft_loss = nn.functional.kl_div(
                student_log_probs, soft_targets,
                reduction='batchmean')
            loss = (1 - alpha) * hard_loss + (
                alpha * temperature ** 2 * soft_loss)
 
            # Update student weights only
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
 
        val_loss, val_acc = evaluate(model, val)
        hist['Distilled'].append((
            total / len(a), val_loss, val_acc))
    return model.eval()
 
# Train a new compact student with the teacher
distilled = train_distillation(CNN(8, 16), teacher)
# Приложение Д. Глобальный L1-прунинг
pruned = copy.deepcopy(teacher)
layers = [(m, 'weight') for m in pruned.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
prune.global_unstructured(layers, pruning_method=prune.L1Unstructured, amount=0.5)
for m, n in layers:
    prune.remove(m, n)
# Приложение Е. Статическое квантование
from torch.ao.quantization import QuantWrapper, fuse_modules, get_default_qconfig, prepare, convert
engine = next((name for name in ('x86', 'onednn', 'fbgemm', 'qnnpack')
               if name in torch.backends.quantized.supported_engines), None)
if engine is None:
    raise RuntimeError("This PyTorch distribution does not support static INT8 quantization.")
torch.backends.quantized.engine = engine
print("INT8 backend:", engine)
quant = QuantWrapper(copy.deepcopy(teacher)).eval()
fuse_modules(quant.module.net, [['0', '1'], ['3', '4']], inplace=True)
quant.qconfig = get_default_qconfig(engine)
prepare(quant, inplace=True)
with torch.no_grad():
    for x, _ in train:
        quant(x)
convert(quant, inplace=True)
# Приложение Ж. Измерение эффективности
def size(m):
    b = io.BytesIO()
    torch.save(m.state_dict(), b)
    return len(b.getvalue())
 
def flops(m):
    total = 0
    hooks = []
 
    def hook(l, i, o):
        nonlocal total
        w = l.weight
        w = w() if callable(w) else w
        total += 2 * w.numel() * (o.shape[-1] * o.shape[-2] if w.ndim == 4 else 1)
    for l in m.modules():
        if isinstance(l, (nn.Conv2d, nn.Linear)) or ('quantized' in type(l).__module__ and type(l).__name__ in ['ConvReLU2d', 'Linear']):
            hooks.append(l.register_forward_hook(hook))
    with torch.no_grad():
        m(X[:1])
    for h in hooks:
        h.remove()
    return total
models = {'Teacher': teacher, 'Pruned': pruned, 'Student': student, 'Distilled': distilled, 'INT8': quant}
rows = []
for name, m in models.items():
    loss, acc = evaluate(m, test)
    rows.append([name, size(m), flops(m), loss, acc])
results = pd.DataFrame(rows, columns=['Model', 'Bytes', 'FLOPs', 'Test loss', 'Accuracy'])
print(results.to_string(index=False))
print('Split:', len(a), len(v), len(t))
print('Pruning sparsity:', sum(((m.weight == 0).sum().item() for m, _ in layers)) / sum((m.weight.numel() for m, _ in layers)))
# Приложение И. Построение графиков
for j, label in enumerate(['Train loss (KD objective for Distilled)', 'Validation CE loss', 'Validation accuracy']):
    plt.figure(figsize=(7, 3))
    for name, h in hist.items():
        plt.plot(range(1, len(h) + 1), np.array(h)[:, j], label=name)
    plt.xlabel('Epoch')
    plt.ylabel(label)
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.close()
for col in ['Bytes', 'FLOPs', 'Accuracy']:
    plt.figure(figsize=(7, 3))
    plt.bar(results.Model, results[col])
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()
    plt.close()
