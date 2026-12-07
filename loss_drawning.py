import json
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

for name in ['last', 'mean', 'gru']:
    with open(f'artifacts/{name}.history.json') as f:
        h = json.load(f)
    
    curve = h['curve']
    epochs = [p['epoch'] for p in curve]
    train_loss = [p['train_loss'] for p in curve]
    val_brier = [p['validation_brier'] for p in curve]
    
    plt.plot(epochs, train_loss, label=f'{name} train_loss')
    plt.plot(epochs, val_brier, '--', label=f'{name} val_brier')
    
    best = h['best_epoch']
    best_val = next(p['validation_brier'] for p in curve if p['epoch'] == best)
    plt.scatter([best], [best_val], marker='*', s=100, zorder=5)

plt.xlabel('Epoch')
plt.ylabel('Loss / Brier')
plt.title('Learning curves')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('learning_curves.png', dpi=150)
plt.show()