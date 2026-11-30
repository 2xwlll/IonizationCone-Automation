"""Plot recorded losses from an exported F187N comparison without model inference."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/agn-f187n-loss-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.78, wspace=0.23)
    sources, records, selected_epochs = {}, [], {}
    for ax, model, title, objective in zip(axes, ('pixel', 'geometry'),
            ('Pixel-only U-Net', 'Joint U-Net with constrained geometry'),
            ('BCE + positive-only soft Dice loss', 'Free-mask + presence + axis + opening + radius + rendered-mask losses')):
        directory = args.review / 'run/training' / model
        paths = sorted(directory.glob('epoch_*.json'))
        if not paths:
            raise ValueError('No epoch histories: ' + str(directory))
        rows = [json.loads(p.read_text()) for p in paths]
        selection_path = directory / 'selection.json'
        selection = json.loads(selection_path.read_text())
        selected = selection['best_epoch']
        selected_epochs[model] = selected
        if [r['epoch'] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError('Missing or unordered epochs for ' + model)
        if selected not in [r['epoch'] for r in rows]:
            raise ValueError('Selected epoch missing from histories')
        for p in paths + [selection_path]:
            sources[str(p.resolve())] = hashlib.sha256(p.read_bytes()).hexdigest()
        epochs = [r['epoch'] for r in rows]
        ax.plot(epochs, [r['train_loss'] for r in rows], color='#2463a6', lw=2,
                label='Training loss')
        ax.plot(epochs, [r['val_loss'] for r in rows], color='#d87520', lw=2,
                label='Validation loss')
        ax.axvline(selected, color='#555555', ls=':', lw=1.5,
                   label=f'Selected epoch {selected}')
        ax.set(xlabel='Epoch', ylabel='Recorded total loss (lower is better)',
               xlim=(1, len(rows)))
        ax.set_title(title, fontsize=12, pad=26)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=9)
        ax.text(0, 1.02, objective, transform=ax.transAxes, fontsize=8, color='#555555')
        for r in rows:
            records.append(dict(model=model, epoch=r['epoch'], train_loss=r['train_loss'],
                                val_loss=r['val_loss'], selected=r['epoch'] == selected))
    fig.suptitle('F187N training and validation loss', fontsize=18, weight='bold', y=0.96)
    fig.text(0.07, 0.105, 'Dotted lines mark checkpoints selected by the validation mask score, not minimum loss.', fontsize=10)
    fig.text(0.07, 0.055, 'The models use different objectives; their absolute loss values are not directly comparable. No retraining or smoothing.',
             fontsize=9, color='#555555')
    for suffix in ('png', 'pdf'):
        fig.savefig(args.output / f'loss_curves.{suffix}', dpi=180, facecolor='white')
    plt.close(fig)
    with (args.output / 'loss_history.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output / 'provenance.json').write_text(json.dumps(dict(
        source_review=str(args.review.resolve()), selected_epochs=selected_epochs,
        source_sha256=sources, meaning='Recorded per-epoch losses; no inference or training. '
        'Training values use changing weights in train mode; validation uses eval mode. '
        'Geometry component losses were not saved separately.'), indent=2) + '\n')
    print(args.output / 'loss_curves.png')


if __name__ == '__main__':
    main()
