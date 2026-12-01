from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .data import reference, write_manifests


def font(size):
    for path in (Path('/System/Library/Fonts/Supplemental/Arial.ttf'),
                 Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def make_demo(args):
    large, standard = font(55), font(38)
    documents = []
    for pair in range(1, 13):
        amounts = [f'{960 + 37 * pair:,}.00', f'{210 + 31 * pair:,}.00']
        for version in (0, 1):
            image = Image.new('RGB', (1180, 680), 'white')
            draw = ImageDraw.Draw(image)
            draw.text((85, 78), 'Advertising Invoice', fill='black', font=large)
            draw.text((85, 175), 'Payment summary', fill='black', font=standard)
            for row, amount in enumerate(amounts):
                y = 295 + 128 * row
                label = 'Current invoice total' if row == version else 'Balance due'
                draw.text((85, y), label, fill='black', font=standard)
                draw.text((1000, y), f'USD {amount}', fill='black', font=standard, anchor='rt')
                draw.line((85, y + 58, 1000, y + 58), fill='#c6c6c6', width=2)
            identifier = f'synthetic:{pair:02d}-{version + 1}'
            documents.append((identifier, None, image, {'invoice_total': reference(f'USD {amounts[version]}')},
                              f'synthetic:pair-{pair:02d}'))
    write_manifests(args.out, documents, source='synthetic_label_swap', schema='invoice', split='demo',
                    release='1', metadata={'pairs': 12}, requested_fields=['invoice_total'])
